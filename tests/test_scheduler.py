import asyncio
import pytest
from unittest.mock import AsyncMock
from src.orchestrator.scheduler import TaskScheduler, PriorityQueue


class TestPriorityQueue:
    def setup_method(self):
        self.pq = PriorityQueue()

    def test_push_pop_order(self):
        self.pq.push("low", priority=1)
        self.pq.push("high", priority=10)
        self.pq.push("medium", priority=5)
        assert self.pq.pop() == "high"
        assert self.pq.pop() == "medium"
        assert self.pq.pop() == "low"

    def test_pop_empty(self):
        assert self.pq.pop() is None

    def test_peek(self):
        self.pq.push("item", priority=5)
        assert self.pq.peek() == "item"
        assert len(self.pq) == 1


class TestTaskScheduler:
    def setup_method(self):
        self.scheduler = TaskScheduler()

    def test_enqueue_task(self):
        task_id = self.scheduler.enqueue({"type": "test", "payload": {}})
        assert task_id is not None

    def test_dequeue_task(self):
        self.scheduler.enqueue({"type": "test", "payload": {"data": 1}})
        task = asyncio.run(self.scheduler.dequeue())
        assert task is not None
        assert task["type"] == "test"

    def test_enqueue_multiple_priorities(self):
        self.scheduler.enqueue({"type": "low"}, priority=1)
        self.scheduler.enqueue({"type": "high"}, priority=10)
        task = asyncio.run(self.scheduler.dequeue())
        assert task["type"] == "high"

    def test_complete_task(self):
        self.scheduler.enqueue({"type": "test"})
        task = asyncio.run(self.scheduler.dequeue())
        assert self.scheduler.complete(task["id"])

    def test_fail_task_with_retry(self):
        self.scheduler.enqueue({"type": "test"})
        task = asyncio.run(self.scheduler.dequeue())
        assert self.scheduler.fail(task["id"])

    def test_dequeue_empty_queue(self):
        task = asyncio.run(self.scheduler.dequeue())
        assert task is None


class TestAtomicDequeue:
    """Regression tests for worker claim races — issue #4977."""

    def setup_method(self):
        self.scheduler = TaskScheduler()

    def test_dequeue_records_owner(self):
        """Dequeue should record the worker ID on the claimed task."""
        self.scheduler.enqueue({"type": "test"})
        task = asyncio.run(self.scheduler.dequeue(worker_id="worker-1"))
        assert task is not None
        assert task["owner"] == "worker-1"
        assert task["claimed_at"] is not None

    def test_dequeue_increments_attempt(self):
        """Each dequeue should increment the attempt counter."""
        self.scheduler.enqueue({"type": "test"})
        task = asyncio.run(self.scheduler.dequeue(worker_id="worker-1"))
        assert task["attempt"] == 1
        assert task["revision"] == 1

    def test_dequeue_prevents_double_claim(self):
        """Same task should not be returned by two concurrent dequeues."""
        self.scheduler.enqueue({"type": "test"})
        task1 = asyncio.run(self.scheduler.dequeue(worker_id="worker-1"))
        task2 = asyncio.run(self.scheduler.dequeue(worker_id="worker-2"))
        assert task1 is not None
        assert task2 is None  # Second dequeue should get nothing

    def test_concurrent_dequeue_no_race(self):
        """Concurrent dequeue calls should not produce duplicate claims."""
        # Enqueue 5 tasks
        for i in range(5):
            self.scheduler.enqueue({"type": f"task-{i}"})

        claimed_tasks = []

        async def worker(wid):
            for _ in range(5):
                task = await self.scheduler.dequeue(worker_id=wid)
                if task:
                    claimed_tasks.append((wid, task["id"]))

        async def run_concurrent():
            await asyncio.gather(
                worker("worker-A"),
                worker("worker-B"),
                worker("worker-C"),
            )

        asyncio.run(run_concurrent())

        # Each task should be claimed exactly once
        task_ids = [tid for _, tid in claimed_tasks]
        assert len(task_ids) == len(set(task_ids)), "Duplicate task claims detected!"
        assert len(claimed_tasks) == 5  # All 5 tasks claimed

    def test_fail_releases_ownership(self):
        """Failed task should have owner cleared before re-enqueue."""
        self.scheduler.enqueue({"type": "test"})
        task = asyncio.run(self.scheduler.dequeue(worker_id="worker-1"))
        task_id = task["id"]
        assert task["owner"] == "worker-1"

        self.scheduler.fail(task_id)

        # Re-dequeue should work with new owner
        task2 = asyncio.run(self.scheduler.dequeue(worker_id="worker-2"))
        assert task2 is not None
        assert task2["id"] == task_id
        assert task2["owner"] == "worker-2"
        assert task2["retries"] == 1
        assert task2["attempt"] == 2  # Attempt incremented on re-dequeue

    def test_complete_removes_claim(self):
        """Completed task should be fully released from tracking."""
        self.scheduler.enqueue({"type": "test"})
        task = asyncio.run(self.scheduler.dequeue(worker_id="worker-1"))
        task_id = task["id"]

        assert self.scheduler.complete(task_id)
        assert self.scheduler.get_in_flight(task_id) is None
        assert self.scheduler.get_claimed_owner(task_id) is None

    def test_fail_exhausted_retries(self):
        """Task should not be re-enqueued after max retries."""
        self.scheduler.enqueue({"type": "test"})
        task = asyncio.run(self.scheduler.dequeue(worker_id="worker-1"))
        task_id = task["id"]

        # Fail 3 times (max_retries)
        for i in range(3):
            self.scheduler.fail(task_id)
            if i < 2:
                task = asyncio.run(self.scheduler.dequeue(worker_id=f"worker-{i+2}"))
                if task:
                    task_id = task["id"]

        # After max retries, fail should return False
        assert self.scheduler.fail(task_id) is False

    def test_dequeue_sets_revision(self):
        """Revision should track the lifecycle version of the task."""
        self.scheduler.enqueue({"type": "test"})
        task = asyncio.run(self.scheduler.dequeue(worker_id="worker-1"))
        assert task["revision"] == 1

        self.scheduler.fail(task["id"])
        task2 = asyncio.run(self.scheduler.dequeue(worker_id="worker-2"))
        assert task2["revision"] == 2  # Revision incremented on re-dequeue

    def test_audit_fields_present(self):
        """All audit fields should be present on dequeued task."""
        self.scheduler.enqueue({"type": "test"})
        task = asyncio.run(self.scheduler.dequeue(worker_id="worker-1"))
        assert "owner" in task
        assert "claimed_at" in task
        assert "attempt" in task
        assert "revision" in task
        assert "retries" in task
        assert "enqueued_at" in task
