"""Task Scheduler — Priority-based task queuing and dispatch."""

import asyncio
import heapq
import logging
import time
from typing import Any, Dict, Optional
from uuid import uuid4

logger = logging.getLogger(__name__)


class PriorityQueue:
    def __init__(self):
        self._queue = []
        self._counter = 0

    def push(self, item: Any, priority: int = 0) -> None:
        heapq.heappush(self._queue, (-priority, self._counter, item))
        self._counter += 1

    def pop(self) -> Optional[Any]:
        if self._queue:
            return heapq.heappop(self._queue)[2]
        return None

    def peek(self) -> Optional[Any]:
        if self._queue:
            return self._queue[0][2]
        return None

    def __len__(self) -> int:
        return len(self._queue)


class TaskScheduler:
    def __init__(self):
        self._queues: Dict[str, PriorityQueue] = {}
        self._scheduled: Dict[str, float] = {}
        self._in_flight: Dict[str, Dict] = {}
        self._max_retries = 3
        self._lock = asyncio.Lock()
        self._claimed_ids: set = set()  # Track claimed task IDs to prevent duplicates

    def enqueue(self, task: Dict, queue: str = "default", priority: int = 0) -> str:
        task_id = task.get("id") or str(uuid4())
        task["id"] = task_id
        task["enqueued_at"] = task.get("enqueued_at") or time.time()
        task.setdefault("retries", 0)
        task.setdefault("attempt", 0)
        task.setdefault("revision", 0)
        task["owner"] = None
        task["claimed_at"] = None

        if queue not in self._queues:
            self._queues[queue] = PriorityQueue()
        self._queues[queue].push(task, priority)
        logger.debug(f"Enqueued task {task_id} to queue '{queue}' with priority {priority}")
        return task_id

    def schedule(self, task: Dict, delay: float, queue: str = "default", priority: int = 0) -> str:
        task_id = str(uuid4())
        task["id"] = task_id
        task["attempt"] = 0
        task["revision"] = 0
        task["owner"] = None
        self._scheduled[task_id] = time.time() + delay
        logger.debug(f"Scheduled task {task_id} with delay {delay}s")
        return task_id

    async def dequeue(self, queue: str = "default", timeout: float = 1.0,
                      worker_id: Optional[str] = None) -> Optional[Dict]:
        """Atomically dequeue a task and record the owner.

        Uses an asyncio Lock to ensure the pop → claim → in_flight
        transition is atomic, preventing worker claim races.
        """
        async with self._lock:
            # Move scheduled tasks that are now ready
            now = time.time()
            expired = [tid for tid, t in self._scheduled.items() if t <= now]
            for tid in expired:
                task = self._scheduled.pop(tid, None)
                if task:
                    self.enqueue(task, queue)

            # Pop from queue
            if queue not in self._queues or len(self._queues[queue]) == 0:
                return None

            task = self._queues[queue].pop()
            if not task:
                return None

            task_id = task["id"]

            # Idempotency check: reject if already claimed
            if task_id in self._claimed_ids:
                logger.warning(f"Task {task_id} already claimed, skipping duplicate dequeue")
                return None

            # Atomic claim: record owner, attempt, timestamp
            task["owner"] = worker_id or f"worker-{uuid4().hex[:8]}"
            task["claimed_at"] = time.time()
            task["attempt"] = task.get("attempt", 0) + 1
            task["revision"] = task.get("revision", 0) + 1

            # Register in-flight and claimed sets atomically
            self._in_flight[task_id] = task
            self._claimed_ids.add(task_id)

            logger.info(
                f"Task {task_id} claimed by {task['owner']} "
                f"(attempt={task['attempt']}, revision={task['revision']})"
            )
            return task

    def complete(self, task_id: str) -> bool:
        """Mark a task as complete and release the claim."""
        task = self._in_flight.pop(task_id, None)
        if task:
            self._claimed_ids.discard(task_id)
            logger.info(f"Task {task_id} completed by {task.get('owner', 'unknown')}")
            return True
        return False

    def fail(self, task_id: str, queue: str = "default") -> bool:
        """Handle task failure with idempotent retry."""
        task = self._in_flight.pop(task_id, None)
        if not task:
            return False

        self._claimed_ids.discard(task_id)
        task["retries"] = task.get("retries", 0) + 1
        task["owner"] = None  # Release ownership on fail
        task["claimed_at"] = None

        if task["retries"] < self._max_retries:
            # Preserve revision for audit trail
            logger.warning(
                f"Task {task_id} failed (retry {task['retries']}/{self._max_retries}), "
                f"re-enqueuing with revision={task['revision']}"
            )
            self.enqueue(task, queue, priority=task.get("priority", 0))
            return True

        logger.error(f"Task {task_id} permanently failed after {self._max_retries} retries")
        return False

    def get_in_flight(self, task_id: str) -> Optional[Dict]:
        """Get the current state of an in-flight task."""
        return self._in_flight.get(task_id)

    def get_claimed_owner(self, task_id: str) -> Optional[str]:
        """Get the owner of a claimed task."""
        task = self._in_flight.get(task_id)
        return task.get("owner") if task else None
