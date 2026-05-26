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
        self._default_ttl = 3600  # 1 hour default TTL

    def enqueue(self, task: Dict, queue: str = "default", priority: int = 0) -> str:
        task_id = task.get("id") or str(uuid4())
        task["id"] = task_id
        task["enqueued_at"] = task.get("enqueued_at") or time.time()
        task.setdefault("retries", 0)
        task["retention"] = {
            "owner": queue,
            "purpose": "task_processing",
            "created_at": time.time(),
            "expires_at": time.time() + self._default_ttl,
        }

        if queue not in self._queues:
            self._queues[queue] = PriorityQueue()
        self._queues[queue].push(task, priority)
        return task_id

    def schedule(self, task: Dict, delay: float, queue: str = "default", priority: int = 0) -> str:
        task_id = str(uuid4())
        task["id"] = task_id
        task["retention"] = {
            "owner": queue,
            "purpose": "scheduled",
            "created_at": time.time(),
            "expires_at": time.time() + delay + self._default_ttl,
        }
        self._scheduled[task_id] = time.time() + delay
        return task_id

    async def dequeue(self, queue: str = "default", timeout: float = 1.0) -> Optional[Dict]:
        now = time.time()
        expired = [tid for tid, t in self._scheduled.items() if t <= now]
        for tid in expired:
            task = self._scheduled.pop(tid)
            if task:
                self.enqueue(task, queue)

        if queue in self._queues and len(self._queues[queue]) > 0:
            task = self._queues[queue].pop()
            if task:
                self._in_flight[task["id"]] = task
                return task
        return None

    def complete(self, task_id: str) -> bool:
        return self._in_flight.pop(task_id, None) is not None

    def fail(self, task_id: str, queue: str = "default") -> bool:
        task = self._in_flight.pop(task_id, None)
        if task:
            task["retries"] = task.get("retries", 0) + 1
            if task["retries"] < self._max_retries:
                self.enqueue(task, queue, priority=task.get("priority", 0))
                return True
        return False

    def cleanup_expired(self) -> int:
        """Remove expired in-flight tasks based on retention labels."""
        now = time.time()
        expired = []
        for task_id, task in self._in_flight.items():
            retention = task.get("retention", {})
            if retention.get("expires_at", float("inf")) < now:
                expired.append(task_id)

        for task_id in expired:
            self._in_flight.pop(task_id, None)
            logger.info(f"Cleaned up expired task {task_id}")

        return len(expired)

    def set_retention(self, task_id: str, owner: str, purpose: str, ttl: int = 3600) -> None:
        """Set retention labels on an in-flight task."""
        task = self._in_flight.get(task_id)
        if task:
            task["retention"] = {
                "owner": owner,
                "purpose": purpose,
                "created_at": time.time(),
                "expires_at": time.time() + ttl,
            }

    def get_in_flight(self, task_id: str) -> Optional[Dict]:
        """Get the current state of an in-flight task."""
        return self._in_flight.get(task_id)

    def get_retention_info(self, task_id: str) -> Optional[Dict]:
        """Get retention metadata for a task."""
        task = self._in_flight.get(task_id)
        return task.get("retention") if task else None

    def get_storage_report(self) -> Dict[str, Any]:
        """Generate storage report distinguishing active and expired tables."""
        now = time.time()
        active = []
        expired = []
        for task_id, task in self._in_flight.items():
            retention = task.get("retention", {})
            entry = {"task_id": task_id, **retention}
            if retention.get("expires_at", float("inf")) < now:
                expired.append(entry)
            else:
                active.append(entry)
        return {
            "active_count": len(active),
            "expired_count": len(expired),
            "total_in_flight": len(self._in_flight),
            "active": active,
            "expired": expired,
        }
