"""Core task board business logic."""

from taskboard.models import Task
from taskboard.store import InMemoryStore


class TaskService:
    """Manages tasks through an in-memory store."""

    def __init__(self, store: InMemoryStore | None = None) -> None:
        self._store = store or InMemoryStore()

    def create_task(self, title: str, priority: str = "normal") -> Task:
        """Create a new open task and return it."""
        task = Task(task_id=0, title=title, priority=priority)
        return self._store.save(task)

    def complete_task(self, task_id: int) -> bool:
        """Mark a task as done; returns False if the id is unknown."""
        task = self._store.get(task_id)
        if task is None:
            return False
        self._store.save(
            Task(
                task_id=task.task_id,
                title=task.title,
                status="done",
                priority=task.priority,
            )
        )
        return True

    def list_open(self) -> list[Task]:
        """Return all tasks that are not yet done."""
        return [t for t in self._store.all() if t.status != "done"]

    def delete_task(self, task_id: int) -> bool:
        """Remove a task permanently; returns False if missing."""
        return self._store.remove(task_id)
