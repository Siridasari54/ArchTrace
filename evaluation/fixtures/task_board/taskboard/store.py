"""In-memory storage for tasks."""

from taskboard.models import Task


class InMemoryStore:
    """Stores tasks in a simple dictionary keyed by task id."""

    def __init__(self) -> None:
        self._tasks: dict[int, Task] = {}
        self._next_id = 1

    def save(self, task: Task) -> Task:
        """Persist a task and return it with its assigned id."""
        if task.task_id == 0:
            task = Task(
                task_id=self._next_id,
                title=task.title,
                status=task.status,
                priority=task.priority,
            )
            self._next_id += 1
        self._tasks[task.task_id] = task
        return task

    def get(self, task_id: int) -> Task | None:
        """Return the task with the given id, or None."""
        return self._tasks.get(task_id)

    def all(self) -> list[Task]:
        """Return all stored tasks ordered by id."""
        return [self._tasks[key] for key in sorted(self._tasks)]

    def remove(self, task_id: int) -> bool:
        """Delete a task; returns True if it existed."""
        return self._tasks.pop(task_id, None) is not None
