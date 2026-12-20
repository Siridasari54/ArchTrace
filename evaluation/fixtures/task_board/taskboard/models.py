"""Data models for the task board."""

from dataclasses import dataclass


@dataclass
class Task:
    """A single task with status and priority tracking."""

    task_id: int
    title: str
    status: str = "open"
    priority: str = "normal"
