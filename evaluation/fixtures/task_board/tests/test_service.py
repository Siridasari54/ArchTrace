"""Tests for the task board service."""

from taskboard.service import TaskService


def test_create_and_list_open() -> None:
    service = TaskService()
    service.create_task("Write report", priority="high")
    open_tasks = service.list_open()
    assert len(open_tasks) == 1
    assert open_tasks[0].title == "Write report"
    assert open_tasks[0].priority == "high"


def test_complete_task() -> None:
    service = TaskService()
    task = service.create_task("Call client")
    assert service.complete_task(task.task_id) is True
    assert service.list_open() == []


def test_delete_task() -> None:
    service = TaskService()
    task = service.create_task("Temp task")
    assert service.delete_task(task.task_id) is True
    assert service.delete_task(task.task_id) is False
