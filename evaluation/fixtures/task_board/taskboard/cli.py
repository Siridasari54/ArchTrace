"""Command-line entry point for the task board."""

import argparse
import sys

from taskboard.service import TaskService


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(prog="taskboard")
    sub = parser.add_subparsers(dest="command", required=True)
    add_cmd = sub.add_parser("add", help="Add a new task")
    add_cmd.add_argument("title")
    add_cmd.add_argument("--priority", default="normal")
    sub.add_parser("list", help="List open tasks")
    done_cmd = sub.add_parser("done", help="Mark a task as done")
    done_cmd.add_argument("task_id", type=int)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the requested task board command."""
    args = build_parser().parse_args(argv if argv is not None else sys.argv[1:])
    service = TaskService()
    if args.command == "add":
        task = service.create_task(args.title, priority=args.priority)
        print(f"Created task #{task.task_id}: {task.title}")
    elif args.command == "list":
        for task in service.list_open():
            print(f"#{task.task_id} [{task.priority}] {task.title}")
    elif args.command == "done":
        if service.complete_task(args.task_id):
            print(f"Task #{args.task_id} marked done")
        else:
            print(f"No task with id {args.task_id}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
