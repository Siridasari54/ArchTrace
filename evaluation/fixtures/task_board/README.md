# Task Board

A small command-line task manager. It keeps tasks in memory, lets you
create, list, complete, and delete them, and prints a summary when you
exit.

## Usage

```bash
python -m taskboard.cli add "Write report" --priority high
python -m taskboard.cli list
python -m taskboard.cli done 1
```

## Testing

```bash
pytest tests/
```
