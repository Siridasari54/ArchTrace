"""Focused tests for Code Explorer navigation helpers."""

from ui.explorer import _source_window


def test_source_window_is_centered_at_target_line() -> None:
    content = "\n".join(f"line {line}" for line in range(1, 101))

    window, first_line, last_line = _source_window(content, 50)

    assert first_line == 30
    assert last_line == 85
    assert "   50 | line 50" in window
    assert "   30 | line 30" in window
    assert "   85 | line 85" in window


def test_source_window_clamps_target_near_file_end() -> None:
    content = "\n".join(f"line {line}" for line in range(1, 8))

    window, first_line, last_line = _source_window(content, 7)

    assert first_line == 1
    assert last_line == 7
    assert "    7 | line 7" in window
