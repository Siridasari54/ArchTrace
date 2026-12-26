"""Tests for module-level region partitioning and source evidence."""

from __future__ import annotations

from repository_intelligence.analysis.flow_regions import (
    SourceIndex,
    analyze_module_regions,
    docstring_first_sentence,
)

_STREAMLIT_SOURCE = '''\
"""Demo app module docstring."""
import streamlit as st
from helpers import analyze_resume

st.set_page_config(page_title="Demo")
page = st.radio("Navigate", ["Home", "Resume Analyzer"])

if page == "Home":
    st.write("Welcome home")

if page == "Resume Analyzer":
    uploaded = st.file_uploader("Resume")
    if uploaded is not None:
        result = analyze_resume(uploaded.read())
        st.write(result)
'''


def test_regions_split_startup_and_page_features() -> None:
    regions = analyze_module_regions(_STREAMLIT_SOURCE, file_path="ui/app.py")
    assert regions is not None

    titles = [r.title for r in regions.features]
    assert "Home" in titles
    assert "Resume Analyzer" in titles

    home = next(r for r in regions.features if r.title == "Home")
    resume = next(r for r in regions.features if r.title == "Resume Analyzer")
    assert home.is_page is True
    assert resume.is_page is True

    # Unguarded widget/setup calls are startup, not a feature.
    assert regions.startup_lines
    startup_text_lines = {
        i + 1 for i, line in enumerate(_STREAMLIT_SOURCE.splitlines())
        if "set_page_config" in line or "st.radio" in line
    }
    assert startup_text_lines <= set(regions.startup_lines)

    # Feature regions own their guarded call lines.  The analyze_resume
    # call sits inside the nested `if uploaded is not None` widget guard,
    # so it belongs to an action sub-region of the page — not the page
    # itself (opening the page does not run the analysis).
    analyze_line = next(
        i + 1
        for i, line in enumerate(_STREAMLIT_SOURCE.splitlines())
        if "analyze_resume(" in line
    )
    owner = next(
        r for r in regions.features if analyze_line in r.call_lines
    )
    assert owner.kind == "action"
    assert owner.parent == "Resume Analyzer"
    assert owner.widget == "file_uploader"


def test_regions_merge_same_title_blocks() -> None:
    source = (
        "import streamlit as st\n"
        "from helpers import work\n"
        "page = st.radio('Nav', ['A', 'B'])\n"
        "if page == 'A':\n"
        "    work()\n"
        "if st.button('A extra'):\n"
        "    work()\n"
    )
    regions = analyze_module_regions(source, file_path="app.py")
    assert regions is not None
    # 'A' page and 'A extra' button have different labels -> two regions;
    # identical labels would merge.
    assert len(regions.features) == 2


def test_session_state_guard_becomes_nested_action_region() -> None:
    """Stored-state conditions gate follow-up work, not page rendering."""
    source = (
        "import streamlit as st\n"
        "page = st.radio('Nav', ['Chat'])\n"
        "if page == 'Chat':\n"
        "    st.write('hi')\n"
        "    if st.session_state.messages[-1]['role'] == 'user':\n"
        "        answer()\n"
        "    if st.session_state.ready:\n"
        "        render_only()\n"
    )
    regions = analyze_module_regions(source, file_path="app.py")
    assert regions is not None

    action = next(r for r in regions.features if r.kind == "action")
    assert action.parent == "Chat"
    assert action.widget == "session_state"
    answer_line = next(
        i + 1 for i, line in enumerate(source.splitlines()) if "answer()" in line
    )
    assert answer_line in action.call_lines

    # A bare presence check (`if st.session_state.ready:`) has no value
    # comparison — it stays in the page region as render logic.
    page = next(r for r in regions.features if r.kind == "feature")
    render_line = next(
        i + 1
        for i, line in enumerate(source.splitlines())
        if "render_only()" in line
    )
    assert render_line in page.call_lines


def test_regions_none_without_guards() -> None:
    assert analyze_module_regions("x = 1\nprint(x)\n") is None
    assert analyze_module_regions("def f():\n    pass\n") is None


def test_source_index_docstrings(tmp_path) -> None:
    (tmp_path / "mod.py").write_text(
        'def foo():\n    """Does the foo thing."""\n    pass\n\n'
        'class Bar:\n    def baz(self):\n        """Baz doc."""\n        pass\n',
        encoding="utf-8",
    )
    index = SourceIndex(tmp_path)
    assert "Does the foo thing" in index.docstring("mod.py", "foo")
    assert index.docstring("mod.py", "Bar.baz") == "Baz doc."
    assert index.docstring("mod.py", "<module>") == ""
    assert index.docstring("missing.py", "foo") == ""


def test_conditional_labels_only_for_real_branches(tmp_path) -> None:
    (tmp_path / "mod.py").write_text(
        "def route(query):\n"
        "    if 'calc' in query:\n"
        "        return calc(query)\n"
        "    try:\n"
        "        return search(query)\n"
        "    except Exception:\n"
        "        return fallback(query)\n"
        "    return other(query)\n",
        encoding="utf-8",
    )
    index = SourceIndex(tmp_path)
    # Lines: calc=3, search=5, fallback=7, other=9 (1-based).
    labels = index.conditional_labels(
        "mod.py",
        "route",
        {"calc": [3], "search": [5], "fallback": [7], "other": [9]},
    )
    assert labels.get("calc", "").startswith("when")
    assert labels.get("fallback") == "on error"
    # Sequential/unconditional calls get no branch label.
    assert "other" not in labels


def test_docstring_first_sentence() -> None:
    assert docstring_first_sentence("") == ""
    assert docstring_first_sentence("Does a thing.\n\nMore detail.") == "Does a thing."
    long_doc = "x" * 300
    assert len(docstring_first_sentence(long_doc)) <= 200


def test_loop_item_hint_for_dynamic_button_label() -> None:
    """A per-item button (`for s in sessions: st.button(var)`) gets an
    honest item hint instead of a fabricated button label."""
    source = (
        "import streamlit as st\n"
        "page = st.radio('Page', ['Home'])\n"
        "if page == 'Home':\n"
        "    for idx, session in enumerate(reversed(st.session_state.sessions)):\n"
        "        button_text = f\"{session['title']}\"\n"
        "        if st.button(button_text, key=f'btn_{idx}'):\n"
        "            switch_session(session['id'])\n"
        "            save_history()\n"
    )
    regions = analyze_module_regions(source, file_path="app.py")
    assert regions is not None
    action = next(r for r in regions.features if r.kind == "action")
    assert action.item_hint == "chat session" or action.item_hint == "session"
    assert "Select" in action.title


def test_widget_value_comparison_is_not_a_trigger() -> None:
    """`if cgpa < cutoff` compares a widget *value* — business logic, not
    a user trigger, so it must not split a feature region."""
    source = (
        "import streamlit as st\n"
        "page = st.radio('Page', ['Check'])\n"
        "if page == 'Check':\n"
        "    cgpa = st.number_input('CGPA', value=8.0)\n"
        "    btn = st.button('Check Eligibility')\n"
        "    if btn:\n"
        "        for c in companies:\n"
        "            if cgpa < c['min_cgpa']:\n"
        "                flag(c)\n"
        "            else:\n"
        "                pass\n"
    )
    regions = analyze_module_regions(source, file_path="app.py")
    assert regions is not None
    titles = [r.title for r in regions.features]
    assert not any("CGPA" in t or "Current" in t for t in titles)
    # The flag() call stays inside the button-triggered action region.
    action = next(r for r in regions.features if r.kind == "action")
    assert action.title == "Check Eligibility"


def test_upload_none_check_remains_a_trigger() -> None:
    """`if uploaded is not None` is a presence gate on the widget result —
    still an interactive trigger."""
    source = (
        "import streamlit as st\n"
        "page = st.radio('Page', ['Resume'])\n"
        "if page == 'Resume':\n"
        "    uploaded = st.file_uploader('Upload Resume')\n"
        "    if uploaded is not None:\n"
        "        analyze(uploaded)\n"
    )
    regions = analyze_module_regions(source, file_path="app.py")
    assert regions is not None
    action = next(r for r in regions.features if r.kind == "action")
    assert action.widget == "file_uploader"
