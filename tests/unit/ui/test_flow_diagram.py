"""Tests for the plain-English Project Parts diagram renderer."""

from __future__ import annotations

from repository_intelligence.analysis.app_architecture import (
    ArchEdge,
    ArchFlow,
    ArchNode,
)
from repository_intelligence.analysis.entry_points import EntryPoint

from ui.flow_diagram import (
    MAX_STEPS_PER_DIAGRAM,
    _plain_stage_title,
    build_flow_diagrams,
    diagram_html,
    feature_intro,
    render_flow_diagrams,
    why_steps_matter,
)


def _node(
    node_id: str,
    kind: str,
    *,
    step_no: int = 0,
    label: str = "",
    title: str = "",
    line_number: int = 0,
    file_path: str = "",
    caution: str = "",
    fallback: bool = False,
) -> ArchNode:
    return ArchNode(
        node_id=node_id,
        label=label or node_id,
        kind=kind,
        detail="",
        file_path=file_path,
        line_number=line_number,
        step_no=step_no,
        title=title,
        explanation="",
        fallback=fallback,
        caution=caution,
    )


def _flow(nodes: list[ArchNode], edges: list[ArchEdge] | None = None,
          kind: str = "route_handler") -> ArchFlow:
    entry = EntryPoint(
        kind=kind, name="x", file_path="api/main.py", line_number=1
    )
    return ArchFlow(
        flow_id="flow_test",
        title="Test flow",
        entry_kind=kind,
        nodes=tuple(nodes),
        edges=tuple(edges or []),
        entry=entry,
    )


def _linear_flow(count: int) -> ArchFlow:
    nodes = [_node("start", "start", step_no=1, label="HTTP request → /x")]
    edges: list[ArchEdge] = []
    prev = "start"
    for i in range(2, count):
        nid = f"s{i}"
        nodes.append(_node(nid, "stage", step_no=i, label=f"mod{i}.fn{i}"))
        edges.append(ArchEdge(src=prev, dst=nid))
        prev = nid
    nodes.append(_node("out", "output", step_no=count, label="HTTP response"))
    edges.append(ArchEdge(src=prev, dst="out"))
    return _flow(nodes, edges)


def test_diagrams_split_long_flows_without_dropping_steps() -> None:
    flow = _linear_flow(MAX_STEPS_PER_DIAGRAM + 3)
    diagrams = build_flow_diagrams(flow)

    assert len(diagrams) == 2
    total_steps = sum(len(d.steps) for d in diagrams)
    assert total_steps == len(flow.nodes)
    # Execution order is preserved across the split.
    numbers = [s.number for d in diagrams for s in d.steps]
    assert numbers == sorted(numbers)
    # Captions mark the continuation explicitly.
    assert "part 1 of 2" in diagrams[0].caption
    assert "part 2 of 2" in diagrams[1].caption
    # Every diagram respects the step budget.
    for d in diagrams:
        assert len(d.steps) <= MAX_STEPS_PER_DIAGRAM


def test_short_flow_produces_single_diagram() -> None:
    diagrams = build_flow_diagrams(_linear_flow(5))
    assert len(diagrams) == 1
    assert "part" not in diagrams[0].caption


def test_diagrams_hide_setup_noise_but_keep_service_factory_registration() -> None:
    labels = (
        "start",
        "app.get_custom_css",
        "QueryHandler._initialize_tools",
        "ToolRouter.register_tool",
        "ServiceContainer._is_singleton_factory",
        "ServiceContainer.register_factory",
        "output",
    )
    nodes = [
        _node(
            "start" if label == "start" else "output" if label == "output" else f"n{index}",
            "start" if label == "start" else "output" if label == "output" else "stage",
            step_no=index + 1,
            label=label,
        )
        for index, label in enumerate(labels)
    ]
    edges = [
        ArchEdge(src=nodes[index].node_id, dst=nodes[index + 1].node_id)
        for index in range(len(nodes) - 1)
    ]

    steps = [
        step
        for diagram in build_flow_diagrams(_flow(nodes, edges))
        for step in diagram.steps
    ]

    shown_labels = {node.label for node in nodes if node.node_id in {s.node_id for s in steps}}
    assert shown_labels == {
        "start",
        "ServiceContainer.register_factory",
        "output",
    }


def test_chat_helpers_collapse_into_meaningful_processing_stages() -> None:
    labels = (
        "start",
        "QueryHandler._classify_query",
        "QueryHandler._execute_calculator",
        "QueryHandler._execute_rag_pipeline",
        "RAGPipeline.query",
        "VectorStoreManager.load",
        "Reranker.rerank",
        "LLM.generate_answer",
        "SessionManager.save_chat_history",
        "output",
    )
    nodes = [
        _node(
            "start" if label == "start" else "output" if label == "output" else f"n{index}",
            "start" if label == "start" else "output" if label == "output" else "stage",
            step_no=index + 1,
            label=label,
        )
        for index, label in enumerate(labels)
    ]
    edges = [
        ArchEdge(src=nodes[index].node_id, dst=nodes[index + 1].node_id)
        for index in range(len(nodes) - 1)
    ]

    steps = [
        step
        for diagram in build_flow_diagrams(_flow(nodes, edges))
        for step in diagram.steps
    ]

    titles = [step.title for step in steps]
    assert len(steps) <= 8
    assert "Classify the Request" in titles
    assert "Calculate the Answer" in titles
    assert "Retrieve Relevant Information" in titles
    assert "Generate the Response" in titles


def test_empty_flow_produces_no_diagrams() -> None:
    assert build_flow_diagrams(_flow([])) == ()
    assert render_flow_diagrams(_flow([])) == ""


def test_only_labeled_edges_render_as_branches() -> None:
    nodes = [
        _node("start", "start", step_no=1),
        _node("decision", "stage", step_no=2, label="Router.decide"),
        _node("path_a", "stage", step_no=3, label="mod.a"),
        _node("path_b", "stage", step_no=4, label="mod.b"),
        _node("out", "output", step_no=5),
    ]
    edges = [
        ArchEdge(src="start", dst="decision"),
        # Genuine conditional: labeled outcomes.
        ArchEdge(src="decision", dst="path_a", label="branch via router"),
        ArchEdge(src="decision", dst="path_b", label="branch via router"),
        ArchEdge(src="path_a", dst="out"),
        ArchEdge(src="path_b", dst="out"),
    ]
    flow = _flow(nodes, edges)
    diagrams = build_flow_diagrams(flow)
    branches = diagrams[0].branches
    assert len(branches) == 1
    step_no, outcomes = branches[0]
    assert step_no == 2
    assert {o.target_number for o in outcomes} == {3, 4}


def test_unlabeled_multi_edges_are_not_branches() -> None:
    """Sequential call paths must never render as branch outcomes."""
    nodes = [
        _node("start", "start", step_no=1),
        _node("hub", "stage", step_no=2, label="mod.hub"),
        _node("a", "stage", step_no=3, label="mod.a"),
        _node("b", "stage", step_no=4, label="mod.b"),
        _node("out", "output", step_no=5),
    ]
    edges = [
        ArchEdge(src="start", dst="hub"),
        ArchEdge(src="hub", dst="a"),
        ArchEdge(src="hub", dst="b"),
        ArchEdge(src="a", dst="out"),
        ArchEdge(src="b", dst="out"),
    ]
    diagrams = build_flow_diagrams(_flow(nodes, edges))
    assert all(not d.branches for d in diagrams)


def test_diagram_titles_hide_identifiers() -> None:
    """No class names, file names, or signatures inside diagram boxes."""
    node = _node(
        "s1", "stage", step_no=2, label="SemanticCache.get",
        file_path="core/cache.py", line_number=10,
    )
    flow = _flow(
        [_node("start", "start", step_no=1), node,
         _node("out", "output", step_no=3)],
        [ArchEdge(src="start", dst="s1"), ArchEdge(src="s1", dst="out")],
    )
    html_out = render_flow_diagrams(flow)
    assert "SemanticCache" not in html_out
    assert "core/cache.py" not in html_out
    assert "def " not in html_out
    # The plain title is present instead.
    assert "Fetch from Cache" in html_out


def test_stage_title_plain_english_cases() -> None:
    cases = {
        "SemanticCache.get": "Fetch from Cache",
        "VectorStoreManager.load": "Load Vector Store",
        "OpinionGuard._generate_neutral_comparison":
            "Generate Neutral Comparison",
        "parser._parse_pdf": "Parse PDF",
        "RAGPipeline.query": "Query RAG Pipeline",
    }
    for label, expected in cases.items():
        node = _node("n", "stage", label=label)
        assert _plain_stage_title(node) == expected, label


def test_placeholder_and_fallback_flags_surface() -> None:
    nodes = [
        _node("start", "start", step_no=1),
        _node("stub", "stage", step_no=2, label="eval.run",
              caution="placeholder_or_stub"),
        _node("fb", "stage", step_no=3, label="net.retry",
              fallback=True),
        _node("out", "output", step_no=4),
    ]
    edges = [
        ArchEdge(src="start", dst="stub"),
        ArchEdge(src="stub", dst="fb"),
        ArchEdge(src="fb", dst="out"),
    ]
    html_out = render_flow_diagrams(_flow(nodes, edges))
    assert "may be incomplete" in html_out
    assert "fallback path" in html_out
    assert "Limitations" in html_out


def test_feature_intro_and_why_are_honest() -> None:
    flow = _linear_flow(4)
    intro = feature_intro(flow)
    assert intro
    why = why_steps_matter(flow)
    assert "traced through the code" in why


def test_diagram_html_is_self_contained_vertical() -> None:
    html_out = render_flow_diagrams(_linear_flow(4))
    assert html_out.count('class="atfd-step') == 4
    assert html_out.count('class="atfd-arrow"') >= 3
