"""Plain-English vertical flow diagrams for the Project Parts page.

This module is the presentation layer for application flows: it converts
``ArchFlow`` objects (produced by static call-graph analysis) into a small
diagram model and renders it as simple HTML — one vertical column of
equal-sized boxes, one arrow between consecutive steps, at most
``MAX_STEPS_PER_DIAGRAM`` steps per diagram. Longer flows are split into
connected parts; genuine conditional branches (labeled edges from
LangGraph topology flows) render as side-by-side outcomes.

No function names, file paths, signatures, or library names appear inside
the diagrams — those stay in the collapsed Technical Details section.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, replace

from repository_intelligence.analysis.app_architecture import (
    ArchFlow,
    ArchNode,
)
from repository_intelligence.analysis.flow_regions import docstring_first_sentence

MAX_STEPS_PER_DIAGRAM = 8


@dataclass(frozen=True, slots=True)
class DiagramStep:
    """One box in a plain-English flow diagram."""

    number: int
    title: str
    line: str
    kind: str  # start | stage | external | storage | output
    flags: tuple[str, ...] = ()
    node_id: str = ""


@dataclass(frozen=True, slots=True)
class BranchOutcome:
    """One labeled outcome of a genuine conditional decision."""

    label: str
    target_number: int
    target_title: str


@dataclass(frozen=True, slots=True)
class FlowDiagram:
    """One vertical diagram: a chunk of a flow's steps plus branches."""

    caption: str
    steps: tuple[DiagramStep, ...]
    branches: tuple[tuple[int, tuple[BranchOutcome, ...]], ...] = ()


# ---------------------------------------------------------------------------
# Plain-English step text
# ---------------------------------------------------------------------------

# Common leading verbs mapped to a plain base form for step titles.
_VERB_BASE = {
    "get": "Fetch", "fetch": "Fetch", "load": "Load", "retrieve": "Retrieve",
    "query": "Query", "search": "Search", "read": "Read", "find": "Find",
    "match": "Match", "generate": "Generate", "create": "Create",
    "build": "Build", "make": "Make", "parse": "Parse", "extract": "Extract",
    "analyze": "Analyze", "analyse": "Analyze", "check": "Check",
    "validate": "Validate", "verify": "Verify", "init": "Initialize",
    "initialize": "Initialize", "setup": "Set up", "start": "Start",
    "run": "Run", "call": "Call", "send": "Send", "save": "Save",
    "store": "Store", "update": "Update", "handle": "Handle",
    "process": "Process", "compute": "Compute", "score": "Score",
    "embed": "Embed", "chunk": "Split", "split": "Split",
    "transcribe": "Transcribe", "rerank": "Rerank", "refine": "Refine",
    "compare": "Compare", "execute": "Execute", "evaluate": "Evaluate",
    "predict": "Predict", "classify": "Classify", "write": "Write",
    "open": "Open", "close": "Close", "connect": "Connect",
    "register": "Register", "add": "Add", "remove": "Remove",
    "delete": "Delete", "list": "List", "format": "Format",
    "convert": "Convert", "render": "Render", "display": "Display",
    "show": "Show", "log": "Log", "notify": "Notify",
    "schedule": "Schedule", "cancel": "Cancel", "retry": "Retry",
    "filter": "Filter", "rank": "Rank", "rewrite": "Rewrite",
    "plan": "Plan", "route": "Route", "dispatch": "Dispatch",
    "invoke": "Invoke", "stream": "Stream", "reset": "Reset",
    "clear": "Clear", "copy": "Copy", "move": "Move",
    "configure": "Configure", "download": "Download", "upload": "Upload",
    "limit": "Limit", "guard": "Guard", "wait": "Wait",
    "merge": "Merge", "summarize": "Summarize", "respond": "Respond",
    "answer": "Answer", "step": "Run step", "status": "Report status",
    "fallback": "Use fallback", "default": "Use default",
}

# Verbs that read FROM something — title becomes "<Verb> from <concept>".
_FETCH_VERBS = {"get", "fetch", "retrieve", "read", "find", "match"}

# Class-name suffixes that carry no meaning for a non-technical reader.
_CLASS_SUFFIXES = (
    "Manager", "Service", "Factory", "Helper", "Provider", "Client",
    "Wrapper", "Handler", "Engine", "Core", "System", "Tracker",
    "Detector", "Builder", "Tool", "Limiter", "Repository", "Store",
)

_WORD_RE = re.compile(r"[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])")
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")

_GENERIC_SINGLE_WORDS = frozenset(
    set(_VERB_BASE)
    | {
        "main", "app", "handler", "endpoint", "cli", "cmd", "func",
        "function", "method", "do", "go", "new", "old", "item", "data",
        "value", "result", "output", "input", "info", "details", "meta",
        "test", "demo", "sample", "misc", "other", "tmp", "obj", "res",
    }
)


def _words(text: str) -> list[str]:
    """Split an identifier into lowercase words (snake/camel/dotted)."""
    out: list[str] = []
    for part in re.split(r"[^A-Za-z0-9]+", text):
        if not part:
            continue
        for piece in _CAMEL_RE.sub(" ", part).split():
            for sub in _WORD_RE.findall(piece):
                low = sub.lower()
                if low:
                    out.append(low)
    return out


_ACRONYMS = frozenset(
    {
        "api", "pdf", "url", "sql", "http", "https", "json", "csv",
        "html", "css", "ui", "ai", "ml", "db", "id", "io", "gui",
        "cli", "sdk", "ide", "gpu", "cpu", "ram", "ssl", "tls", "ssh",
        "dns", "ip", "os", "qa", "ocr", "nlp", "llm", "rag", "etl",
        "jwt", "oauth", "grpc", "rest", "soap", "xml", "yaml", "toml",
        "md",
    }
)


def _title_case(words: list[str]) -> str:
    """Capitalize each word except small connectors and acronyms."""
    small = {"a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with"}
    rendered = []
    for i, w in enumerate(words):
        if w in _ACRONYMS:
            rendered.append(w.upper())
        elif i and w in small:
            rendered.append(w)
        else:
            rendered.append(w[:1].upper() + w[1:])
    return " ".join(rendered)


# Words that carry no meaning for a non-technical reader when they appear
# inside a class/component name.
_CONCEPT_STOPWORDS = frozenset(
    {
        "semantic", "internal", "base", "abstract", "common", "generic",
        "util", "utils", "my", "the", "app", "core", "main", "default",
    }
)

# Function-name tails that are pure boilerplate.
_DATA_OBJECT_WORDS = frozenset(
    {"data", "text", "result", "info", "content", "details", "items",
     "records", "output", "value", "values", "response", "payload"}
)

# Common parameter names mapped to plain-English phrases. Only parameters
# present in this map are described — unknown names are never shown.
_PARAM_PHRASES = {
    "file": "an uploaded file",
    "file_bytes": "an uploaded file",
    "file_name": "the uploaded file",
    "filename": "the uploaded file",
    "language": "a language choice",
    "query": "a question or query",
    "text": "text",
    "resume_text": "resume text",
    "resume": "a resume",
    "companies_data_path": "company data",
    "companies_data": "company data",
    "companies": "company data",
    "company": "company information",
    "job": "job details",
    "job_description": "the job description",
    "data": "application data",
    "path": "a file path",
    "url": "a web address",
    "prompt": "a prompt",
    "context": "surrounding context",
    "documents": "documents",
    "document": "a document",
    "question": "a question",
    "audio": "audio",
    "audio_file": "an audio file",
    "image": "an image",
    "candidate": "candidate details",
    "request": "the request",
    "response": "a response",
    "config": "configuration",
    "settings": "settings",
    "name": "a name",
    "email": "an email address",
    "password": "a password",
    "token": "an access token",
    "message": "a message",
    "content": "content",
    "input": "the input",
    "output": "the output",
    "items": "a list of items",
    "results": "results",
    "metadata": "metadata",
    "params": "parameters",
    "kwargs": "extra options",
    "args": "arguments",
}

_PARAM_NAME_RE = re.compile(r"^\s*([A-Za-z_]\w*)\s*[:=,)]")


def _signature_params(signature: str) -> list[str]:
    """Parameter names from a signature string (never displayed verbatim)."""
    if not signature:
        return []
    open_paren = signature.find("(")
    if open_paren < 0:
        return []
    # Scan to the matching close paren so nested calls like File(...)
    # inside defaults do not truncate the parameter list.
    depth = 0
    close_paren = -1
    for i in range(open_paren, len(signature)):
        ch = signature[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                close_paren = i
                break
    if close_paren < 0:
        return []
    inner = signature[open_paren + 1 : close_paren]
    # Split on top-level commas only (defaults may contain nested calls).
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for ch in inner:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    parts.append("".join(current))

    names: list[str] = []
    for raw in parts:
        name_match = _PARAM_NAME_RE.match(raw)
        if not name_match:
            continue
        name = name_match.group(1)
        if name in {"self", "cls", "cls_", "args", "kwargs"} or name.startswith("_"):
            continue
        names.append(name)
    return names[:4]


def _param_phrase(signature: str) -> str:
    """Plain-English 'Works with …' clause from known parameter names."""
    phrases = [
        _PARAM_PHRASES[p]
        for p in _signature_params(signature)
        if p in _PARAM_PHRASES
    ]
    if not phrases:
        return ""
    if len(phrases) == 1:
        return f"Works with {phrases[0]}."
    if len(phrases) == 2:
        return f"Works with {phrases[0]} and {phrases[1]}."
    return f"Works with {', '.join(phrases[:-1])}, and {phrases[-1]}."


def _class_concept(class_name: str) -> str:
    """Humanize a class name into a plain concept, dropping suffixes."""
    name = class_name
    for suffix in _CLASS_SUFFIXES:
        if name.endswith(suffix) and len(name) > len(suffix):
            name = name[: -len(suffix)]
            break
    words = [
        w for w in _words(name) if w not in _CONCEPT_STOPWORDS
    ]
    return _title_case(words) if words else ""


def _plain_stage_title(node: ArchNode) -> str:
    """2–5 word plain-English title for a processing step.

    Derived from the function/method name only — never emits class names,
    file names, or signatures.
    """
    label = node.label
    if label.endswith(" (top-level)"):
        return "App script runs"

    cls_name = ""
    fn_name = label
    if "." in label:
        cls_name, _, fn_name = label.rpartition(".")
    elif " (" in label:
        # "FnName (ClassName)" presentation produced upstream.
        fn_name, _, rest = label.partition(" (")
        cls_name = rest.rstrip(")")

    fn_words = [w for w in _words(fn_name) if w not in {"self", "cls"}]
    first = fn_words[0] if fn_words else ""

    if first in _VERB_BASE and fn_words:
        verb = _VERB_BASE[first]
        concept = _class_concept(cls_name) if cls_name else ""
        raw_rest = [w for w in fn_words[1:] if w not in {"self", "cls"}]
        rest_words = [w for w in raw_rest if w not in _GENERIC_SINGLE_WORDS]
        if rest_words:
            rest_title = _title_case(rest_words[:3])
            # "Extract text" alone is vague — anchor it to the component
            # it belongs to when we know one.
            if (
                concept
                and len(rest_words) <= 2
                and all(w in _DATA_OBJECT_WORDS for w in rest_words)
            ):
                title = f"{verb} {rest_title} for {concept}"
            else:
                title = f"{verb} {rest_title}"
        elif (
            concept
            and raw_rest
            and all(w in _DATA_OBJECT_WORDS for w in raw_rest)
        ):
            # "load_data" — the object word alone is too vague.
            title = f"{verb} {_title_case(raw_rest[:2])} for {concept}"
        elif concept:
            if first in _FETCH_VERBS:
                title = f"{verb} from {concept}"
            else:
                title = f"{verb} {concept}"
        elif raw_rest:
            title = f"{verb} {_title_case(raw_rest[:3])}"
        else:
            title = f"{verb} Request"
    elif len(fn_words) >= 2:
        title = _title_case(fn_words[:4])
    elif fn_words:
        title = _title_case(fn_words)
    else:
        fallback_words = _words(label)[:4]
        title = _title_case(fallback_words) if fallback_words else "Processing step"

    # Enforce the 2–5 word readability budget.
    parts = title.split()
    if len(parts) > 5:
        title = " ".join(parts[:4]) + "…"
    if len(parts) < 2 and " " not in title:
        title = f"{title} step"
    return title


def _clean_line(text: str, limit: int = 170) -> str:
    """First sentence of ``text``, stripped of code formatting."""
    if not text:
        return ""
    text = text.replace("`", "")
    # Drop sentences that leak signatures or file references.
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    kept: list[str] = []
    for sent in sentences:
        low = sent.lower()
        if "signature:" in low or ".py" in sent or "file_path" in low:
            continue
        kept.append(sent)
    line = " ".join(kept).strip()
    if len(line) > limit:
        line = line[: limit - 1].rstrip() + "…"
    return line


def _step_line(node: ArchNode, flow: ArchFlow) -> str:
    """One simple explanatory line for a diagram box."""
    if node.kind == "start":
        # Region-seeded flows carry a concrete user trigger as the label
        # ("User opens the 'X' page", "Stored app state triggers this
        # action") — say it plainly unless it is a generic kind label.
        if node.label and node.label not in _GENERIC_START_LABELS:
            return f"{node.label}."
        entry = flow.entry
        kind = entry.kind if entry else ""
        phrases = {
            "route_handler": "An HTTP request arrives for this endpoint.",
            "streamlit_app": "The user opens the interactive app interface.",
            "framework_app": "The web application framework starts the app.",
            "wsgi_app": "A WSGI/ASGI server receives a request.",
            "asgi_app": "An ASGI server receives a request.",
            "cli_command": "The user runs a command in the terminal.",
            "script_main": "The program runs as a standalone script.",
            "script_candidate": "A script entry point runs.",
            "langgraph_workflow": "The workflow graph is invoked.",
            "django_management": "A management command runs.",
        }
        return phrases.get(kind, "Execution begins here.")
    if node.kind == "external":
        name = (node.label or "").strip()
        if name:
            shown = name[:1].upper() + name[1:]
            return f"Calls out to {shown}, an external service, and uses the result."
        return "The code sends work to an outside service and uses the result."
    if node.kind == "storage":
        return _storage_line(node)
    if node.kind == "output":
        return "The final result is returned to the user or caller."
    return _stage_line(node, flow)


def _purpose_clause(node: ArchNode) -> str:
    """What this step does, in plain English, from its name/signature.

    Only describes what the identifier, signature, or docstring support —
    never invents behavior. A real docstring is the strongest evidence and
    wins over name-based heuristics.
    """
    doc = docstring_first_sentence(node.docstring or "")
    if doc:
        return doc if doc.endswith((".", "!", "?")) else f"{doc}."

    label = node.label
    if label.endswith(" (top-level)"):
        return "The app's main script runs and calls the features below."

    fn_name = label.rpartition(".")[2] if "." in label else label
    fn_words = [w for w in _words(fn_name) if w not in {"self", "cls"}]

    # Constructors: "__init__" -> "Creates and configures X."
    if fn_words and fn_words[0] in {"init", "initialize", "setup"}:
        cls_name = ""
        if "." in label:
            cls_name = label.rpartition(".")[0]
        elif " (" in label:
            cls_name = label.partition(" (")[2].rstrip(")")
        concept = _class_concept(cls_name) if cls_name else ""
        if concept:
            return f"Creates and configures the {concept}."
        return "Creates and configures a component."

    # Data-loading helpers.
    if fn_words[:2] in (["load", "data"], ["load", "all"], ["reload", "data"]):
        return "Loads the data files this feature needs."

    # Text extraction from uploads.
    if "extract" in fn_words and "text" in fn_words:
        return "Turns an uploaded file into plain text."

    # Bare loaders/fetchers with nothing more specific to say.
    if fn_words and fn_words[0] in {"load", "fetch", "retrieve"} and len(fn_words) <= 2:
        return "Loads the data this feature needs."

    # Fall back to describing the parameters the function works with.
    return _param_phrase(node.signature or "")


def _storage_line(node: ArchNode) -> str:
    """Plain-English line for a storage step, from its detected label."""
    label = (node.label or "").lower()
    if "file" in label or "disk" in label:
        return "Reads from or writes to files on disk."
    if "cache" in label:
        return "Reads from or writes a cache."
    if "database" in label or " db" in label or "sql" in label:
        return "Reads from or writes a database."
    return "Reads from or writes stored data."


def _stage_line(node: ArchNode, flow: ArchFlow) -> str:
    """Plain-English line for a processing step, from name + edge evidence.

    Describes only what the traced edges prove: whether the step calls
    external services/data stores, and whether it is a fallback or
    possibly-incomplete step. Unlabeled multiple call paths are treated
    as sequential possibilities, never as decisions.
    """
    by_id = {n.node_id: n for n in flow.nodes}
    successors = [
        by_id[e.dst]
        for e in flow.edges
        if e.src == node.node_id and e.dst in by_id
    ]

    sentences: list[str] = []
    purpose = _purpose_clause(node)
    if purpose:
        sentences.append(purpose)
    else:
        sentences.append("Performs a processing step inside the application.")

    if any(s.kind == "external" for s in successors):
        sentences.append("It sends part of the work to an outside service.")
    if any(s.kind == "storage" for s in successors):
        sentences.append("It reads from or writes stored data.")
    if node.fallback:
        sentences.append("It covers a fallback or recovery path.")
    if node.caution == "placeholder_or_stub":
        sentences.append("May be incomplete — see Limitations.")
    return " ".join(sentences)


def _step_flags(node: ArchNode) -> tuple[str, ...]:
    flags: list[str] = []
    if node.fallback:
        flags.append("fallback path")
    if node.caution == "placeholder_or_stub":
        flags.append("may be incomplete")
    return tuple(flags)


def _ordered_nodes(flow: ArchFlow) -> list[ArchNode]:
    """Flow nodes in display order (same ordering the page uses)."""
    nodes = [n for n in flow.nodes if n.step_no > 0 or n.kind == "start"]
    return sorted(nodes, key=lambda n: (n.step_no or 99, n.node_id))


def _processing_stage(node: ArchNode) -> str:
    """Map implementation helpers to a small set of meaningful stages."""
    label = f"{node.label} {node.detail}".lower()
    if node.kind == "start":
        return "trigger"
    if node.kind in {"external", "storage", "output"}:
        return node.kind
    if any(word in label for word in (
        "transcrib", "voice", "audio",
    )):
        return "input"
    if any(word in label for word in (
        "classif", "route", "tool router", "multilingual",
        "normalize",
    )) or "eligibility" in label:
        return "classify"
    if any(word in label for word in (
        "calculator", "calculate", "math",
    )) or "arithmetic" in label:
        return "calculate"
    if any(word in label for word in (
        "rag", "retriev", "vector", "embed", "rerank",
        "search", "document", "fallback",
    )):
        return "retrieve"
    if any(word in label for word in (
        "generate", "answer", "completion", "summar",
        "llm", "groq", "chat",
    )) and "chat history" not in label:
        return "respond"
    if any(word in label for word in (
        "session", "history", "title",
    )) and "history" in label:
        return "session"
    return "process"


_STAGE_TITLES = {
    "trigger": "",
    "input": "Process Voice Input",
    "classify": "Classify the Request",
    "calculate": "Calculate the Answer",
    "retrieve": "Retrieve Relevant Information",
    "respond": "Generate the Response",
    "session": "Update Chat Session",
    "process": "Process the Request",
}


def _collapse_processing_stages(nodes: list[ArchNode]) -> list[ArchNode]:
    """Collapse helper-only repetitions while retaining real stage branches."""
    collapsed: list[ArchNode] = []
    for node in nodes:
        stage = _processing_stage(node)
        if node.kind not in {"start", "external", "storage", "output"}:
            title = _STAGE_TITLES.get(stage)
            if title and stage != "process":
                previous = collapsed[-1] if collapsed else None
                if previous is not None:
                    previous_stage = _processing_stage(previous)
                    if previous_stage == stage:
                        continue
                node = replace(
                    node,
                    title=title,
                    detail=title,
                    explanation=(
                        f"{title} is the main processing stage represented "
                        "by this part of the traced workflow."
                    ),
                )
        collapsed.append(node)
    return collapsed


def _is_setup_noise(node: ArchNode) -> bool:
    """Hide non-user-facing setup calls from the readable diagram only."""
    label = node.label.lower()
    function = label.rpartition(".")[2]
    if (
        function in {
            "__init__",
            "init",
            "initialize",
            "register_tool",
            "register_tools",
            "load_chat_history",
            "save_chat_history",
            "ensure_data_directory",
            "_ensure_data_directory",
            "get_custom_css",
            "load_css",
            "initialize_tools",
            "_initialize_tools",
            "_is_singleton_factory",
            "is_singleton_factory",
            "mkdir",
            "makedirs",
            "create_directory",
            "ensure_directory",
        }
        or function.startswith(
            (
                "_initialize_", "_init_", "initialize_", "init_", "setup_",
                "ensure_", "load_",
            )
        )
    ):
        return True
    detail = node.detail.lower()
    low_level_helpers = (
        "servicefactory",
        "pipelinetracer",
        "retrievalanalytics",
        "reliabilitylayer",
        "conflictdetector",
        "fallbackguard",
        "queryplanner",
        "queryclassifier",
        "queryrewriter",
        "querydecomposer",
        "retrievalrouter",
    )
    if any(helper in label for helper in low_level_helpers):
        return True
    return (
        "css" in label
        or "data directory" in detail
        or "dependency registration" in detail
        or any(call in detail for call in ("mkdir(", "makedirs("))
        or "register_tool(" in detail
    )


def _branch_outcomes(
    flow: ArchFlow,
    step: ArchNode,
    number_by_id: dict[str, int],
    title_by_id: dict[str, str],
) -> tuple[BranchOutcome, ...]:
    """Labeled outcomes of a GENUINE conditional edge only.

    Only edges carrying an explicit branch label (``branch via …`` from
    declared conditional edges) count — multiple unlabeled call paths are
    sequential possibilities, not decisions, and are never rendered as
    branches.
    """
    outcomes: list[BranchOutcome] = []
    for edge in flow.edges:
        if edge.src != step.node_id or not edge.label:
            continue
        label = edge.label.strip()
        if " via " in label:
            label = label.split(" via ", 1)[1].strip()
        elif label.startswith("branch"):
            label = label[len("branch"):].strip(" :—-") or label
        else:
            continue  # unlabeled / non-branch edge
        target_no = number_by_id.get(edge.dst, 0)
        if target_no == 0:
            continue
        outcomes.append(
            BranchOutcome(
                label=label,
                target_number=target_no,
                target_title=title_by_id.get(edge.dst, "next step"),
            )
        )
    # De-duplicate identical outcomes.
    seen: set[tuple[str, int]] = set()
    unique: list[BranchOutcome] = []
    for o in outcomes:
        key = (o.label, o.target_number)
        if key not in seen:
            seen.add(key)
            unique.append(o)
    return tuple(unique)


def build_flow_diagrams(
    flow: ArchFlow,
    *,
    max_steps: int = MAX_STEPS_PER_DIAGRAM,
) -> tuple[FlowDiagram, ...]:
    """Split a flow into connected vertical diagrams of <= ``max_steps``.

    Every traced step is preserved across the parts — nothing is dropped
    to fit the budget. Part captions make the continuation explicit.
    """
    ordered = [
        node for node in _ordered_nodes(flow) if not _is_setup_noise(node)
    ]
    ordered = _collapse_processing_stages(ordered)
    if not ordered:
        return ()

    number_by_id = {n.node_id: (n.step_no or 0) for n in ordered}
    title_by_id = {
        n.node_id: _diagram_title(n, flow) for n in ordered
    }

    chunks = [
        ordered[i : i + max_steps]
        for i in range(0, len(ordered), max_steps)
    ]
    total = len(chunks)
    diagrams: list[FlowDiagram] = []
    for idx, chunk in enumerate(chunks):
        steps = tuple(
            DiagramStep(
                number=n.step_no or 0,
                title=_diagram_title(n, flow),
                line=_step_line(n, flow),
                kind=n.kind,
                flags=_step_flags(n),
                node_id=n.node_id,
            )
            for n in chunk
        )
        branch_pairs: list[tuple[int, tuple[BranchOutcome, ...]]] = []
        for step, node in zip(steps, chunk):
            outcomes = _branch_outcomes(
                flow, node, number_by_id, title_by_id
            )
            if outcomes:
                branch_pairs.append((step.number, outcomes))
        branches = tuple(branch_pairs)
        if total == 1:
            caption = flow.title
        else:
            caption = (
                f"{flow.title} — part {idx + 1} of {total} "
                f"(steps {chunk[0].step_no}–{chunk[-1].step_no})"
            )
        diagrams.append(
            FlowDiagram(caption=caption, steps=steps, branches=branches)
        )
    return tuple(diagrams)


# Trigger-box titles per entry kind — plain language, no framework or
# file names inside the diagram.
_START_TITLE = {
    "route_handler": "HTTP request arrives",
    "streamlit_app": "User opens the web app",
    "framework_app": "Web application starts",
    "wsgi_app": "Server receives a request",
    "asgi_app": "Server receives a request",
    "cli_command": "User runs a command",
    "script_main": "Script is run",
    "script_candidate": "Script entry point",
    "langgraph_workflow": "Workflow is invoked",
    "django_management": "Management command runs",
}


# Labels that carry no trigger information — produced by the generic
# per-kind fallbacks in the analysis layer.  Anything else on a start
# node is a concrete trigger worth showing verbatim.
_GENERIC_START_LABELS = frozenset(
    {
        "Streamlit app",
        "Application startup",
        "Workflow orchestration",
        "WSGI/ASGI entry",
        "Django management command",
        "Script entry point",
    }
)


def _diagram_title(node: ArchNode, flow: ArchFlow) -> str:
    """Public title used for both boxes and branch-outcome references."""
    if node.kind == "start":
        kind = flow.entry_kind or (flow.entry.kind if flow.entry else "")
        if kind == "route_handler":
            return node.label  # "HTTP request → /path" — endpoint is meaningful
        if node.label and node.label not in _GENERIC_START_LABELS:
            # Region-seeded flow: the trigger names the actual page/action.
            return node.label.rstrip(".")
        return _START_TITLE.get(kind, "Execution begins")
    if node.kind == "output":
        return node.label
    if node.kind == "external":
        return "Call external service"
    if node.kind == "storage":
        return "Read or write stored data"
    if node.title:
        return node.title
    return _plain_stage_title(node)


# ---------------------------------------------------------------------------
# Feature copy
# ---------------------------------------------------------------------------

def feature_intro(flow: ArchFlow) -> str:
    """One sentence explaining what the feature does and how it starts."""
    entry = flow.entry
    kind = entry.kind if entry else flow.entry_kind
    intros = {
        "route_handler": (
            f"Handles API requests to {flow.title.removeprefix('Route ')}."
        ),
        "streamlit_app": (
            "The main interactive interface — users click, type, and "
            "upload through it."
        ),
        "framework_app": "Starts the web application framework.",
        "wsgi_app": "Serves HTTP requests through a WSGI/ASGI server.",
        "asgi_app": "Serves HTTP requests through an ASGI server.",
        "cli_command": "Runs when the user types this command.",
        "script_main": "Runs as a standalone program entry point.",
        "script_candidate": "A possible script entry point (unverified).",
        "langgraph_workflow": "Runs a declared multi-step workflow graph.",
        "django_management": "Runs as a Django management command.",
    }
    intro = intros.get(kind, f"Triggered as a {kind.replace('_', ' ')}.")
    if kind == "streamlit_app":
        # Region-split flows name the specific page/feature in the start
        # node's trigger label — describe that instead of the whole app.
        start = next((n for n in flow.nodes if n.kind == "start"), None)
        if (
            start is not None
            and start.label
            and start.label not in _GENERIC_START_LABELS
        ):
            trigger = start.label[0].lower() + start.label[1:]
            return (
                "One part of the app's interactive interface — it runs "
                f"when {trigger}."
            )
    if entry is not None and entry.detail:
        detail = _clean_line(entry.detail, limit=120)
        if detail:
            return f"{intro} {detail}"
    return intro


def why_steps_matter(flow: ArchFlow) -> str:
    """Short explanation of why the important steps exist."""
    nodes = _ordered_nodes(flow)
    reasons: list[str] = []
    if any(n.kind == "external" for n in nodes):
        reasons.append(
            "Steps that call outside services exist because this feature "
            "delegates part of its work to external APIs."
        )
    if any(n.kind == "storage" for n in nodes):
        reasons.append(
            "Steps that read or write stored data exist so the feature "
            "can persist or retrieve information it needs."
        )
    if any(n.caution == "placeholder_or_stub" for n in nodes):
        reasons.append(
            "Steps marked 'may be incomplete' contain placeholder or "
            "disabled code — see Limitations."
        )
    if any(n.fallback for n in nodes):
        reasons.append(
            "Fallback steps exist so the feature can recover when the "
            "primary path fails."
        )
    if not reasons:
        reasons.append(
            "Each numbered step is a real processing stage traced through "
            "the code — together they turn the trigger into the result."
        )
    return " ".join(reasons[:3])


# ---------------------------------------------------------------------------
# HTML rendering
# ---------------------------------------------------------------------------

def _chip(text: str) -> str:
    return f'<span class="at-badge at-badge-warn">{html.escape(text)}</span>'


def _step_html(step: DiagramStep) -> str:
    flags = "".join(f" {_chip(f)}" for f in step.flags)
    line = (
        f'<div class="atfd-line">{html.escape(step.line)}</div>'
        if step.line
        else ""
    )
    return (
        f'<div class="atfd-step atfd-{html.escape(step.kind)}">'
        f'<div class="atfd-head">'
        f'<span class="atfd-num">{step.number}</span>'
        f'<span class="atfd-title">{html.escape(step.title)}</span>'
        f"{flags}"
        f"</div>{line}</div>"
    )


def _branch_html(
    step_number: int,
    outcomes: tuple[BranchOutcome, ...],
) -> str:
    cards = "".join(
        '<div class="atfd-branch">'
        f'<div class="atfd-branch-label">{html.escape(o.label)}</div>'
        f'<div class="atfd-branch-target">→ step {o.target_number}: '
        f"{html.escape(o.target_title)}</div>"
        "</div>"
        for o in outcomes
    )
    return (
        f'<div class="atfd-branches" data-step="{step_number}">'
        f"{cards}</div>"
    )


def diagram_html(diagram: FlowDiagram) -> str:
    """Render one FlowDiagram as self-contained vertical HTML."""
    branch_map = dict(diagram.branches)
    parts: list[str] = ['<div class="atfd">']
    for i, step in enumerate(diagram.steps):
        if i:
            parts.append('<div class="atfd-arrow">↓</div>')
        parts.append(_step_html(step))
        outcomes = branch_map.get(step.number)
        if outcomes:
            parts.append('<div class="atfd-arrow">↓</div>')
            parts.append(_branch_html(step.number, outcomes))
    parts.append("</div>")
    return "".join(parts)


def render_flow_diagrams(flow: ArchFlow) -> str:
    """Build and render all diagrams for one flow, with part captions."""
    diagrams = build_flow_diagrams(flow)
    if not diagrams:
        return ""
    blocks: list[str] = []
    for diagram in diagrams:
        if len(diagrams) > 1:
            blocks.append(
                f'<div class="atfd-caption">{html.escape(diagram.caption)}</div>'
            )
        blocks.append(diagram_html(diagram))
    return "".join(blocks)
