"""Tree-sitter symbol extraction.

The parser is a pure function from bytes to symbols; it never touches git,
SQLite or the network.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath

from tree_sitter_language_pack import get_parser

from priorart.core import bounded_body

LANGS = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".rb": "ruby",
    ".php": "php",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cs": "csharp",
}

SUPPORTED_LANGS: tuple[str, ...] = tuple(sorted(set(LANGS.values())))

KIND_BY_TYPE = {
    "function_definition": "function",
    "function_declaration": "function",
    "function_item": "function",
    "method_definition": "method",
    "method_declaration": "method",
    "method": "method",
    "singleton_method": "method",
    "class_definition": "class",
    "class_declaration": "class",
    "class_specifier": "class",
    "class": "class",
    "module": "module",
    "struct_item": "struct",
    "struct_specifier": "struct",
    "struct_declaration": "struct",
    "trait_item": "trait",
    "impl_item": "impl",
    "interface_declaration": "interface",
    "type_alias_declaration": "type_alias",
    "enum_declaration": "enum",
    "enum_item": "enum",
}

MAX_FILE_BYTES = 1_000_000

# Representation v2: symbol texts carry a bounded body excerpt so that dense
# and lexical retrieval see behavior, not only names and docstrings.
BODY_EXCERPT_CHARS = 800
EMBED_TEXT_MAX_CHARS = 2200
DOCSTRING_MAX_CHARS = 500
MODULE_DOCSTRING_MAX_CHARS = 1000
EMBED_TEXT_FORMAT = "kind-qualname-file-signature-docstring-body800-v2"
SEARCH_TEXT_FORMAT = "qualname-path-signature-docstring-body800-v2"

_JS_LANGS = frozenset({"typescript", "tsx", "javascript"})
_DOC_LINE_PREFIX = re.compile(r"^\s*\* ?")


@dataclass
class Symbol:
    path: str
    name: str
    qualname: str
    kind: str
    lang: str
    line: int
    end_line: int
    signature: str
    full_signature: str
    docstring: str
    body: str
    search_text: str
    embed_text: str
    visibility: str = "public"


@dataclass
class ParseResult:
    symbols: list[Symbol]
    # ok: parsed cleanly; partial: syntax errors but symbols extracted;
    # empty: parsed cleanly, no symbols; unsupported: no parser;
    # error: syntax errors and no symbols, or parser raised.
    status: str
    detail: str | None = None


_parsers: dict[str, object] = {}
_parser_errors: dict[str, str] = {}


def _parser(lang: str):
    if lang not in _parsers:
        try:
            _parsers[lang] = get_parser(lang)
        except Exception as err:  # noqa: BLE001 - language packs raise varied errors
            _parsers[lang] = None
            _parser_errors[lang] = f"{type(err).__name__}: {err}"
    return _parsers[lang]


def preflight_parsers(langs) -> dict[str, str]:
    """Load parsers up front; return per-language failure reasons."""
    failures: dict[str, str] = {}
    for lang in sorted(set(langs)):
        if _parser(lang) is None:
            failures[lang] = _parser_errors.get(lang, "unknown error")
    return failures


def parse_source(data: bytes, lang: str, rel_path: str) -> ParseResult:
    parser = _parser(lang)
    if parser is None:
        detail = f"no parser available for language {lang!r}"
        reason = _parser_errors.get(lang)
        if reason:
            detail = f"{detail} ({reason})"
        return ParseResult([], "unsupported", detail)
    try:
        tree = parser.parse(data)
    except Exception as err:  # noqa: BLE001 - tree-sitter raises varied errors
        return ParseResult([], "error", f"parser raised {type(err).__name__}: {err}")
    out: list[Symbol] = []
    lines = data.decode("utf-8", "replace").split("\n")
    exports = _file_exports(tree.root_node, data, lang)
    module_symbol = _module_symbol(tree.root_node, data, lang, rel_path)
    if module_symbol is not None:
        out.append(module_symbol)
    _walk(tree.root_node, data, lines, [], out, lang, rel_path, exports)
    if tree.root_node.has_error:
        if out:
            return ParseResult(out, "partial", "source contains syntax errors")
        return ParseResult([], "error", "source contains syntax errors")
    if not out:
        return ParseResult([], "empty", None)
    return ParseResult(out, "ok", None)


def _node_text(node, data: bytes) -> str:
    return data[node.start_byte : node.end_byte].decode("utf-8", "replace")


def _module_identity(rel_path: str) -> tuple[str, str]:
    """Return ``(name, qualname)`` for a module-level docstring symbol."""
    pure = PurePosixPath(rel_path)
    if pure.stem in ("__init__", "mod", "lib"):
        parent_parts = [part for part in pure.parent.parts if part not in ("", ".")]
        if parent_parts:
            return parent_parts[-1], ".".join(parent_parts)
    parts = [*pure.parent.parts, pure.stem]
    cleaned = [part for part in parts if part not in ("", ".")]
    return pure.stem, ".".join(cleaned) if cleaned else pure.stem


def _module_symbol(root, data: bytes, lang: str, rel_path: str) -> Symbol | None:
    """Emit a ``module`` symbol when the file starts with a module docstring."""
    doc, end_line = _module_docstring(root, data, lang)
    if not doc:
        return None
    name, qualname = _module_identity(rel_path)
    signature = f"module {qualname}"
    excerpt = bounded_body(doc, BODY_EXCERPT_CHARS)
    search_text = "\n".join(part for part in (qualname, rel_path, signature, doc) if part)
    embed_text = "\n".join(
        part for part in (f"module {qualname}", f"file: {rel_path}", signature, excerpt) if part
    )[:EMBED_TEXT_MAX_CHARS]
    visibility = "private" if name.startswith("_") and name != "__init__" else "public"
    return Symbol(
        path=rel_path,
        name=name,
        qualname=qualname,
        kind="module",
        lang=lang,
        line=1,
        end_line=end_line,
        signature=signature,
        full_signature=signature,
        docstring=doc,
        body=doc,
        search_text=search_text,
        embed_text=embed_text,
        visibility=visibility,
    )


def _module_docstring(root, data: bytes, lang: str) -> tuple[str, int]:
    if lang == "python":
        return _python_module_docstring(root, data)
    if lang == "rust":
        return _rust_module_docstring(root, data)
    return "", 1


def _python_module_docstring(root, data: bytes) -> tuple[str, int]:
    if not root.named_children:
        return "", 1
    first = root.named_children[0]
    expr = (
        first.named_children[0]
        if first.type == "expression_statement" and first.named_children
        else first
    )
    if expr.type != "string":
        return "", 1
    text = _python_string_content(expr, data)
    return (text[:MODULE_DOCSTRING_MAX_CHARS], first.end_point.row + 1) if text else ("", 1)


def _rust_module_docstring(root, data: bytes) -> tuple[str, int]:
    chunks: list[str] = []
    end_line = 1
    for child in root.named_children:
        raw = _node_text(child, data).strip()
        if child.type == "line_comment" and raw.startswith("//!"):
            chunks.append(raw[3:].strip())
            end_line = child.end_point.row + 1
            continue
        if child.type == "block_comment" and raw.startswith("/*!") and raw.endswith("*/"):
            chunks.append(_clean_block_comment(raw[3:-2]))
            end_line = child.end_point.row + 1
            continue
        break
    return "\n".join(chunks).strip()[:MODULE_DOCSTRING_MAX_CHARS], end_line


def _kind(node) -> str | None:
    kind = KIND_BY_TYPE.get(node.type)
    if kind is not None:
        return kind
    if node.type == "type_spec":
        for child in node.named_children:
            if child.type == "struct_type":
                return "struct"
            if child.type == "interface_type":
                return "interface"
        return "type_alias"
    return None


def _signature_block(node, data: bytes) -> str:
    """Full definition header up to (excluding) the body; empty for bodyless nodes."""
    body = node.child_by_field_name("body")
    if body is None:
        return ""
    return data[node.start_byte : body.start_byte].decode("utf-8", "replace").strip()


def _walk(  # noqa: PLR0913, PLR0917 - recursive tree walk context
    node,
    data: bytes,
    lines: list[str],
    parents,
    out: list[Symbol],
    lang: str,
    rel_path: str,
    exports: set[str] | None,
) -> None:
    next_parents = parents
    kind = _kind(node)
    if kind is not None:
        name = _node_name(node, data)
        if name:
            text = _node_text(node, data)
            qualname = ".".join([*parents, name])
            docstring = _docstring(node, data, lang)
            signature = text.split("\n", 1)[0][:200]
            full_signature = _signature_block(node, data) or signature
            body = "\n".join(lines[node.start_point.row : node.end_point.row + 1])
            excerpt = bounded_body(body, BODY_EXCERPT_CHARS)
            search_text = "\n".join(
                part for part in (qualname, rel_path, signature, docstring, excerpt) if part
            )
            embed_text = "\n".join(
                part
                for part in (
                    f"{kind} {qualname}",
                    f"file: {rel_path}",
                    signature,
                    docstring,
                    excerpt,
                )
                if part
            )[:EMBED_TEXT_MAX_CHARS]
            visibility = _visibility(node, data, lang, name, parents=parents, exports=exports)
            out.append(
                Symbol(
                    path=rel_path,
                    name=name,
                    qualname=qualname,
                    kind=kind,
                    lang=lang,
                    line=node.start_point.row + 1,
                    end_line=node.end_point.row + 1,
                    signature=signature,
                    full_signature=full_signature,
                    docstring=docstring,
                    body=body,
                    search_text=search_text,
                    embed_text=embed_text,
                    visibility=visibility,
                )
            )
            next_parents = [*parents, name]
    for child in node.named_children:
        _walk(child, data, lines, next_parents, out, lang, rel_path, exports)


def _node_name(node, data: bytes) -> str | None:
    child = node.child_by_field_name("name")
    if child is not None:
        return _node_text(child, data)
    if node.type in ("function_definition", "declaration", "field_declaration"):
        name = _declarator_name(node, data)
        if name is not None:
            return name
    for child in node.named_children:
        if child.type in _NAME_FALLBACKS:
            return _node_text(child, data)
    return None


_NAME_FALLBACKS = (
    "identifier",
    "field_identifier",
    "type_identifier",
    "property_identifier",
    "qualified_identifier",
)


def _declarator_name(node, data: bytes) -> str | None:
    decl = node.child_by_field_name("declarator")
    while decl is not None:
        if decl.type in _NAME_FALLBACKS:
            return _node_text(decl, data)
        nxt = decl.child_by_field_name("declarator")
        if nxt is None:
            break
        decl = nxt
    return None


def _file_exports(root, data: bytes, lang: str) -> set[str] | None:
    """Return explicit module export names when declared, or ``None``."""
    if lang == "python":
        return _python_dunder_all(root, data)
    if lang in _JS_LANGS:
        return _js_named_exports(root, data)
    return None


def _python_dunder_all(root, data: bytes) -> set[str] | None:
    for child in root.named_children:
        node = child
        if node.type == "expression_statement" and node.named_children:
            node = node.named_children[0]
        if node.type != "assignment":
            continue
        left = node.child_by_field_name("left")
        right = node.child_by_field_name("right")
        if left is None or right is None or _node_text(left, data).strip() != "__all__":
            continue
        if right.type not in ("list", "tuple"):
            continue
        return {
            text
            for elem in right.named_children
            if elem.type == "string" and (text := _python_string_content(elem, data))
        }
    return None


def _js_named_exports(root, data: bytes) -> set[str]:
    names: set[str] = set()
    for child in root.named_children:
        if child.type != "export_statement":
            continue
        for sub in child.named_children:
            if sub.type == "export_clause":
                for spec in sub.named_children:
                    if spec.type == "export_specifier":
                        local = spec.child_by_field_name("name")
                        if local is not None:
                            names.add(_node_text(local, data).strip())
    return names


def _visibility(  # noqa: PLR0913 - language-specific visibility dispatch
    node,
    data: bytes,
    lang: str,
    name: str,
    *,
    parents: list[str],
    exports: set[str] | None,
) -> str:
    if lang == "python":
        return _python_visibility(name, parents, exports)
    if lang == "rust":
        return _rust_visibility(node)
    if lang == "go":
        return "public" if name[:1].isupper() else "private"
    if lang in _JS_LANGS:
        return _js_visibility(node, data, name, parents, exports)
    return "private" if name.startswith("_") else "public"


def _python_visibility(name: str, parents: list[str], exports: set[str] | None) -> str:
    if not parents:
        if exports is not None:
            return "public" if name in exports else "private"
        return "private" if name.startswith("_") else "public"
    if name.startswith("_") or any(parent.startswith("_") for parent in parents):
        return "private"
    return "public"


def _rust_visibility(node) -> str:
    if any(child.type == "visibility_modifier" for child in node.children):
        return "public"
    parent = node.parent
    while parent is not None:
        if parent.type == "impl_item":
            # methods implementing a trait are part of the trait contract
            return "public" if parent.child_by_field_name("trait") is not None else "private"
        parent = parent.parent
    return "private"


def _js_visibility(
    node, data: bytes, name: str, parents: list[str], exports: set[str] | None
) -> str:
    if not parents:
        parent = node.parent
        while parent is not None and parent.type in (
            "lexical_declaration",
            "variable_declaration",
            "variable_declarator",
            "export_statement",
        ):
            if parent.type == "export_statement":
                return "public"
            parent = parent.parent
        return "public" if exports and name in exports else "private"
    if name.startswith(("#", "_")):
        return "private"
    for child in node.children:
        if child.type == "accessibility_modifier" and _node_text(child, data) == "private":
            return "private"
    return "public"


def _python_string_content(string_node, data: bytes) -> str:
    for child in string_node.named_children:
        if child.type == "string_content":
            return _node_text(child, data).strip()
    return ""


def _docstring(node, data: bytes, lang: str) -> str:
    if lang == "python":
        return _python_docstring(node, data)
    if lang == "rust":
        return _rust_docstring(node, data)
    if lang == "go":
        return _go_docstring(node, data)
    if lang in _JS_LANGS:
        return _js_docstring(node, data)
    return ""


def _python_docstring(node, data: bytes) -> str:
    body = node.child_by_field_name("body")
    if body is None or not body.named_children:
        return ""
    first = body.named_children[0]
    if first.type == "expression_statement":
        if not first.named_children:
            return ""
        first = first.named_children[0]
    if first.type != "string":
        return ""
    return _python_string_content(first, data)[:DOCSTRING_MAX_CHARS]


def _immediately_precedes(node, expected_row: int) -> bool:
    """True when ``node`` ends on the line immediately above ``expected_row``."""
    end_row, end_col = node.end_point
    # tree-sitter-rust line_comment includes its trailing newline, landing at (row+1, 0).
    return end_row == expected_row if end_col == 0 else end_row + 1 == expected_row


def _rust_docstring(node, data: bytes) -> str:
    lines: list[str] = []
    expected_row = node.start_point.row
    prev = node.prev_named_sibling
    while prev is not None:
        if prev.type == "attribute_item" and prev.end_point.row + 1 >= expected_row:
            expected_row = prev.start_point.row
            prev = prev.prev_named_sibling
            continue
        if prev.type == "line_comment" and _immediately_precedes(prev, expected_row):
            raw = _node_text(prev, data).strip()
            if raw.startswith("///") and not raw.startswith("////"):
                lines.append(raw[3:].strip())
                expected_row = prev.start_point.row
                prev = prev.prev_named_sibling
                continue
        if prev.type == "block_comment" and _immediately_precedes(prev, expected_row):
            raw = _node_text(prev, data).strip()
            if raw.startswith("/**") and not raw.startswith("/***") and raw.endswith("*/"):
                lines.append(_clean_block_comment(raw[3:-2]))
                break
        break
    if not lines:
        return ""
    return "\n".join(reversed(lines)).strip()[:DOCSTRING_MAX_CHARS]


def _go_docstring(node, data: bytes) -> str:
    anchor = node
    if (
        node.type == "type_spec"
        and node.parent is not None
        and node.parent.type == "type_declaration"
    ):
        anchor = node.parent
    return _leading_slash_comments(anchor, data)


def _js_docstring(node, data: bytes) -> str:
    anchor = node
    while anchor.parent is not None and anchor.parent.type in (
        "export_statement",
        "lexical_declaration",
        "variable_declaration",
        "variable_declarator",
    ):
        anchor = anchor.parent
    return _leading_slash_comments(anchor, data)


def _leading_slash_comments(anchor, data: bytes) -> str:
    lines: list[str] = []
    expected_row = anchor.start_point.row
    prev = anchor.prev_named_sibling
    while prev is not None and prev.type == "comment" and prev.end_point.row + 1 == expected_row:
        raw = _node_text(prev, data).strip()
        if raw.startswith("//"):
            lines.append(raw[2:].strip())
            expected_row = prev.start_point.row
            prev = prev.prev_named_sibling
            continue
        if raw.startswith("/*") and raw.endswith("*/"):
            inner = raw[3:-2] if raw.startswith("/**") else raw[2:-2]
            lines.append(_clean_block_comment(inner))
            break
        break
    if not lines:
        return ""
    return "\n".join(reversed(lines)).strip()[:DOCSTRING_MAX_CHARS]


def _clean_block_comment(inner: str) -> str:
    cleaned = [_DOC_LINE_PREFIX.sub("", line).strip() for line in inner.splitlines()]
    return "\n".join(line for line in cleaned if line)


def language_of(rel: str) -> str | None:
    """Language for a relative path, or ``None`` when unsupported."""
    return LANGS.get(PurePosixPath(rel).suffix)
