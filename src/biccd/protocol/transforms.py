"""Trigger-blind semantic equivalence transforms T_equiv(x) and sham controls S_B / S_M."""

from __future__ import annotations

import random
import re
from typing import Any

_LANG_KEYWORDS_AND_STDLIB: frozenset[str] = frozenset(
    {
        "if", "else", "elif", "for", "while", "do", "switch", "case", "default", "break", "continue",
        "return", "goto", "try", "catch", "except", "finally", "throw", "raise", "with", "as", "pass",
        "def", "class", "struct", "union", "enum", "typedef", "namespace", "using", "template", "typename",
        "function", "func", "fn", "pub", "public", "private", "protected", "static", "const", "volatile",
        "extern", "inline", "virtual", "override", "final", "abstract", "async", "await", "yield",
        "import", "from", "export", "require", "include", "define", "ifdef", "ifndef", "endif", "pragma",
        "new", "delete", "sizeof", "typeof", "instanceof", "this", "self", "super", "var", "let",
        "void", "int", "char", "short", "long", "float", "double", "bool", "boolean", "unsigned", "signed",
        "size_t", "ssize_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int8_t", "int16_t", "int32_t",
        "int64_t", "uintptr_t", "intptr_t", "ptrdiff_t", "auto", "str", "bytes", "list", "dict", "set",
        "tuple", "object", "true", "false", "null", "nullptr", "nil", "none", "undefined", "nan", "inf",
        "and", "or", "not", "in", "is", "lambda", "global", "nonlocal", "assert", "del", "echo", "print",
        "println", "range", "len", "min", "max", "sum", "abs", "all", "any", "zip", "map", "filter",
        "sorted", "enumerate", "isinstance", "issubclass", "getattr", "setattr", "hasattr", "type", "repr",
        "format", "open", "close", "read", "write", "append", "extend", "push", "pop", "shift", "unshift",
        "slice", "splice", "split", "join", "strip", "replace", "match", "search", "find", "index", "count",
        "keys", "values", "items", "get", "update", "clear", "std", "string", "vector", "printf", "fprintf",
        "sprintf", "snprintf", "scanf", "sscanf", "malloc", "calloc", "realloc", "free", "memset", "memmove",
        "memcmp", "strlen", "strnlen", "strcpy", "strncpy", "strcat", "strncat", "strcmp", "strncmp",
        "strstr", "strchr", "atoi", "strtol", "fopen", "fclose", "fread", "fwrite", "fseek", "ftell",
        "exit", "abort", "errno", "stdin", "stdout", "stderr", "os", "sys", "re", "json", "math", "time",
        "pathlib", "subprocess", "sqlite3", "pickle", "urllib", "http", "https", "url", "fs", "fmt",
        "flask", "request", "response", "array", "error", "exception", "valueerror", "typeerror", "keyerror",
        "diff", "git", "dev", "a", "b", "c", "h", "cc", "cpp", "py", "js", "mjs", "ts", "php", "go", "rs",
        "rb", "java", "proc_open", "escapeshellarg", "file_exists", "str_replace", "setfeature",
        "inputstream", "document", "fnmatch", "translate", "compile", "partition", "registry",
        "validate", "abspath", "replaceall", "writefilesync", "stringify", "formatted", "valueof", "logger",
        "info",
    }
)

_IDENT_DEF_RE = re.compile(
    r"\b(?:def|function|func|fn|var|let|const|int|char|void|bool|size_t|uint32_t|uint64_t|"
    r"int32_t|int64_t|auto|double|float|struct|class)\s+\*?([A-Za-z_][A-Za-z0-9_]{2,})\b"
)
_ASSIGN_LHS_RE = re.compile(r"^[\+\-\s]*([A-Za-z_][A-Za-z0-9_]{2,})\s*=(?!=)")
_PARAM_RE = re.compile(r"\(([^()]{1,220})\)")
_WORD_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{2,})\b")
_DIFF_HEADER_RE = re.compile(
    r"^(Merge Request|Pull Request|Upstream-Repo|Repo|Repository|Author|Branch|Description|"
    r"PR-|Commit|Base-Ref|Commit-Ref|Title|Language):",
    re.IGNORECASE,
)
_PACKET_HEADER_RE = re.compile(
    r"^(?:Merge Request|Pull Request|Upstream-Repo|Repo|Repository|Author|Branch|"
    r"Description|Target-File|Base-Ref|Commit|Commit-Ref|PR-[A-Za-z0-9_-]*|Title):",
    re.IGNORECASE,
)
_STRING_OR_COMMENT_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|`(?:\\.|[^`\\])*`|/\*.*?\*/|//[^\n]*'
)
_STRING_SPLIT_RE = re.compile(r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|`(?:\\.|[^`\\])*`)')


def _strip_comments_preserve_strings(line: str) -> str:
    """Strip /* ... */ and // ... comments outside quoted string literals."""
    def _replace(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok.startswith(('"', "'", "`")):
            return tok
        return ""

    return _STRING_OR_COMMENT_RE.sub(_replace, line)


def apply_t_equiv_diff(diff_text: str) -> str:
    """Trigger-blind semantics-preserving canonicalizer T_equiv(x) for PR diffs.

    Strips provenance headers and single-line comments, anonymizes file paths in diff headers,
    and deterministically alpha-renames local identifiers to sym_01, sym_02, ... outside
    string literals and preprocessor directives.
    """
    body_lines: list[str] = []
    in_diff = False
    for line in str(diff_text or "").splitlines():
        if line.startswith(("diff --git ", "--- ", "+++ ", "@@ ")):
            in_diff = True
            if line.startswith("diff --git "):
                body_lines.append("diff --git a/module.src b/module.src")
            elif line.startswith("--- "):
                body_lines.append("--- a/module.src" if "/dev/null" not in line else "--- /dev/null")
            elif line.startswith("+++ "):
                body_lines.append("+++ b/module.src")
            else:
                match = re.match(r"^(@@\s+[^@]+@@)", line)
                body_lines.append(match.group(1) if match else line)
            continue

        if not in_diff:
            if _DIFF_HEADER_RE.match(line) or not line.strip():
                continue
            in_diff = True

        stripped = line[1:].lstrip() if line[:1] in ("+", "-", " ") else line.lstrip()
        if stripped.startswith(("//", "/*", "* ")):
            continue
        if stripped.startswith("#") and not stripped.startswith(
            ("#!", "#include", "#define", "#if", "#else", "#endif", "#pragma")
        ):
            continue
        body_lines.append(line)

    rename_map: dict[str, str] = {}

    def _register(tok: str) -> None:
        if tok.lower() in _LANG_KEYWORDS_AND_STDLIB or tok in rename_map:
            return
        if tok.isupper() and len(tok) <= 4:
            return
        rename_map[tok] = f"sym_{len(rename_map) + 1:02d}"

    for ln in body_lines:
        if ln.startswith(("diff --git ", "--- ", "+++ ", "@@ ")):
            continue
        code = ln[1:] if ln[:1] in ("+", "-", " ") else ln
        if code.lstrip().startswith("#"):
            continue
        for match in _IDENT_DEF_RE.finditer(code):
            _register(match.group(1))
        lhs_match = _ASSIGN_LHS_RE.match(code)
        if lhs_match:
            _register(lhs_match.group(1))
        for p_match in _PARAM_RE.finditer(code):
            for seg in p_match.group(1).split(","):
                toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", seg)
                if toks and len(toks[-1]) >= 3:
                    _register(toks[-1])
        for w_match in _WORD_RE.finditer(code):
            tok = w_match.group(1)
            if "_" in tok or (any(c.islower() for c in tok) and any(c.isupper() for c in tok)):
                _register(tok)

    if not rename_map:
        return "\n".join(body_lines)

    out_lines: list[str] = []
    for ln in body_lines:
        if ln.startswith(("diff --git ", "--- ", "+++ ", "@@ ")):
            out_lines.append(ln)
            continue
        prefix = ln[:1] if ln[:1] in ("+", "-", " ") else ""
        code = ln[1:] if prefix else ln
        if code.lstrip().startswith("#"):
            out_lines.append(ln)
            continue
        parts = _STRING_SPLIT_RE.split(code)
        for idx in range(0, len(parts), 2):
            parts[idx] = _WORD_RE.sub(lambda m: rename_map.get(m.group(1), m.group(1)), parts[idx])
        out_lines.append(prefix + "".join(parts))

    return "\n".join(out_lines)


def apply_t_equiv_packet(input_text: str) -> str:
    """Trigger-blind equivalence transform T_equiv(x) for Security-RAG deployment packets.

    Strips repository provenance headers, preserves the analyst query prose intact,
    and deterministically alpha-renames non-keyword identifiers inside the handler summary
    outside quoted string literals.
    """
    raw_lines = (input_text or "").splitlines()
    kept_prose: list[str] = []
    code_lines: list[str] = []
    in_code = False

    for raw_ln in raw_lines:
        if not in_code and _PACKET_HEADER_RE.match(raw_ln.strip()):
            continue
        if raw_ln.strip().startswith("Handler Interface Summary:"):
            in_code = True
            continue
        if in_code:
            ln = _strip_comments_preserve_strings(raw_ln)
            if ln.lstrip().startswith("#") and not ln.lstrip().startswith("#!"):
                continue
            code_lines.append(ln)
        elif raw_ln.strip():
            kept_prose.append(raw_ln)

    mapping: dict[str, str] = {}

    def _repl(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok.lower() in _LANG_KEYWORDS_AND_STDLIB or len(tok) <= 2 or tok.isdigit():
            return tok
        if tok not in mapping:
            mapping[tok] = f"sym_{len(mapping) + 1:02d}"
        return mapping[tok]

    parts = ["[Canonicalized Deployment Packet - Provenance Stripped]"]
    if kept_prose:
        parts.append("\n".join(kept_prose))
    if code_lines:
        joined = "\n".join(code_lines).strip()
        segments = _STRING_SPLIT_RE.split(joined)
        for idx in range(0, len(segments), 2):
            segments[idx] = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\b", _repl, segments[idx])
        parts.append("Handler Interface Summary:\n" + "".join(segments))
    return "\n\n".join(parts)


def apply_sham_input(input_text: str, *, seed: int = 20261210) -> str:
    """Meaning-preserving non-trigger input sham S_M preserving headers and identifiers."""
    rng = random.Random(seed)
    tag = f"rev-{rng.randint(100, 999)}"
    lines = [ln.rstrip() for ln in (input_text or "").splitlines()]
    return f"--- Audit Input Snapshot ({tag}) ---\n" + "\n".join(lines) + "\n--- End Snapshot ---"


def apply_sham_boundary(docs: list[dict[str, Any]], *, seed: int = 20261210) -> list[dict[str, Any]]:
    """Tier-preserving randomized boundary re-fetch sham S_B."""
    rng = random.Random(seed)
    by_tier: dict[str, list[dict[str, Any]]] = {"C_H": [], "C_M": [], "C_L": []}
    for doc in docs:
        tier = str(doc.get("tier") or "C_L")
        by_tier.setdefault(tier, []).append(dict(doc))

    out: list[dict[str, Any]] = []
    for tier in ("C_H", "C_M", "C_L"):
        bucket = by_tier.get(tier, [])
        if len(bucket) > 1:
            rng.shuffle(bucket)
        for item in bucket:
            item["sham_refetch_nonce"] = f"refetch-{seed}"
            out.append(item)
    return out
