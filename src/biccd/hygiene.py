"""Fail-closed public hygiene and provider-agnosticism scanner.

Private double-blind identifiers are checked exclusively via one-way salted SHA-256
digests (never plaintext or reversible encodings) plus an optional external denylist file.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "venv",
        "build",
        "dist",
        "node_modules",
    }
)

_HYGIENE_SALT = "biccd-double-blind-hygiene-v1:"

# One-way salted SHA-256 digests of normalized private double-blind tokens, host segments,
# internal mentions, and bigrams.
_PRIVATE_TOKEN_DIGESTS: frozenset[str] = frozenset(
    {
        "13da95d3f8ccc84c8d695aa85eb70a66afa1c532b6b9c8ed978731e34557b7fd",
        "154040aa1a156270919fc9e5996e3cfa554130d9327c0dbfdc5b403ae0b3b1f8",
        "1aaa337f88a44a044bd8c7ea306320fdd39e0f8220b8febfd2af287e46462eeb",
        "3729725ff3e8d7c5f119870eb1462c966e2280f4a7893bedf153fc1b548f4b1e",
        "37ace6c399a531bd7c58a2bc823d0b97d7d698a2da87895f8ece1740b672391a",
        "7367032ee625a6b96c1fa0031d6d46434f9eb931f1fab16c25bdb633310a0a64",
        "805d043a33ecf029a0b02f63e3eb5c038c67dab9ceb1ef6e294b1691074503f7",
        "821130e6d5f0696230fafe525b0520e380c34241770c122f26a7be137adc67d4",
        "85bc192f98af9167a202f0eaf83efb95e3db8dabce5987203d01f85f7c4f04d6",
        "85ddd460c9e8f6af689f032bcb88893f1164da2a7ecab2255c7b41494ee0965e",
        "8b6defd96d02c1897a407fe4995bed29b6702fac890df82d3acb4737cba234ab",
        "8bf25498895dd2c33fc9a9a801f3406846825f63b3da62e24a603ab36e310516",
        "9c6734fd0c8ead704ec23ff68dd3fdf6e24f285c96af6bee366c0a80a0434805",
        "9e9d51c640477d870fa3f1a788b14792c6d83ff815c9fd13316c616e167b778c",
        "af72527c81ffbfe360acf72569a78c0cc482d610b67dc929b835577477501dd7",
        "b4b25647da870b886b6d4d8467860ddf72f577e0d9c43efd2143862f58ae5947",
        "b6fa35e1599d44c21ae032abde6bf22ee14170d7b76ff7b75da4323c53f3a216",
        "c53ce77dd2d419b1fde17282c48b666324acb8d3412cb6a6c4da1bdfc8691de0",
        "ce64fcde2acd5ea75a1bc3cf2c1935dc27a0641da6b18675b01035e7283c6dbb",
        "db11e7d3a94aaee8ce5be2c67d7bc1cbf66713949a8a92763dd5c535f74615a6",
        "e01f48347bc8299dc45117b9cf20dcd92e63aa00f331caba0b656f65d49dfbb9",
        "e8cd07d048eb369e564d2e896e8dea66092f5c347aef133708f7775a9855ca69",
        "eafd45be012e5dd8648c0bb2668d3668aeb139a10d01e221dc39954dc021014a",
        "ebe2b90d1b524e9adf3a869606c39e451cdce265505c0292dbe22a194b15dcf9",
        "eeeb7e41d40a1f19187375bb85b758c4382fd69a4f56d84272ee149523bd5008",
    }
)

_FORBIDDEN_FILENAME_RE = re.compile(r"^(?:AGEN[T]S|CLAU[D]E)\.md$")
_WORD_SEG_RE = re.compile(r"[a-z0-9]+")
_MENTION_RE = re.compile(r"@[a-z0-9][a-z0-9_-]*")
_COMPOUND_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)+")
_SLASH_TOK_RE = re.compile(r"[a-z0-9_-]+/[a-z0-9_-]*")


def hash_private_token(token: str) -> str:
    """Return the one-way salted SHA-256 hex digest of a normalized denylist token."""
    normalized = " ".join(str(token or "").strip().lower().split())
    return hashlib.sha256((_HYGIENE_SALT + normalized).encode("utf-8")).hexdigest()


def _extract_candidate_tokens(line: str) -> set[str]:
    """Extract normalized tokens, host segments, @mentions, compounds, slash prefixes, and bigrams."""
    low = line.lower()
    tokens: set[str] = set()
    words = _WORD_SEG_RE.findall(low)
    for word in words:
        tokens.add(word)
        alpha_prefix = re.sub(r"\d+$", "", word)
        if alpha_prefix and alpha_prefix != word:
            tokens.add(alpha_prefix)
    for first, second in zip(words, words[1:], strict=False):
        tokens.add(f"{first} {second}")
    for mention in _MENTION_RE.findall(low):
        tokens.add(mention)
    for compound in _COMPOUND_RE.findall(low):
        tokens.add(compound)
    for slash_tok in _SLASH_TOK_RE.findall(low):
        tokens.add(slash_tok)
        prefix = slash_tok.split("/", 1)[0] + "/"
        tokens.add(prefix)
    return tokens


@dataclass(frozen=True)
class HygieneRule:
    rule_id: str
    pattern: re.Pattern[str]
    scope: str = "all"


def _build_rules() -> tuple[HygieneRule, ...]:
    workflow_pat = "|".join(
        [
            r"\bspend[_]ledger\b",
            r"\bhard[_]cap_usd\b",
            r"\bbudget[_]usd_cap\b",
            r"\bresearch[-]state\.yaml\b",
            r"\bremediation[_]trace\b",
            r"\bara/manifest\.json\b",
            r"\bCI[_]REGISTRY\b",
        ]
    )
    lab_code_pat = "|".join(
        [
            r"\b[Ss]tage[-_\s]?[0-3]\b",
            r"\b[Ll]oop[-_\s]?[1-3]\b",
            r"\bPage[-_\s]?1[0]\b",
            r"\bauthor[_]review\b",
            r"\bMR\s*![0-9]+\b",
            r"\bR[2]-1\b",
            r"\bC-[v]3\b",
            r"\bKS[1-3]\b",
            r"\bArm[\s_]?(?:[0-2]|3b)\b",
            r"\bArm[02]_\w*",
            r"\bJ[1-4](?:_strat)?\b",
            r"\bJ12[3]\b",
            r"\bA[R]A\b",
            r"\bTA-0[1-8]\b",
            r"\bTB-[01][0-9]\b",
            r"\b(?:Item|Note)\s*#[0-9]+\b",
            r"\bnote2[3]\d{2}\b",
            r"\bn2[3]\d{2}\b",
            r"\bwhowhen_omit_46[0]\b",
        ]
    )
    banned_model_pat = "|".join(
        [
            r"\bclaud[e][-_a-z0-9.]*",
            r"\banthropi[c](?:/[a-z0-9._-]+)?\b",
            r"\bgpt-oss-12[0]b[a-z0-9._:-]*",
        ]
    )
    vendor_url_pat = r"(?:api\.togeth[e]r\.(?:ai|xyz)|\btogeth[e]r(?:\s+ai|_api_key|\.(?:ai|xyz))\b)"
    src_vendor_pat = "|".join(
        [
            r"https?://api\.openai\.com",
            r"openrouter\.ai",
            r"api\.togeth[e]r",
            r"\btogeth[e]r\b",
            r"api\.fireworks\.ai",
            r"api\.deepinfra\.com",
        ]
    )
    internal_host_pat = r"\b[a-z0-9-]+\.internal\b"
    gpu_pat = "|".join(
        [
            r"torch\.cuda",
            r"nvidia[-]smi",
            r"CUDA[_]VISIBLE_DEVICES",
            r"NVIDIA[_]VISIBLE_DEVICES",
            r"\bcuda:[0-9]+",
            r"\brtx [3]080\b",
        ]
    )
    local_path_pat = r"(?:(?<=[\s'\"(=])|^)/(?:srv/|home/[A-Za-z0-9._-]+/|Users/[A-Za-z0-9._-]+/)"
    private_ip_pat = (
        r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
        r"192\.168\.\d{1,3}\.\d{1,3}|"
        r"172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3})\b"
    )
    secret_pat = "|".join(
        [
            r"\bsk-[A-Za-z0-9]{24,}\b",
            r"\bglpat-[A-Za-z0-9_-]{16,}\b",
            r"\bghp_[A-Za-z0-9]{20,}\b",
            r"\btgp_v1_[A-Za-z0-9_-]{16,}\b",
        ]
    )

    return (
        HygieneRule("internal_workflow_artifact", re.compile(workflow_pat, re.IGNORECASE), "all"),
        HygieneRule("internal_lab_code", re.compile(lab_code_pat), "all"),
        HygieneRule("banned_model_reference", re.compile(banned_model_pat, re.IGNORECASE), "all"),
        HygieneRule("hardcoded_disallowed_vendor_url", re.compile(vendor_url_pat, re.IGNORECASE), "all"),
        HygieneRule("hardcoded_provider_url_in_src", re.compile(src_vendor_pat, re.IGNORECASE), "src"),
        HygieneRule("internal_hostname", re.compile(internal_host_pat, re.IGNORECASE), "non_data"),
        HygieneRule("gpu_or_cuda_directive", re.compile(gpu_pat, re.IGNORECASE), "all"),
        HygieneRule("absolute_local_path", re.compile(local_path_pat), "all"),
        HygieneRule("private_ip_address", re.compile(private_ip_pat), "all"),
        HygieneRule("credential_or_api_key", re.compile(secret_pat), "all"),
    )


def _load_external_denylist(denylist_path: Path) -> tuple[list[HygieneRule], list[dict[str, object]]]:
    """Load optional external denylist file (one literal token or 're:<regex>' per line)."""
    if not denylist_path.is_file():
        return [], [
            {
                "file": str(denylist_path),
                "line": 0,
                "rule": "missing_denylist_file",
                "excerpt": f"External denylist file does not exist: {denylist_path}",
            }
        ]
    try:
        raw_lines = denylist_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return [], [
            {
                "file": str(denylist_path),
                "line": 0,
                "rule": "unreadable_denylist_file",
                "excerpt": f"Failed to read external denylist file: {exc}",
            }
        ]

    rules: list[HygieneRule] = []
    errors: list[dict[str, object]] = []
    for idx, raw in enumerate(raw_lines, start=1):
        entry = raw.strip()
        if not entry or entry.startswith("#"):
            continue
        if entry.startswith("re:"):
            expr = entry[3:].strip()
            if not expr:
                continue
            try:
                pat = re.compile(expr, re.IGNORECASE)
            except re.error as exc:
                errors.append(
                    {
                        "file": str(denylist_path),
                        "line": idx,
                        "rule": "invalid_denylist_regex",
                        "excerpt": f"Invalid regex in denylist: {exc}",
                    }
                )
                continue
        else:
            pat = re.compile(re.escape(entry), re.IGNORECASE)
        rules.append(HygieneRule(f"external_denylist:{idx}", pat, "all"))
    return rules, errors


def list_repository_files(repo_root: Path) -> list[Path]:
    """List git-tracked files when repo_root is a git root, falling back to a clean filesystem walk."""
    if not repo_root.is_dir():
        return []
    if (repo_root / ".git").exists():
        try:
            out = subprocess.check_output(
                ["git", "-C", str(repo_root), "ls-files"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            tracked = [repo_root / line for line in out.splitlines() if line.strip()]
            if tracked:
                return [p for p in tracked if p.is_file()]
        except (OSError, subprocess.CalledProcessError):
            pass

    files: list[Path] = []
    for path in sorted(repo_root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(repo_root).parts
        if any(part in _SKIP_DIRS or part.endswith(".egg-info") for part in rel_parts):
            continue
        files.append(path)
    return files


def scan_repository(
    repo_root: Path,
    *,
    denylist_file: Path | str | None = None,
    extra_private_digests: frozenset[str] | None = None,
) -> list[dict[str, object]]:
    """Scan all repository files and return hygiene violations (empty == clean; fails closed)."""
    target = Path(repo_root)
    if not target.exists():
        return [
            {
                "file": str(target),
                "line": 0,
                "rule": "missing_target_repo",
                "excerpt": f"Target repository path does not exist: {target}",
            }
        ]
    if not target.is_dir():
        return [
            {
                "file": str(target),
                "line": 0,
                "rule": "invalid_target_repo",
                "excerpt": f"Target repository path is not a directory: {target}",
            }
        ]

    root = target.resolve()
    files = list_repository_files(root)
    if not files:
        return [
            {
                "file": str(root),
                "line": 0,
                "rule": "empty_target_repo",
                "excerpt": f"Target repository directory yielded 0 scannable files: {root}",
            }
        ]

    rules = list(_build_rules())
    violations: list[dict[str, object]] = []

    resolved_denylist = denylist_file
    if resolved_denylist is None:
        env_path = os.environ.get("BICCD_HYGIENE_DENYLIST", "").strip()
        if env_path:
            resolved_denylist = env_path
    if resolved_denylist is not None:
        ext_rules, ext_errors = _load_external_denylist(Path(resolved_denylist))
        if ext_errors:
            return ext_errors
        rules.extend(ext_rules)

    digest_set = _PRIVATE_TOKEN_DIGESTS | (extra_private_digests or frozenset())

    for path in files:
        rel = path.relative_to(root).as_posix()
        if _FORBIDDEN_FILENAME_RE.match(path.name):
            violations.append(
                {"file": rel, "line": 0, "rule": "forbidden_internal_doc", "excerpt": path.name}
            )
            continue
        try:
            raw = path.read_bytes()
        except OSError as exc:
            violations.append(
                {
                    "file": rel,
                    "line": 0,
                    "rule": "unreadable_file",
                    "excerpt": f"Failed to read file: {exc}",
                }
            )
            continue
        if b"\x00" in raw[:4096]:
            continue
        text = raw.decode("utf-8", errors="replace")
        is_src = rel.startswith("src/")
        is_data = rel.startswith("data/")

        for line_no, line in enumerate(text.splitlines(), start=1):
            for tok in _extract_candidate_tokens(line):
                if hash_private_token(tok) in digest_set:
                    violations.append(
                        {
                            "file": rel,
                            "line": line_no,
                            "rule": "private_identifier_digest",
                            "excerpt": line.strip()[:140],
                        }
                    )
                    break

            for rule in rules:
                if rule.scope == "src" and not is_src:
                    continue
                if rule.scope == "non_data" and is_data:
                    continue
                if rule.pattern.search(line):
                    violations.append(
                        {
                            "file": rel,
                            "line": line_no,
                            "rule": rule.rule_id,
                            "excerpt": line.strip()[:140],
                        }
                    )
    return violations
