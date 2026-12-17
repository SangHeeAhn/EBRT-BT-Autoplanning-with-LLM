"""Code version. Written into result files so that the code that produced a result can be identified later.

* commit      git commit (None if absent: outside a repository, or a server without git)
* dirty       whether it ran with uncommitted changes (if True, the commit alone cannot reproduce it)
* source_hash content hash of the sources (.py) used for computation and the default config. Available without git, and lets code be compared even when dirty.

The values are computed only once, when the process first asks. On a long-running web server, "the code at server start" is
the code actually running (later file edits are not picked up until the server is restarted).
"""
from __future__ import annotations

import hashlib
import subprocess
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE_GLOBS = ("*.py", "ebrtbt/**/*.py", "brachyplan/**/*.py", "brachyplan/data/*.json", "config/default.json")


def _git(*args: str) -> str | None:
    try:
        r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10,
                           encoding="utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def source_hash(root: Path = ROOT) -> str:
    """First 12 characters of the SHA-256 of source file names and contents. Line-ending (CRLF/LF) differences are ignored."""
    files = sorted({p for g in SOURCE_GLOBS for p in root.glob(g)
                    if p.is_file() and "__pycache__" not in p.parts})
    h = hashlib.sha256()
    for p in files:
        h.update(p.relative_to(root).as_posix().encode("utf-8") + b"\0")
        h.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()[:12]


@lru_cache(maxsize=1)
def code_version() -> dict:
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no") if commit else None
    out = {"commit": commit[:12] if commit else None,
           "commit_date": _git("log", "-1", "--format=%cI") if commit else None,
           "dirty": bool(status) if status is not None else None,
           "source_hash": source_hash()}
    out["text"] = ((out["commit"] or "git 없음") + ("+수정됨" if out["dirty"] else "")
                   + f" #{out['source_hash']}")
    return out
