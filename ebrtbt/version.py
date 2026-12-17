"""코드 버전. 결과 파일에 함께 적어 어떤 코드로 만든 결과인지 나중에 확인한다.

* commit      git 커밋 (없으면 None: 저장소 밖이거나 git이 없는 서버)
* dirty       커밋하지 않은 변경이 있는 상태에서 실행했는가 (True면 commit만으로는 재현할 수 없다)
* source_hash 계산에 쓰는 소스(.py)와 기본 설정의 내용 해시. git이 없어도 나오고, dirty여도 코드가 같은지 견줄 수 있다.

값은 프로세스가 처음 물었을 때 한 번만 구한다. 오래 떠 있는 웹 서버에서는 "서버를 띄울 때의 코드"가 곧
실제로 돌고 있는 코드이기 때문이다 (그 뒤에 파일을 고쳐도 서버를 다시 띄우기 전에는 반영되지 않는다).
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
    """소스 파일 이름과 내용의 SHA-256 앞 12자리. 줄바꿈(CRLF/LF) 차이는 무시한다."""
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
