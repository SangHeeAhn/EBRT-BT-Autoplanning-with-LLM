"""설정 파일 로딩 — 제약표, 기관 기준, LLM endpoint.

기본값은 `config/default.json`. 기관 프로토콜에 맞게 바꾼 파일을
`--config` 또는 환경변수 `EBRTBT_CONFIG`로 넘긴다. 서버로 옮길 때는
`EBRTBT_LLM_BASE_URL`, `EBRTBT_LLM_MODEL`만 바꾸면 된다.

가드가 어떤 값으로 검사했는지 남기기 위해 제약표의 해시를 함께 제공한다.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "config" / "default.json"


@dataclass(frozen=True)
class Constraint:
    structure: str
    metric: str                 # "D90_Gy" | "D98_Gy" | "D2cm3_Gy" | "point_Gy"
    kind: str                   # "min" | "max"
    aim: float | None           # planning aim (경고)
    limit: float | None         # limit (거절)
    alpha_beta: float
    type: str = "oar"           # "target" | "oar"
    aim_upper: float | None = None   # CTV-HR D90 < 95 Gy 같은 상한 aim (경고만)
    note: str = ""

    @property
    def key(self) -> str:
        return f"{self.structure}.{self.metric}"

    def label(self) -> str:
        return f"{self.structure} {self.metric.replace('_Gy', '')}"


@dataclass
class Config:
    raw: dict
    constraints: tuple[Constraint, ...]
    path: str

    # ------------------------------------------------------------------
    @property
    def version(self) -> str:
        return str(self.raw.get("version", "unversioned"))

    @property
    def constraint_hash(self) -> str:
        """제약표 + 필수 구조물 + α/β의 해시 (검사 기록용)."""
        payload = {k: self.raw.get(k) for k in
                   ("constraints", "required_structures", "alpha_beta", "institution_checks")}
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:12]

    def section(self, name: str) -> dict:
        return self.raw.get(name) or {}

    def get(self, section: str, key: str, default=None):
        return self.section(section).get(key, default)

    @property
    def required_structures(self) -> tuple[str, ...]:
        return tuple(self.raw.get("required_structures") or ())

    def alpha_beta_of(self, structure: str) -> float:
        """구조물의 α/β. 제약표에 없으면 표적 이름 규칙으로 판단한다."""
        for c in self.constraints:
            if c.structure == structure:
                return c.alpha_beta
        ab = self.section("alpha_beta")
        is_target = structure in ("HR_CTV", "IR_CTV", "GTV", "PointA")
        return float(ab.get("target", 10.0) if is_target else ab.get("oar", 3.0))


def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | os.PathLike | None = None, overrides: dict | None = None) -> Config:
    """기본 설정 위에 사용자 설정을 덮어쓴다 (부분 파일 허용)."""
    with open(DEFAULT_PATH, encoding="utf-8") as fh:
        raw = json.load(fh)
    path = path or os.environ.get("EBRTBT_CONFIG")
    if path and Path(path).resolve() != DEFAULT_PATH:
        with open(path, encoding="utf-8") as fh:
            _deep_update(raw, json.load(fh))
    if overrides:
        _deep_update(raw, copy.deepcopy(overrides))

    llm = raw.setdefault("llm", {})
    if os.environ.get("EBRTBT_LLM_BASE_URL"):
        llm["base_url"] = os.environ["EBRTBT_LLM_BASE_URL"]
    if os.environ.get("EBRTBT_LLM_MODEL"):
        llm["model"] = os.environ["EBRTBT_LLM_MODEL"]

    ab = raw.get("alpha_beta") or {}
    cons = []
    for c in raw.get("constraints") or []:
        typ = c.get("type", "oar")
        if c["kind"] not in ("min", "max"):
            raise ValueError(f"constraint kind는 min/max: {c}")
        cons.append(Constraint(
            structure=c["structure"], metric=c["metric"], kind=c["kind"],
            aim=None if c.get("aim") is None else float(c["aim"]),
            limit=None if c.get("limit") is None else float(c["limit"]),
            alpha_beta=float(c.get("alpha_beta",
                                   ab.get("target", 10.0) if typ == "target" else ab.get("oar", 3.0))),
            type=typ,
            aim_upper=None if c.get("aim_upper") is None else float(c["aim_upper"]),
            note=str(c.get("note", "")),
        ))
    cfg = Config(raw=raw, constraints=tuple(cons), path=str(path or DEFAULT_PATH))
    apply_roi_aliases(cfg)
    return cfg


def apply_roi_aliases(cfg: Config) -> None:
    """설정의 ROI 별칭을 brachyplan의 이름 정규화 표에 더한다."""
    from brachyplan.io import struct_to_mask
    for k, v in (cfg.raw.get("roi_aliases") or {}).items():
        struct_to_mask.ROI_ALIASES[str(k).lower()] = str(v)
