"""Config file loading — constraint table, institutional criteria, LLM endpoint.

The default is `config/default.json`. Pass a file adapted to the institutional protocol
via `--config` or the environment variable `EBRTBT_CONFIG`. When moving to a server,
only `EBRTBT_LLM_BASE_URL` and `EBRTBT_LLM_MODEL` need to change.

A hash of the constraint table is provided as well, to record which values the guard checked against.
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
    aim: float | None           # planning aim (warning)
    limit: float | None         # limit (rejection)
    alpha_beta: float
    type: str = "oar"           # "target" | "oar"
    aim_upper: float | None = None   # upper-bound aim such as CTV-HR D90 < 95 Gy (warning only)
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
        """Hash of the constraint table + required structures + α/β (for the check record)."""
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
        """α/β of a structure. If it is not in the constraint table, decided by the target naming rule."""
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
    """Overlay the user config on the default config (partial files allowed)."""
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
    """Add the ROI aliases from the config to brachyplan's name normalization table."""
    from brachyplan.io import struct_to_mask
    for k, v in (cfg.raw.get("roi_aliases") or {}).items():
        struct_to_mask.ROI_ALIASES[str(k).lower()] = str(v)
