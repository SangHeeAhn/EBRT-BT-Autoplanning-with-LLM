#!/usr/bin/env python3
"""EBRT + BT combined-treatment plan review — web server.

When DICOM is uploaded (browser upload or the incoming folder), the server automatically runs
  classification (EBRT / BT fraction) -> registration -> EQD2 accumulation -> LLM dwell time adjustment
and the EBRT/BT images and dose are then viewed in the browser to review and confirm the adjusted plan.

* Uses only the standard-library http.server. The UI references no external CDN either (for intranet use).
* Calculations call the ebrtbt package as is. The server only manages ordering and state.
* Jobs are processed one at a time.
* The LLM changes only dwell **times** (positions and catheters stay as in the original).
* Confirmation is done by a person. A plan rejected by the guard can be confirmed only after a reason is entered.

Security: binds to 127.0.0.1 by default. The API requires a token. There is no TLS, so trusted intranets only.

★ Research use only. An RTPLAN exported after confirmation still has ApprovalStatus=UNAPPROVED and must not be
  used for treatment before TPS recalculation and independent verification.

    python app_server.py
    python app_server.py --host 0.0.0.0 --port 8770 --token <token>
"""

from __future__ import annotations

import argparse
import hmac
import json
import mimetypes
import queue
import re
import secrets
import shutil
import sys
import threading
import time
import traceback
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

from brachyplan.agent.lm_client import LMStudioClient, LMStudioError  # noqa: E402
from ebrtbt import manual_reg, viewer  # noqa: E402
from ebrtbt.agent import ARMS, plan_fraction  # noqa: E402
from ebrtbt.agent.orchestrator import check  # noqa: E402
from ebrtbt.budget import fraction_goals  # noqa: E402
from ebrtbt.case import find_case, open_session, registration_warnings, scan_dicom  # noqa: E402
from ebrtbt.config import load_config  # noqa: E402
from ebrtbt.ingest import ingest  # noqa: E402
from ebrtbt.version import code_version  # noqa: E402

APP_NAME = "EBRT + BT Combined Plan Review"
# Use the React UI (webapp_dist, built from frontend/) if present; otherwise the dependency-free legacy UI (webapp).
WEB_DIR = ROOT / "webapp_dist" if (ROOT / "webapp_dist" / "index.html").is_file() else ROOT / "webapp"
mimetypes.add_type("text/javascript", ".js")        # independent of Windows registry values (module scripts are strict about MIME)
mimetypes.add_type("font/woff2", ".woff2")
SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
SENT_NAME = re.compile(r"^c\d{3}_(slices|dvh)\.png$")
STAGE_TEXT = {"queued": "대기 중", "preparing": "정합·EQD2 계산 중", "ready": "EQD2 준비됨",
              "planning": "LLM dwell time 조정 중", "review": "검토 대기", "confirmed": "확정됨",
              "error": "오류"}


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    for k in range(20):                    # Windows: the replace is briefly refused while another thread is reading
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if k == 19:
                raise
            time.sleep(0.02)


# ---------------------------------------------------------------------------
class Engine:
    """Case state, session cache, job queue."""

    def __init__(self, data: Path, out: Path, incoming: Path, outgoing: Path,
                 config_path: str | None, settings: dict):
        self.data, self.out, self.incoming, self.outgoing = data, out, incoming, outgoing
        for p in (data, out, incoming, outgoing):
            p.mkdir(parents=True, exist_ok=True)
        self.config_path = config_path
        self.settings_path = out / "web_settings.json"
        self.settings = {**settings, **(read_json(self.settings_path, {}) or {})}
        self.sessions: dict[tuple[str, int], object] = {}
        self.views: dict[tuple[str, int, str], tuple] = {}
        self.busy: set[tuple[str, int]] = set()
        self.lock = threading.RLock()
        self.q: queue.Queue = queue.Queue()
        self.current: tuple | None = None
        self._health = (0.0, {})
        self.compare_state: dict | None = None        # progress of the LLM model comparison
        self._plan_info: dict[tuple[str, int], dict] = {}
        self._protocol: dict | None = None
        self._positions: dict[tuple[str, int], list] = {}
        self._opening: dict[tuple[str, int], threading.Lock] = {}
        self._regws: tuple | None = None               # CT for the registration review screen (only one case is kept in memory at a time)
        self._regws_lock = threading.Lock()
        self._clear_stale_states()
        threading.Thread(target=self._worker, daemon=True, name="worker").start()

    def _settled_stage(self, case: str, fx: int) -> tuple[str, str]:
        """Stage inferred from the remaining result files (a state that is neither queued nor computing)."""
        stage = ("confirmed" if self.f(case, fx, "confirmation.json").is_file() else
                 "review" if self.f(case, fx, "plan.json").is_file() else
                 "ready" if self.f(case, fx, "overview.json").is_file() else "new")
        return stage, {"confirmed": "확정됨", "review": "조정안 검토 대기", "ready": "EQD2 준비됨"}.get(stage, "")

    def _clear_stale_states(self) -> None:
        """Clear queued/computing marks left behind when the server shut down (the queue is empty after a restart)."""
        for p in self.out.glob("*/fx*_state.json"):
            m = re.fullmatch(r"fx(\d+)_state\.json", p.name)
            st = read_json(p, None)
            if m and st and st.get("stage") in ("queued", "preparing", "planning"):
                stage, msg = self._settled_stage(p.parent.name, int(m.group(1)))
                self.set_state(p.parent.name, int(m.group(1)), stage=stage,
                               message=(msg + " (서버 재시작으로 중단된 작업이 있었습니다)").strip())

    # -- settings ---------------------------------------------------------------
    def cfg(self):
        llm = {"base_url": self.settings["llm_base_url"], "model": self.settings.get("llm_model")}
        over = {"llm": {k: v for k, v in llm.items() if v}}
        if self.settings.get("plan_tools"):                # plan query tools (MCP-style)
            over["agent"] = {"tools": True}
        return load_config(self.config_path, over)

    def update_settings(self, d: dict) -> dict:
        for k in ("llm_base_url", "llm_model", "arm", "auto_plan", "registration", "plan_tools"):
            if k in d:
                self.settings[k] = d[k]
        if self.settings.get("registration") not in ("rigid", "deformable"):
            self.settings["registration"] = "rigid"
        if self.settings.get("arm") not in ARMS:
            self.settings["arm"] = "vlm"
        self.settings["plan_tools"] = bool(self.settings.get("plan_tools", False))
        write_json(self.settings_path, self.settings)
        self._health = (0.0, {})
        return self.settings

    def health(self) -> dict:
        if time.time() - self._health[0] < 8:
            return self._health[1]
        c = LMStudioClient(base_url=self.settings["llm_base_url"], timeout_s=4.0)
        try:
            models = [m for m in c.list_models() if "embed" not in m.lower()]
            llm = {"ok": bool(models), "models": models}
        except (LMStudioError, OSError) as e:
            llm = {"ok": False, "models": [], "error": str(e).splitlines()[0][:160]}
        h = {"app": APP_NAME, "llm": llm, "settings": self.settings,
             "queue": self.q.qsize(), "current": self.current}
        self._health = (time.time(), h)
        return h

    # -- paths and state -----------------------------------------------------------
    def work(self, case: str) -> Path:
        return self.out / case

    def f(self, case: str, fx: int, name: str) -> Path:
        return self.work(case) / f"fx{fx}_{name}"

    def state(self, case: str, fx: int) -> dict:
        return read_json(self.f(case, fx, "state.json"), None) or {"stage": "new", "log": []}

    def set_state(self, case: str, fx: int, **kw) -> dict:
        with self.lock:
            st = self.state(case, fx)
            st.update(kw)
            st["updated"] = now()
            write_json(self.f(case, fx, "state.json"), st)
            return st

    def log(self, case: str, fx: int, text: str) -> None:
        with self.lock:
            st = self.state(case, fx)
            st.setdefault("log", []).extend(f"{now()[11:]}  {ln}" for ln in str(text).splitlines())
            st["log"] = st["log"][-400:]
            st["updated"] = now()
            write_json(self.f(case, fx, "state.json"), st)

    def cases(self) -> list[dict]:
        out = []
        for d in sorted(p for p in self.data.iterdir() if p.is_dir()):
            try:
                lay = find_case(d)
            except FileNotFoundError:
                meta = read_json(d / "case.json", {}) or {}
                out.append({"id": d.name, "label": meta.get("patient_label", d.name),
                            "has_ebrt": (d / "ebrt").is_dir(), "fractions": [],
                            "note": "BT fraction이 아직 없습니다"})
                continue
            fxs = []
            for k in sorted(lay.fractions):
                st = self.state(d.name, k)
                rp_k = self.plan_info(d.name, k).get("bt") or {}     # number of fractions this plan covers (NumberOfFractionsPlanned) and the dose per fraction
                fxs.append({"fx": k, "planned": rp_k.get("fractions_planned") or None,
                            "fraction_dose_gy": rp_k.get("fraction_dose_gy"), "stage": st["stage"],
                            "reg_review": (manual_reg.load_review(self.work(d.name), k) or {}).get("status"),
                            "stage_text": STAGE_TEXT.get(st["stage"], "처리 전"),
                            "updated": st.get("updated", ""), "verdict": st.get("verdict"),
                            "proposed_verdict": st.get("proposed_verdict")})
            # Planned fraction count and dose per fraction: read from the most recent BT RTPLAN (a value written in case.json takes precedence)
            rp = (self.plan_info(d.name, max(lay.fractions)).get("bt") or {}) if lay.fractions else {}
            out.append({"id": d.name, "label": lay.meta.get("patient_label", d.name),
                        "has_ebrt": lay.ebrt_dir is not None, "fractions": fxs,
                        "planned": lay.meta.get("bt_planned_fractions") or rp.get("fractions_planned") or None,
                        "fraction_dose_gy": rp.get("fraction_dose_gy")})
        return out

    # -- sessions ---------------------------------------------------------------
    def session(self, case: str, fx: int, logger=None):
        key = (case, fx)
        with self.lock:
            s = self.sessions.get(key)
            opening = self._opening.setdefault(key, threading.Lock())
        if s is None:
            with opening:                  # keep multiple requests from opening the same fraction at the same time
                with self.lock:
                    s = self.sessions.get(key)
                if s is None:
                    # Registration: rigid by default. If deformable registration is selected in the settings, structure- and intensity-based deformation is applied as well
                    mode = "auto" if self.settings.get("registration") == "deformable" else "rigid"
                    s = open_session(self.data / case, self.cfg(), fx, registration=mode,
                                     work_dir=self.work(case), log=logger or (lambda *a, **k: None))
                    with self.lock:
                        self.sessions[key] = s
        return s

    def _require_settled(self, case: str, fx: int) -> None:
        """Do not validate or confirm a fraction that is computing or scheduled for recomputation (it would be judged on a stale session)."""
        if (case, fx) in self.busy or self.state(case, fx).get("stage") in ("queued", "preparing", "planning"):
            raise RuntimeError("이 fraction은 지금 계산 중이거나 계산이 예약돼 있습니다. 끝난 뒤 다시 시도하십시오.")

    def view(self, case: str, fx: int, which: str):
        key = (case, fx, which)
        with self.lock:
            v = self.views.get(key)
        if v is None:
            v = viewer.load_view(self.work(case) / "web", f"fx{fx}_{which}")
            if v is not None:
                with self.lock:
                    self.views[key] = v
        return v

    def bt_grid(self, case: str, fx: int):
        # Must use the same grid as the saved view (views built earlier had a 12 mm margin)
        v = self.view(case, fx, "bt")
        margin = float(v[0].get("margin_mm", 12.0)) if v else viewer.DISPLAY_MARGIN_MM
        return viewer.bt_display_grid(self.session(case, fx), margin_mm=margin)

    def _rebuild_view(self, case: str, fx: int):
        """Rebuild only the image and dose arrays for display. Registration, initial-plan validation and the adjusted plan are left as is."""
        before = self.state(case, fx)
        logger = lambda *a, **k: self.log(case, fx, " ".join(str(x) for x in a))  # noqa: E731
        self.set_state(case, fx, stage="preparing", message="화면용 영상 다시 만드는 중")
        try:
            s = self.session(case, fx, logger)
            web = self.work(case) / "web"
            with self.lock:
                for w in ("bt", "ebrt"):
                    self.views.pop((case, fx, w), None)
            for p in list(web.glob(f"fx{fx}_bt.*")) + list(web.glob(f"fx{fx}_ebrt.*")) + \
                    list(web.glob(f"fx{fx}_dose_*.npy")):
                p.unlink()
            viewer.save_view(web, f"fx{fx}_bt", *viewer.build_bt_view(s))
            ev = viewer.build_ebrt_view(s)
            if ev is not None:
                viewer.save_view(web, f"fx{fx}_ebrt", *ev)
            self.dose_volume(case, fx, "initial")
            if self.proposed_t(case, fx) is not None:
                self.dose_volume(case, fx, "proposed")
            ov = read_json(self.f(case, fx, "overview.json"), None)
            if ov is not None:                             # make the UI fetch the new arrays again
                ov["prepared_at"] = now()
                write_json(self.f(case, fx, "overview.json"), ov)
            logger("화면용 영상 다시 만들기 완료")
        finally:
            # Roll back to the stage before the rebuild (queued/computing marks are judged from the remaining result files)
            stage, msg = before.get("stage", "ready"), before.get("message", "")
            if stage in ("queued", "preparing", "planning", "new"):
                stage, msg = self._settled_stage(case, fx)
            self.set_state(case, fx, stage=stage, message=msg)

    def dose_volume(self, case: str, fx: int, name: str, t=None) -> np.ndarray:
        """Physical dose of this fraction (uint16). initial/proposed are kept on disk."""
        path = self.work(case) / "web" / f"fx{fx}_dose_{name}.npy"
        if t is None and path.is_file():
            return np.load(path)
        s = self.session(case, fx)
        if t is None:
            t = s.fraction.initial_t if name == "initial" else self.proposed_t(case, fx)
            if t is None:
                raise FileNotFoundError("조정안이 없습니다")
        q, _ = viewer.quantize_bt_dose(viewer.plan_dose(s, self.bt_grid(case, fx), t))
        if name in ("initial", "proposed"):
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, q)
        return q

    def dvh_image(self, case: str, fx: int, name: str) -> bytes:
        """DVH figure (PNG). If none is saved, it is created on the spot and stored."""
        path = self.work(case) / "web" / f"fx{fx}_dvh_{name}.png"
        if path.is_file():
            return path.read_bytes()
        s = self.session(case, fx)
        t = s.fraction.initial_t if name == "initial" else self.proposed_t(case, fx)
        if t is None:
            raise FileNotFoundError("조정안이 없어 DVH를 그릴 수 없습니다")
        goals, _ = fraction_goals(s.cfg, s.course, s.basis, set(s.fraction.ctx.masks))
        from ebrtbt.render import dvh_png
        png = dvh_png(s.fraction, t, goals, "Initial plan." if name == "initial" else "Adjusted plan.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(png)
        return png

    def protocol(self) -> dict:
        """Protocol values used by the UI (the protocol section of config)."""
        if self._protocol is None:
            p = self.cfg().raw.get("protocol") or {}
            v = p.get("vaginal_dose_control") or {}
            self._protocol = {"ott_max_days": p.get("overall_treatment_time_max_days"),
                              "vaginal_trak_ratio_max": v.get("vaginal_trak_ratio_max"),
                              "vaginal_trak_ratio_aim": v.get("vaginal_trak_ratio_aim")}
        return self._protocol

    def plan_info(self, case: str, fx: int) -> dict:
        """RTPLAN header info for the case information on the left (BT plan and EBRT plan). Patient name and ID are not read."""
        key = (case, fx)
        if key in self._plan_info:
            return self._plan_info[key]
        import pydicom

        def head(path) -> dict:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True)
            g = lambda k: str(getattr(ds, k, "") or "").strip()  # noqa: E731
            sw = getattr(ds, "SoftwareVersions", "") or ""
            sw = sw if isinstance(sw, str) else " ".join(str(v) for v in sw)
            d = g("RTPlanDate")
            out = {"label": g("RTPlanLabel") or g("RTPlanName"),
                   "date": f"{d[:4]}-{d[4:6]}-{d[6:8]}" if len(d) == 8 else "",
                   "tps": " ".join(v for v in (g("Manufacturer"), g("ManufacturerModelName"), sw) if v),
                   "approval": g("ApprovalStatus")}
            if "SourceSequence" in ds:                       # brachy
                src = ds.SourceSequence[0]
                rd = str(getattr(src, "SourceStrengthReferenceDate", "") or "")
                fg = (ds.get("FractionGroupSequence") or [None])[0]
                rbs = fg.get("ReferencedBrachyApplicationSetupSequence", []) if fg is not None else []
                dose = float(getattr(rbs[0], "BrachyApplicationSetupDose", 0) or 0) if len(rbs) else 0.0
                out.update(fractions_planned=int(getattr(fg, "NumberOfFractionsPlanned", 0) or 0) if fg is not None else 0,
                           fraction_dose_gy=dose or None)
                out["channels"] = [
                    {"number": int(ch.ChannelNumber),
                     "name": str(getattr(ch, "SourceApplicatorName", "") or getattr(ch, "SourceApplicatorID", "") or "").strip(),
                     "type": str(getattr(ch, "SourceApplicatorType", "") or "").strip(),
                     "length_mm": round(float(getattr(ch, "ChannelLength", 0) or 0), 1)}
                    for setup in ds.get("ApplicationSetupSequence", []) for ch in setup.get("ChannelSequence", [])]
                out.update(treatment_type=g("BrachyTreatmentType"), technique=g("BrachyTreatmentTechnique"),
                           source_ref_date=f"{rd[:4]}-{rd[4:6]}-{rd[6:8]}" if len(rd) == 8 else "",
                           source_ref_sk_u=round(float(getattr(src, "ReferenceAirKermaRate", 0) or 0), 1))
            else:
                beams = [b for b in ds.get("BeamSequence", [])
                         if str(getattr(b, "TreatmentDeliveryType", "TREATMENT")).upper() == "TREATMENT"]
                en = sorted({float(cp.NominalBeamEnergy) for b in beams for cp in b.get("ControlPointSequence", [])[:1]
                             if getattr(cp, "NominalBeamEnergy", None) is not None})
                out.update(machine="/".join(sorted({str(getattr(b, "TreatmentMachineName", "") or "") for b in beams} - {""})),
                           energy="/".join(f"{e:g} MV" for e in en))
            return out
        info: dict = {"bt": None, "ebrt": []}
        try:
            lay = find_case(self.data / case)
            bt = scan_dicom(lay.fractions[fx], recursive=False)["RTPLAN"]
            if bt:
                info["bt"] = head(bt[0])
            if lay.ebrt_dir is not None:
                info["ebrt"] = [h for h in (head(p) for p in scan_dicom(lay.ebrt_dir)["RTPLAN"]) if "machine" in h]
        except Exception as e:                               # display-only information, so the screen still loads on failure
            info["error"] = f"{type(e).__name__}: {e}"
        self._plan_info[key] = info
        return info

    def tps_check(self, case: str, fx: int, fraction=None) -> dict:
        """Comparison of the TPS dose against a TG-43 recalculation. If a fraction is given, it is recomputed and saved."""
        path = self.f(case, fx, "tps_check.json")
        if fraction is None:
            saved = read_json(path, None)
            if saved is not None:
                return saved
            from ebrtbt.case import load_fraction
            fraction = load_fraction(find_case(self.data / case).fractions[fx], self.cfg(), fx)
        from ebrtbt.tps_check import tps_check
        try:
            r = tps_check(fraction, self.cfg())
        except Exception as e:
            r = {"status": "error", "points": [], "structures": [], "distribution": None,
                 "notes": [f"TPS 선량 검증을 하지 못했습니다: {type(e).__name__}: {e}"]}
        r["created"] = now()
        write_json(path, r)
        return r

    # -- LLM model comparison --------------------------------------------------------
    def compare_report(self) -> dict:
        h = self.health()
        return {"available": h["llm"].get("models", []), "llm_ok": h["llm"].get("ok", False),
                "running": self.compare_state, "latest": read_json(self.out / "model_compare" / "latest.json", None),
                "cases": [{"id": c["id"], "fraction": max(f["fx"] for f in c["fractions"])}
                          for c in self.cases() if c["fractions"]]}

    def start_compare(self, body: dict) -> dict:
        models = [str(m) for m in (body.get("models") or [])]
        if len(models) < 2:
            raise ValueError("모델을 2개 이상 고르십시오")
        if self.compare_state and self.compare_state.get("active"):
            raise ValueError("이미 비교가 진행 중입니다")
        arm = body.get("arm") if body.get("arm") in ("vlm", "text") else "vlm"
        cases = [str(c) for c in (body.get("cases") or [])]
        repeat = max(1, min(5, int(body.get("repeat") or 1)))
        self.compare_state = {"active": True, "done": 0, "total": 0, "text": "준비", "started": now(), "error": None}
        threading.Thread(target=self._compare, args=(models, arm, cases, repeat), daemon=True).start()
        return self.compare_state

    def _compare(self, models, arm, cases, repeat) -> None:              # pragma: no cover
        from ebrtbt import model_compare as mc
        st = self.compare_state
        try:
            sessions = []
            for c in self.cases():
                if c["fractions"] and (not cases or c["id"] in cases):
                    st["text"] = f"케이스 준비 {len(sessions) + 1}"
                    mode = "auto" if self.settings.get("registration") == "deformable" else "rigid"
                    # Open it separately from the session used by the UI: the settings (model) are changed during the comparison
                    sessions.append(open_session(self.data / c["id"], self.cfg(), max(f["fx"] for f in c["fractions"]),
                                                 registration=mode, work_dir=self.work(c["id"]),
                                                 log=lambda *a, **k: None))
            if not sessions:
                raise ValueError("비교할 케이스가 없습니다")
            base = self.settings["llm_base_url"]
            make = lambda m: load_config(self.config_path, {"llm": {"base_url": base, "model": m}})  # noqa: E731

            def progress(done, total, text):
                st.update(done=done, total=total, text=text)
            mc.save(mc.compare(sessions, models, make, arm=arm, repeat=repeat, log=lambda *a: None,
                               progress=progress), self.out / "model_compare")
        except Exception as e:
            traceback.print_exc()
            st["error"] = f"{type(e).__name__}: {e}"
        finally:
            st["active"] = False

    # -- registration review · manual registration -------------------------------------------------
    def reg_workspace(self, case: str, fx: int) -> "manual_reg.Workspace":
        with self._regws_lock:
            if self._regws and self._regws[0] == (case, fx):
                return self._regws[1]
            ws = manual_reg.Workspace.open(self.session(case, fx))
            self._regws = ((case, fx), ws)
            return ws

    def reg_info(self, case: str, fx: int) -> dict:
        """First query of the registration review screen: grid, automatic registration quality, saved review and manual registration."""
        ov = read_json(self.f(case, fx, "overview.json"), None)
        out = {"case": case, "fraction": fx, "ready": ov is not None, "meta": None, "error": None,
               "label": (ov or {}).get("label", case), "registration": (ov or {}).get("registration") or {},
               "review": manual_reg.load_review(self.work(case), fx),
               "busy": (case, fx) in self.busy or self.state(case, fx).get("stage") in ("queued", "preparing", "planning")}
        if ov is None or out["busy"]:
            return out
        if (out["registration"].get("qa") or {}).get("structures") is not None:
            out["flagged"] = registration_warnings(out["registration"]["qa"], self.cfg())[1]
        try:
            out["meta"] = self.reg_workspace(case, fx).meta()
        except FileNotFoundError as e:
            out["error"] = str(e)
        return out

    def reg_metrics(self, case: str, fx: int) -> dict:
        """Evaluation metrics of the registration currently used for calculation (per-structure DSC, mean surface distance, HD95, centroid distance, bone overlap).

        Takes several seconds, so it is saved and recomputed when the registration changes (manual save, re-registration).
        """
        import hashlib
        self._require_settled(case, fx)
        s = self.session(case, fx)
        if s.mapping is None or s.layout.ebrt_dir is None:
            raise FileNotFoundError("정합 결과가 없습니다.")
        reg = s.registration or {}
        rv = manual_reg.load_review(self.work(case), fx) or {}
        key = hashlib.sha1(json.dumps([reg.get("mode"), reg.get("fingerprint"), (reg.get("manual") or {}).get("time"),
                                       (rv.get("matrix") if reg.get("mode") == "manual" else None)],
                                      sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
        path = self.work(case) / "registration" / f"fx{fx}_metrics.json"
        saved = read_json(path, None)
        if saved and saved.get("key") == key:
            return saved
        from ebrtbt import registration as rg
        bf = scan_dicom(s.fraction.folder, recursive=False)
        ef = scan_dicom(s.layout.ebrt_dir)
        ctx = s.fraction.ctx
        roi = np.vstack([ctx.grid.points_at(idx) for idx in ctx.voxel_index.values()])
        out = rg.mapping_qa(bf["CT"], ef["CT"], dict(self.cfg().section("registration")), s.mapping,
                            (bf["RTSTRUCT"] or [None])[0], (ef["RTSTRUCT"] or [None])[0], roi)
        qa = reg.get("qa") or {}
        deformable = reg.get("mode") not in ("rigid", "manual", "identity")       # rigid has no folding
        out.update(key=key, mode=reg.get("mode"), jacobian=qa.get("jacobian") if deformable else None, created=now(),
                   holdout=qa.get("holdout") or [], guide=qa.get("guide") or [],
                   mobile=list((self.cfg().raw.get("registration_qa") or {}).get("mobile_structures") or []))
        write_json(path, out)
        return out

    def reg_slices(self, case: str, fx: int, body: dict) -> bytes:
        ws = self.reg_workspace(case, fx)
        return ws.slices(manual_reg.clean_params(body.get("params")),
                         int(body.get("k", 0)), int(body.get("j", 0)), int(body.get("i", 0)))

    def reg_save(self, case: str, fx: int, body: dict) -> dict:
        """Save the registration review result. approve = approve the automatic result, manual = save a manual registration, reset = delete the review record.

        If the registration used for calculation changes (manual save, manual -> automatic), everything from EQD2 accumulation onward is recomputed.
        """
        self._require_settled(case, fx)
        action = body.get("action")
        work, path = self.work(case), manual_reg.manual_path(self.work(case), fx)
        before = manual_reg.load_review(work, fx) or {}
        then_plan = bool(body.get("then_plan", self.settings.get("auto_plan", True)))
        recompute = False
        if action == "reset":
            path.unlink(missing_ok=True)
            recompute = before.get("status") == "manual"
            self.log(case, fx, "정합 평가 기록을 지웠습니다" + (" (자동 정합으로 되돌림)" if recompute else ""))
        else:
            reviewer = str(body.get("reviewer", "")).strip()[:60]
            if not reviewer:
                raise ValueError("확인자 이름을 입력하십시오.")
            comment = str(body.get("comment", "")).strip()[:500]
            ws = self.reg_workspace(case, fx)
            if action == "approve":
                write_json(path, {"status": "approved", "reviewer": reviewer, "comment": comment, "time": now(),
                                  "inputs": ws.inputs})
                recompute = before.get("status") == "manual"
                self.log(case, fx, f"정합 평가: 자동 정합 승인 ({reviewer})")
            elif action == "manual":
                params = manual_reg.clean_params(body.get("params"))
                if manual_reg.is_zero(params):
                    raise ValueError("이동·회전이 모두 0입니다. 자동 결과를 그대로 쓰려면 '자동 정합 승인'을 누르십시오.")
                from ebrtbt import registration as reg
                s = self.session(case, fx)
                bf = scan_dicom(s.fraction.folder, recursive=False)
                ef = scan_dicom(s.layout.ebrt_dir)
                ctx = s.fraction.ctx
                roi = np.vstack([ctx.grid.points_at(idx) for idx in ctx.voxel_index.values()])
                qa = reg.rigid_qa(bf["CT"], ef["CT"], dict(self.cfg().section("registration")), ws.matrix(params),
                                  (bf["RTSTRUCT"] or [None])[0], (ef["RTSTRUCT"] or [None])[0], roi)
                write_json(path, manual_reg.build_review(ws, params, reviewer, comment, now(), qa))
                recompute = True
                self.log(case, fx, "정합 평가: 수동 정합 저장 (%s) — 이동 (%.1f, %.1f, %.1f) mm, 회전 (%.1f, %.1f, %.1f) deg"
                         % (reviewer, *params["t"], *params["r"]))
            else:
                raise ValueError("action은 approve, manual, reset 중 하나")
        if recompute:
            self.submit("prepare", case, fx, force=False, then_plan=then_plan)
        return {"ok": True, "recompute": recompute, "review": manual_reg.load_review(work, fx)}

    def proposed_t(self, case: str, fx: int):
        plan = read_json(self.f(case, fx, "plan.json"), None)
        if plan and plan.get("proposed"):
            return np.asarray(plan["proposed"]["dwell_times_s"], dtype=float)
        return None

    # -- jobs ---------------------------------------------------------------
    def submit(self, kind: str, case: str, fx: int, **opts) -> None:
        self.set_state(case, fx, stage="queued", message=f"{kind} 대기", error=None)
        self.q.put((kind, case, fx, opts))

    def _worker(self) -> None:                                   # pragma: no cover
        while True:
            kind, case, fx, opts = self.q.get()
            self.current = {"kind": kind, "case": case, "fx": fx}
            self.busy.add((case, fx))
            try:
                if kind == "prepare":
                    self._prepare(case, fx, **opts)
                elif kind == "view":
                    self._rebuild_view(case, fx)
                else:
                    self._plan(case, fx, **opts)
            except Exception as e:
                self.log(case, fx, traceback.format_exc())
                self.set_state(case, fx, stage="error", error=f"{type(e).__name__}: {e}",
                               message="오류")
            finally:
                self.busy.discard((case, fx))
                self.current = None

    def _prepare(self, case: str, fx: int, force: bool = False, then_plan: bool | None = None):
        logger = lambda *a, **k: self.log(case, fx, " ".join(str(x) for x in a))  # noqa: E731
        self.set_state(case, fx, stage="preparing", message="DICOM 읽기 · 정합")
        with self._regws_lock:
            if self._regws and self._regws[0] == (case, fx):
                self._regws = None
        with self.lock:
            self.sessions.pop((case, fx), None)
            self._plan_info.pop((case, fx), None)
            self._positions.pop((case, fx), None)
            for w in ("bt", "ebrt"):
                self.views.pop((case, fx, w), None)
        web = self.work(case) / "web"
        if force:
            for p in (self.work(case) / "registration").glob(f"fx{fx}_to_*"):
                p.unlink()
        for p in list(web.glob(f"fx{fx}_*")) + [self.f(case, fx, n) for n in
                                                 ("plan.json", "initial.json", "overview.json")]:
            if p.is_file():
                p.unlink()
        t0 = time.time()
        s = self.session(case, fx, logger)
        fr = s.fraction
        t = fr.initial_t
        metrics, report = check(s, t)
        logger("[초기안 검증]\n" + report.table())
        write_json(self.f(case, fx, "initial.json"),
                   {"dwell_times_s": [round(float(v), 3) for v in t], "metrics": metrics,
                    "guard": report.to_json()})

        self.tps_check(case, fx, fr)
        self.set_state(case, fx, message="뷰어 데이터 생성")
        meta, arrays = viewer.build_bt_view(s)
        viewer.save_view(web, f"fx{fx}_bt", meta, arrays)
        ev = viewer.build_ebrt_view(s)
        if ev is not None:
            viewer.save_view(web, f"fx{fx}_ebrt", *ev)
        self.dose_volume(case, fx, "initial")

        goals, rows = fraction_goals(s.cfg, s.course, s.basis, set(fr.ctx.masks))
        from ebrtbt.render import dvh_png
        (web / f"fx{fx}_dvh_initial.png").write_bytes(dvh_png(fr, t, goals, "Initial plan."))
        plan = fr.ctx.plan
        write_json(self.f(case, fx, "overview.json"), {
            "case": case, "fraction": fx, "label": s.layout.meta.get("patient_label", case),
            "course": s.course.to_json(), "course_text": s.course.describe(),
            "basis": s.basis, "config_version": s.cfg.version, "config_hash": s.cfg.constraint_hash,
            "code": code_version(),
            "ebrt": {"present": s.ebrt_plan is not None,
                     "phases": s.ebrt_plan.summary() if s.ebrt_plan else [],
                     "prescription": s.course.ebrt.describe(),
                     "structure_metrics_eqd2": s.course.ebrt.metrics_eqd2},
            "bt": {"n_dwells": len(plan.dwells),
                   "channels": sorted({int(d.channel) for d in plan.dwells}),
                   "channel_of": [int(d.channel) for d in plan.dwells],
                   "isotope": plan.isotope, "air_kerma_strength_U": round(float(fr.ctx.sk), 1),
                   "total_time_s": round(float(np.sum(t)), 1),
                   # TRAK [cGy·m²] = Sk[U] x time[h] x 1e-4  (1 U = 1 µGy·m²/h). Reporting item in protocol Table 10.3
                   "trak_cgy_m2": round(float(fr.ctx.sk) * float(np.sum(t)) / 3600.0 * 1e-4, 4),
                   "prescription_gy": fr.ctx.prescription_gy,
                   "structures": {n: round(float(m.get("volume_cm3", 0)), 1)
                                  for n, m in metrics.items() if "volume_cm3" in m}},
            "delivered": [{"index": r.index, "label": r.label,
                           "metrics": {n: {k: round(float(v), 3) for k, v in m.items()}
                                       for n, m in r.metrics.items()}} for r in s.course.delivered],
            "registration": s.registration, "budget": rows, "notes": s.notes,
            "clinical_context": s.layout.meta.get("clinical_context", ""),
            "prepare_seconds": round(time.time() - t0, 1), "prepared_at": now()})
        self.set_state(case, fx, stage="ready", message="EQD2 준비됨", verdict=report.verdict,
                       proposed_verdict=None)
        logger(f"준비 완료 ({time.time() - t0:.0f}s)")
        if self.settings.get("auto_plan", True) if then_plan is None else then_plan:
            self.set_state(case, fx, stage="queued", message="LLM 조정 대기")
            self.q.put(("plan", case, fx, {}))

    def _plan(self, case: str, fx: int, arm: str | None = None):
        logger = lambda *a, **k: self.log(case, fx, " ".join(str(x) for x in a))  # noqa: E731
        arm = arm if arm in ARMS else self.settings.get("arm", "vlm")
        self.set_state(case, fx, stage="planning", message=f"dwell time 조정 ({arm})", arm=arm)
        s = self.session(case, fx, logger)
        s.cfg = self.cfg()                                 # pick up changes to the LLM address/model
        o = plan_fraction(s, arm=arm, log=logger, keep_sent_images=True,
                          clinical_context=str(s.layout.meta.get("clinical_context", "")))
        d = o.to_json()
        d["created"] = now()
        d["sent_images"] = self._save_sent_images(case, fx, o.sent_images)
        write_json(self.f(case, fx, "plan.json"), d)
        web = self.work(case) / "web"
        (web / f"fx{fx}_dose_proposed.npy").unlink(missing_ok=True)
        (web / f"fx{fx}_dvh_proposed.png").unlink(missing_ok=True)
        if o.proposed_t is not None:
            self.dose_volume(case, fx, "proposed")
            goals, _ = fraction_goals(s.cfg, s.course, s.basis, set(s.fraction.ctx.masks))
            from ebrtbt.render import dvh_png
            (web / f"fx{fx}_dvh_proposed.png").write_bytes(
                dvh_png(s.fraction, o.proposed_t, goals, "Adjusted plan."))
        msg = {"proposed": "조정안 검토 대기", "infeasible": "실현 불가 — 의사 판단 필요",
               "initial_only": "가드를 통과한 조정안 없음"}[o.status]
        self.set_state(case, fx, stage="review", message=msg, plan_status=o.status,
                       proposed_verdict=o.proposed_guard.verdict if o.proposed_guard else None)

    def sent_dir(self, case: str, fx: int) -> Path:
        return self.work(case) / "web" / f"fx{fx}_sent"

    def _save_sent_images(self, case: str, fx: int, sent: list) -> list[dict]:
        """Save the images sent to the model in call order and return the list to put in plan.json.

        A record for checking in the UI exactly what the model looked at when deciding in vlm mode.
        Images from the previous run are deleted (the number of calls changes when the plan is regenerated).
        """
        folder = self.sent_dir(case, fx)
        if folder.is_dir():
            for p in folder.glob("c*.png"):
                p.unlink(missing_ok=True)
        rows = []
        for x in sent:
            folder.mkdir(parents=True, exist_ok=True)
            row = {"call": int(x["call"]), "attempt": int(x["attempt"])}
            for kind in ("slices", "dvh"):
                name = f"c{row['call']:03d}_{kind}.png"
                (folder / name).write_bytes(x[kind])
                row[kind] = name
            rows.append(row)
        return rows

    def sent_image(self, case: str, fx: int, name: str) -> bytes:
        if not SENT_NAME.match(name):
            raise FileNotFoundError("없는 그림")
        p = self.sent_dir(case, fx) / name
        if not p.is_file():
            raise FileNotFoundError("없는 그림")
        return p.read_bytes()

    # -- incoming ---------------------------------------------------------------
    def ingest_folder(self, folder: Path, move: bool) -> list[dict]:
        reports = ingest(folder, self.data, move=move)
        for r in reports:
            try:
                lay = find_case(self.data / r.case_id)
            except FileNotFoundError:
                continue
            if r.added:
                self.submit("prepare", r.case_id, max(lay.fractions), force=True)
        return [r.to_json() for r in reports]

    def watch(self, interval: float = 5.0, settle: float = 8.0) -> None:   # pragma: no cover
        """Automatically import files and folders dropped into the incoming folder."""
        while True:
            time.sleep(interval)
            try:
                for p in sorted(self.incoming.iterdir()):
                    if p.name.startswith((".", "_")):
                        continue
                    newest = max((q.stat().st_mtime for q in ([p] if p.is_file() else p.rglob("*"))),
                                 default=p.stat().st_mtime)
                    if time.time() - newest < settle:
                        continue
                    self.ingest_folder(p, move=False) if p.is_dir() else self._ingest_file(p)
                    done = self.incoming / "_processed"
                    done.mkdir(exist_ok=True)
                    shutil.move(str(p), str(done / f"{datetime.now():%Y%m%d_%H%M%S}_{p.name}"))
            except Exception:
                traceback.print_exc()

    def _ingest_file(self, p: Path) -> None:
        tmp = self.incoming / f".single_{secrets.token_hex(4)}"
        tmp.mkdir()
        shutil.copy2(p, tmp / p.name)
        try:
            self.ingest_folder(tmp, move=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # -- query, validation, confirmation -------------------------------------------------------
    def detail(self, case: str, fx: int) -> dict:
        st = self.state(case, fx)
        d = {"case": case, "fraction": fx, "state": st,
             "overview": read_json(self.f(case, fx, "overview.json"), None),
             "initial": read_json(self.f(case, fx, "initial.json"), None),
             "plan": read_json(self.f(case, fx, "plan.json"), None),
             "confirmation": read_json(self.f(case, fx, "confirmation.json"), None),
             "tps_check": read_json(self.f(case, fx, "tps_check.json"), None),
             "plan_info": self.plan_info(case, fx), "protocol": self.protocol(),
             "registration_review": manual_reg.load_review(self.work(case), fx),
             "views": {w: (self.work(case) / "web" / f"fx{fx}_{w}.json").is_file()
                       for w in ("bt", "ebrt")}}
        d["state"]["stage_text"] = STAGE_TEXT.get(st["stage"], "처리 전")
        ov = d["overview"]
        if ov and (ov.get("registration") or {}).get("qa"):
            # Registration misalignment warnings are built on the fly from the saved quality figures (so they apply even if the criteria change, and to cases prepared earlier)
            ws, flagged = registration_warnings(ov["registration"]["qa"], self.cfg())
            ov["registration"]["flagged"] = flagged
            have = set(ov.get("notes") or [])
            ov["notes"] = list(ov.get("notes") or []) + [f"정합: {w}" for w in ws if f"정합: {w}" not in have]
        d["safety"] = self._safety_of(d)
        return d

    def _safety_of(self, d: dict) -> dict:
        """Check of the dwell time changes in the adjusted plan, and the position information written in the RTPLAN."""
        from ebrtbt import safety
        out: dict = {}
        try:
            o, ini = d.get("overview"), d.get("initial")
            if o and ini:
                ch = o["bt"]["channel_of"]
                p = (d.get("plan") or {}).get("proposed")
                if p:
                    out["proposed"] = safety.change_checks(p["dwell_times_s"], ini["dwell_times_s"], ch, self.cfg())
                key = (d["case"], d["fraction"])
                if key not in self._positions:
                    # Locate only the RTPLAN without opening a session (opening a session takes tens of seconds and slows down case selection)
                    src = scan_dicom(find_case(self.data / key[0]).fractions[key[1]], recursive=False)["RTPLAN"][0]
                    self._positions[key] = safety.file_times(src)[1]
                out["positions"] = self._positions[key]
        except Exception as ex:                              # the screen must open even if the check fails
            out["error"] = f"{type(ex).__name__}: {ex}"
        return out

    def _channel_of(self, case: str, fx: int) -> list:
        return (read_json(self.f(case, fx, "overview.json"), {}) or {}).get("bt", {}).get("channel_of") or []

    def _dwell(self, case: str, fx: int, body: dict):
        s = self.session(case, fx)
        t0 = s.fraction.initial_t
        choice = body.get("choice", "edited")
        if choice == "initial":
            return s, t0, t0
        if choice == "proposed":
            t = self.proposed_t(case, fx)
            if t is None:
                raise ValueError("조정안이 없습니다")
            return s, t, t0
        t = np.asarray(body.get("dwell_times") or [], dtype=float)
        if t.shape != t0.shape:
            raise ValueError(f"dwell time 개수가 다릅니다: {t.size}개 (계획은 {t0.size}개)")
        if not np.all(np.isfinite(t)) or np.any(t < 0):
            raise ValueError("dwell time은 0 이상의 유한한 값이어야 합니다")
        return s, t, t0

    def validate(self, case: str, fx: int, body: dict) -> dict:
        self._require_settled(case, fx)
        s, t, t0 = self._dwell(case, fx, body)
        metrics, report = check(s, t, t0)
        from ebrtbt import safety
        return {"metrics": metrics, "guard": report.to_json(),
                "safety": safety.change_checks(t, t0, self._channel_of(case, fx), self.cfg()),
                "total_time_s": round(float(t.sum()), 1)}

    def worksheet(self, case: str, fx: int, body: dict) -> dict:
        """Plan worksheet: recompute the metrics and reference-point doses of the initial, adjusted and edited plans with the same calculation."""
        if (case, fx) in self.busy:
            raise RuntimeError("이 fraction은 지금 계산 중입니다. 끝난 뒤 다시 시도하십시오.")
        s = self.session(case, fx)
        f = s.fraction
        t0 = f.initial_t
        plans = {"initial": t0}
        p = self.proposed_t(case, fx)
        if p is not None:
            plans["proposed"] = np.asarray(p, dtype=float)
        if body.get("dwell_times"):
            _, te, _ = self._dwell(case, fx, {"choice": "edited", "dwell_times": body["dwell_times"]})
            if float(np.max(np.abs(te - plans.get("proposed", t0)))) > 0.05 and float(np.max(np.abs(te - t0))) > 0.05:
                plans["edited"] = te
        conf = (read_json(self.f(case, fx, "confirmation.json"), None) or {}).get("current")
        keep, out = f.last_t, {}
        try:
            for k, t in plans.items():
                out[k] = {"metrics": f.evaluate(t), "points": f.point_doses(t),
                          "total_time_s": round(float(np.sum(t)), 1),
                          "trak_cgy_m2": round(float(f.ctx.sk) * float(np.sum(t)) / 3600.0 * 1e-4, 4)}
        finally:
            f.last_t = keep
        return {"plans": out, "confirmed_choice": conf.get("choice") if conf else None}

    def confirm(self, case: str, fx: int, body: dict) -> dict:
        self._require_settled(case, fx)
        reviewer = str(body.get("reviewer", "")).strip()
        if not reviewer:
            raise ValueError("확인자 이름을 입력하십시오.")
        s, t, t0 = self._dwell(case, fx, body)
        choice = body.get("choice", "edited")
        metrics, report = check(s, t, t0)                    # re-check right before confirmation
        override = str(body.get("override_reason", "")).strip()
        from ebrtbt import safety
        saf = safety.change_checks(t, t0, self._channel_of(case, fx), self.cfg())
        if choice != "initial" and not body.get("changes_reviewed"):
            raise ValueError("dwell time 변경 내용을 확인했다는 표시를 먼저 하십시오.")
        blocked = choice != "initial" and saf["level"] == "block"
        if (not report.passed or blocked) and not override:
            why = [i["text"] for i in saf["items"] if i["level"] == "block"] if blocked else []
            return {"ok": False, "needs_override": True, "guard": report.to_json(), "safety": saf,
                    "error": ("dwell time 변경이 안전 기준을 넘었습니다: " + " ".join(why) if blocked
                              else "가드가 거절한 계획입니다.") + " 그래도 확정하려면 사유를 입력하십시오."}

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        export = None
        if choice != "initial":
            from brachyplan.io.rtplan_writer import write_rtplan
            src = scan_dicom(s.fraction.folder, recursive=False)["RTPLAN"][0]
            # Verify the original RTPLAN is the same one used for calculation (if the file was replaced after calculation, it is not the validated plan)
            on_disk = np.asarray(safety.file_times(src)[0], dtype=float)
            if on_disk.shape != np.shape(t0) or not np.allclose(on_disk, t0, atol=0.05):
                raise RuntimeError("원본 RTPLAN이 계산 이후 바뀌었습니다. '정합부터 다시 계산'을 한 뒤 확정하십시오.")
            dst = self.outgoing / f"{case}_fx{fx}_{stamp}_RTPLAN.dcm"
            rep = write_rtplan(src, str(dst), t, label_suffix="_ADJ",
                               description="ebrtbt adjusted dwell times (RESEARCH, UNAPPROVED)")
            # Re-read the saved file to verify it. If it differs, do not export.
            rb = safety.readback(src, str(dst), saf["summary"]["times_to_save_s"])
            if not rb["ok"]:
                bad = dst.with_name(dst.name + ".REJECTED")
                dst.replace(bad)
                self.log(case, fx, "내보내기 중단: 저장 파일 재확인 실패 — " + "; ".join(rb["messages"]))
                raise RuntimeError("저장한 RTPLAN을 다시 읽어 보니 확정한 값과 다릅니다. 파일을 내보내지 않았습니다: "
                                   + "; ".join(rb["messages"]))
            export = {"readback": rb, "file": dst.name, "sop_instance_uid": rep.sop_instance_uid,
                      "total_time_s": rep.total_time_s,
                      "total_time_original_s": rep.total_time_original_s,
                      "max_quantization_shift_s": rep.max_quantization_shift_s,
                      "warnings": rep.warnings}
        record = {"time": now(), "code": code_version(), "reviewer": reviewer, "choice": choice,
                  "comment": str(body.get("comment", "")).strip(),
                  "override_reason": override, "guard_verdict": report.verdict,
                  "guard": report.to_json(), "metrics": metrics,
                  "dwell_times_s": [round(float(v), 3) for v in t], "export": export,
                  "initial_dwell_times_s": [round(float(v), 3) for v in t0],
                  "safety": {k: saf[k] for k in ("level", "items")}, "changes_reviewed": bool(body.get("changes_reviewed"))}
        path = self.f(case, fx, "confirmation.json")
        hist = read_json(path, None) or {"history": []}
        hist["history"].append(record)
        hist["current"] = record
        write_json(path, hist)
        plan = read_json(self.f(case, fx, "plan.json"), None)
        if plan is not None:                                 # the set of initial plan, adjusted plan and physician's final plan
            plan["physician_final"] = {k: record[k] for k in
                                       ("time", "reviewer", "choice", "dwell_times_s", "guard_verdict")}
            write_json(self.f(case, fx, "plan.json"), plan)
        self.set_state(case, fx, stage="confirmed", message=f"{reviewer} 확정 ({choice})")
        self.log(case, fx, f"확정: {choice}, 가드 {report.verdict}"
                           + (f", 내보냄 {export['file']}" if export else ""))
        return {"ok": True, "record": record}


# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = "EbrtBtReview/1.0"
    engine: Engine
    token: str

    def log_message(self, fmt, *a):                          # do not keep request logs
        pass

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _err(self, code: int, msg: str) -> None:
        self._json({"error": msg}, code)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > 5_000_000:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except ValueError:
            return {}

    def _authed(self, params: dict) -> bool:
        given = self.headers.get("X-Auth-Token") or (params.get("token") or [""])[0] or ""
        return hmac.compare_digest(given.encode(), self.token.encode())

    def _static(self, rel: str) -> None:
        rel = unquote(rel).lstrip("/") or "index.html"
        path = (WEB_DIR / rel).resolve()
        if WEB_DIR.resolve() not in path.parents or not path.is_file():
            return self._err(404, "없는 파일")
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.suffix in (".html", ".js", ".css"):
            ctype += "; charset=utf-8"
        self._send(200, path.read_bytes(), ctype)

    def _case_fx(self, parts: list[str]) -> tuple[str, int] | None:
        """Extract and validate the case and fraction from /api/cases/<id>/fx/<k>/... ."""
        if len(parts) < 5 or parts[3] != "fx" or not SAFE_ID.match(parts[2]) or not parts[4].isdigit():
            return None
        case, fx = parts[2], int(parts[4])
        if not (self.engine.data / case / "bt" / f"fx{fx}").is_dir():
            return None
        return case, fx

    # -- GET ----------------------------------------------------------------
    def do_GET(self):
        u = urlparse(self.path)
        params = parse_qs(u.query)
        parts = [p for p in u.path.split("/") if p]
        if not parts or parts[0] != "api":
            return self._static(u.path)
        if not self._authed(params):
            return self._err(401, "토큰이 필요합니다")
        e = self.engine
        try:
            if parts[1:] == ["health"]:
                return self._json(e.health())
            if parts[1:] == ["cases"]:
                return self._json({"cases": e.cases()})
            if len(parts) == 3 and parts[1] == "system":
                from ebrtbt import sysview
                if parts[2] == "data":
                    return self._json(sysview.data_report(e))
                if parts[2] == "jobs":
                    return self._json(sysview.jobs_report(e, STAGE_TEXT))
                if parts[2] == "logs":
                    return self._json(sysview.logs_report(e))
                if parts[2] == "info":
                    return self._json(sysview.system_report(e, WEB_DIR))
                if parts[2] == "models":
                    return self._json(e.compare_report())
                return self._err(404, "없는 경로")
            cf = self._case_fx(parts)
            if cf is None:
                return self._err(404, "없는 경로")
            case, fx = cf
            rest = parts[5:]
            if not rest:
                return self._json(e.detail(case, fx))
            if rest[0] == "view" and len(rest) >= 3 and rest[1] in ("bt", "ebrt"):
                v = e.view(case, fx, rest[1])
                if v is None:
                    return self._err(404, "뷰어 데이터가 아직 없습니다")
                if rest[2] == "meta":
                    return self._json(v[0])
                if rest[2] == "array" and len(rest) == 4 and rest[3] in v[1]:
                    return self._send(200, np.ascontiguousarray(v[1][rest[3]]).tobytes(),
                                      "application/octet-stream")
                return self._err(404, "없는 배열")
            if rest == ["dose"]:
                name = (params.get("plan") or ["initial"])[0]
                if name not in ("initial", "proposed"):
                    return self._err(400, "plan은 initial 또는 proposed")
                return self._send(200, e.dose_volume(case, fx, name).tobytes(),
                                  "application/octet-stream")
            if rest == ["tps-check"]:
                return self._json(e.tps_check(case, fx))
            if rest == ["registration"]:
                return self._json(e.reg_info(case, fx))
            if rest == ["registration", "metrics"]:
                return self._json(e.reg_metrics(case, fx))
            if rest == ["dvh.png"]:
                name = (params.get("plan") or ["initial"])[0]
                return self._send(200, e.dvh_image(case, fx, name if name in ("initial", "proposed") else "initial"),
                                  "image/png")
            if rest[0] == "sent" and len(rest) == 2:
                return self._send(200, e.sent_image(case, fx, rest[1]), "image/png")
            if rest[0] == "file" and len(rest) == 2 and SAFE_ID.match(rest[1]):
                conf = read_json(e.f(case, fx, "confirmation.json"), {}) or {}
                allowed = {h["export"]["file"] for h in conf.get("history", []) if h.get("export")}
                p = e.outgoing / rest[1]
                if rest[1] not in allowed or not p.is_file():
                    return self._err(404, "없는 파일")
                return self._send(200, p.read_bytes(), "application/dicom",
                                  {"Content-Disposition": f'attachment; filename="{rest[1]}"'})
            return self._err(404, "없는 경로")
        except FileNotFoundError as ex:
            return self._err(404, str(ex))
        except RuntimeError as ex:
            return self._err(409, str(ex))
        except Exception as ex:
            traceback.print_exc()
            return self._err(500, f"{type(ex).__name__}: {ex}")

    # -- POST ---------------------------------------------------------------
    def do_POST(self):
        u = urlparse(self.path)
        params = parse_qs(u.query)
        parts = [p for p in u.path.split("/") if p]
        if not parts or parts[0] != "api":
            return self._err(404, "없는 경로")
        if not self._authed(params):
            return self._err(401, "토큰이 필요합니다")
        e = self.engine
        try:
            if parts[1:] == ["upload"]:
                return self._upload(params)
            body = self._body()
            if parts[1:] == ["ingest"]:
                sid = str(body.get("session", ""))
                folder = e.incoming / f".upload_{sid}"
                if not SAFE_ID.match(sid) or not folder.is_dir():
                    return self._err(400, "업로드 세션이 없습니다")
                try:
                    reports = e.ingest_folder(folder, move=True)
                finally:
                    shutil.rmtree(folder, ignore_errors=True)
                return self._json({"reports": reports})
            if parts[1:] == ["settings"]:
                return self._json(e.update_settings(body))
            if parts[1:] == ["system", "model-compare"]:
                try:
                    return self._json(e.start_compare(body))
                except ValueError as ex:
                    return self._err(400, str(ex))
            cf = self._case_fx(parts)
            if cf is None:
                return self._err(404, "없는 경로")
            case, fx = cf
            rest = parts[5:]
            if rest == ["prepare"]:
                e.submit("prepare", case, fx, force=bool(body.get("force", True)),
                         then_plan=bool(body.get("then_plan", e.settings.get("auto_plan", True))))
                return self._json({"ok": True})
            if rest == ["view"]:
                e.submit("view", case, fx)
                return self._json({"ok": True})
            if rest == ["run"]:
                if not e.f(case, fx, "overview.json").is_file():
                    e.submit("prepare", case, fx, force=False, then_plan=True)
                else:
                    e.submit("plan", case, fx, arm=body.get("arm"))
                return self._json({"ok": True})
            if rest == ["validate"]:
                return self._json(e.validate(case, fx, body))
            if rest == ["registration", "slices"]:
                return self._send(200, e.reg_slices(case, fx, body), "application/octet-stream")
            if rest == ["registration", "save"]:
                return self._json(e.reg_save(case, fx, body))
            if rest == ["worksheet"]:
                return self._json(e.worksheet(case, fx, body))
            if rest == ["dose"]:
                _, t, _ = e._dwell(case, fx, body)
                return self._send(200, e.dose_volume(case, fx, "edited", t).tobytes(),
                                  "application/octet-stream")
            if rest == ["confirm"]:
                res = e.confirm(case, fx, body)
                return self._json(res, 200 if res.get("ok") else 409)
            return self._err(404, "없는 경로")
        except (ValueError, FileNotFoundError) as ex:
            return self._err(400, str(ex))
        except RuntimeError as ex:
            return self._err(409, str(ex))
        except Exception as ex:
            traceback.print_exc()
            return self._err(500, f"{type(ex).__name__}: {ex}")

    def _upload(self, params: dict) -> None:
        sid = (params.get("session") or [""])[0]
        name = Path(unquote((params.get("name") or ["file"])[0])).name
        n = int(self.headers.get("Content-Length") or 0)
        if not SAFE_ID.match(sid) or n <= 0 or n > 4 * 1024 ** 3:
            return self._err(400, "잘못된 업로드")
        folder = self.engine.incoming / f".upload_{sid}"
        folder.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)[:80] or "file"
        dst = folder / f"{secrets.token_hex(6)}_{safe}"
        with open(dst, "wb") as fh:
            left = n
            while left > 0:
                chunk = self.rfile.read(min(left, 1 << 20))
                if not chunk:
                    break
                fh.write(chunk)
                left -= len(chunk)
        if left:
            dst.unlink(missing_ok=True)
            return self._err(400, "전송이 중간에 끊겼습니다")
        self._json({"ok": True, "bytes": n})


# ---------------------------------------------------------------------------
def make_server(host: str, port: int, token: str, data: Path, out: Path, incoming: Path,
                outgoing: Path, config_path: str | None = None, settings: dict | None = None,
                watch: bool = True) -> ThreadingHTTPServer:
    cfg = load_config(config_path)
    base = {"llm_base_url": cfg.get("llm", "base_url"), "llm_model": cfg.get("llm", "model"),
            "arm": "vlm", "auto_plan": True, "registration": "rigid", "plan_tools": False}
    base.update(settings or {})
    engine = Engine(data, out, incoming, outgoing, config_path, base)
    handler = type("BoundHandler", (Handler,), {"engine": engine, "token": token})
    srv = ThreadingHTTPServer((host, port), handler)
    srv.engine = engine
    if watch:
        threading.Thread(target=engine.watch, daemon=True, name="watcher").start()
    return srv


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1", help="다른 PC에서 접속하려면 0.0.0.0")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--token", default=None, help="미지정 시 임의 발급 (환경변수 EBRTBT_WEB_TOKEN)")
    ap.add_argument("--data", default="data", help="케이스 폴더")
    ap.add_argument("--out", default="output", help="결과·캐시 폴더")
    ap.add_argument("--incoming", default="incoming", help="DICOM 수신 폴더 (여기에 넣으면 자동 처리)")
    ap.add_argument("--outgoing", default="outgoing", help="확정한 RTPLAN 출력 폴더")
    ap.add_argument("--config", default=None)
    ap.add_argument("--arm", default=None, choices=ARMS, help="dwell time 조정 방식 (기본 vlm)")
    ap.add_argument("--no-auto-plan", action="store_true", help="LLM 조정을 자동으로 시작하지 않음")
    ap.add_argument("--no-watch", action="store_true", help="수신 폴더 감시 끄기")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()

    import os
    token = a.token or os.environ.get("EBRTBT_WEB_TOKEN") or secrets.token_urlsafe(12)
    settings = {}
    if a.arm:
        settings["arm"] = a.arm
    if a.no_auto_plan:
        settings["auto_plan"] = False
    resolve = lambda p: (Path(p) if Path(p).is_absolute() else ROOT / p)  # noqa: E731
    srv = make_server(a.host, a.port, token, resolve(a.data), resolve(a.out),
                      resolve(a.incoming), resolve(a.outgoing), a.config, settings,
                      watch=not a.no_watch)
    shown = "127.0.0.1" if a.host in ("0.0.0.0", "") else a.host
    url = f"http://{shown}:{a.port}/?token={token}"
    print("=" * 74)
    print(f" {APP_NAME}")
    print("=" * 74)
    print(f" 접속 주소 : {url}")
    print(f" 수신 폴더 : {resolve(a.incoming)}   (DICOM을 넣으면 자동 처리)")
    print(f" 출력 폴더 : {resolve(a.outgoing)}   (확정한 RTPLAN)")
    if a.host in ("0.0.0.0", ""):
        print(" [주의] 다른 PC에서 접속할 수 있습니다. TLS가 없으므로 신뢰된 내부망에서만 쓰십시오.")
    print(" 연구용 — 내보낸 RTPLAN은 UNAPPROVED이며 TPS 재계산·독립 검증이 필요합니다.")
    print(" 종료: Ctrl+C")
    if not a.no_browser:
        try:
            import webbrowser
            webbrowser.open(url)
        except Exception:
            pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n종료합니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
