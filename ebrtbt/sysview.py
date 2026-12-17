"""Queries for the system screen: data check, job status, log analysis, system information.

Read-only. Patient name / ID tags are not read (only modality, UID, position, ROI names).
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pydicom

from brachyplan.io.struct_to_mask import canonical_roi_name
from ebrtbt.case import find_case

_TAGS = ["Modality", "SeriesInstanceUID", "SOPInstanceUID", "ImagePositionPatient",
         "ImageOrientationPatient", "StructureSetROISequence", "ReferencedStructureSetSequence",
         "ReferencedRTPlanSequence", "BrachyTreatmentType"]
_ERR = re.compile(r"Traceback|Error\b|Exception|오류|실패", re.I)
_WARN = re.compile(r"경고|warn|초과|넘겨|다릅니다|미달", re.I)
_cache: dict[str, tuple[tuple, dict]] = {}
_sizes: dict[str, tuple[float, dict]] = {}
STARTED = time.time()


def _files(folder: Path) -> list[Path]:
    return [p for p in sorted(folder.rglob("*")) if p.is_file()] if folder.is_dir() else []


def _signature(files: list[Path]) -> tuple:
    return (len(files), max((p.stat().st_mtime_ns for p in files), default=0),
            sum(p.stat().st_size for p in files))


def scan_folder(folder: Path) -> dict:
    """DICOM composition of one folder. Returns the cache if the files have not changed."""
    files = _files(folder)
    sig = _signature(files)
    hit = _cache.get(str(folder))
    if hit and hit[0] == sig:
        return hit[1]
    counts = {"CT": 0, "MR": 0, "RTSTRUCT": 0, "RTPLAN": 0, "RTDOSE": 0}
    series: dict[str, list[float]] = {}
    rois: list[str] = []
    struct_uids, plan_uids, plan_refs, dose_refs = set(), set(), set(), set()
    other = unreadable = 0
    for p in files:
        if p.suffix.lower() in (".json", ".txt", ".md"):
            continue
        try:
            ds = pydicom.dcmread(str(p), stop_before_pixels=True, specific_tags=_TAGS)
        except Exception:
            unreadable += 1
            continue
        mod = str(getattr(ds, "Modality", ""))
        if mod not in counts:
            other += 1
            continue
        counts[mod] += 1
        uid = str(getattr(ds, "SOPInstanceUID", "") or "")
        if mod in ("CT", "MR"):
            pos = getattr(ds, "ImagePositionPatient", None)
            ori = getattr(ds, "ImageOrientationPatient", None)
            z = 0.0
            if pos is not None and ori is not None and len(ori) == 6:
                n = np.cross(np.asarray(ori[:3], float), np.asarray(ori[3:], float))
                z = float(np.dot(n, np.asarray(pos, float)))
            series.setdefault(str(getattr(ds, "SeriesInstanceUID", "")), []).append(z)
        elif mod == "RTSTRUCT":
            struct_uids.add(uid)
            rois += [str(getattr(r, "ROIName", "")) for r in ds.get("StructureSetROISequence", [])]
        elif mod == "RTPLAN":
            plan_uids.add(uid)
            plan_refs |= {str(getattr(r, "ReferencedSOPInstanceUID", ""))
                          for r in ds.get("ReferencedStructureSetSequence", [])}
        elif mod == "RTDOSE":
            dose_refs |= {str(getattr(r, "ReferencedSOPInstanceUID", ""))
                          for r in ds.get("ReferencedRTPlanSequence", [])}
    gaps, spacing, n_main = 0, None, 0
    if series:
        zs = np.sort(np.asarray(max(series.values(), key=len)))
        n_main = int(zs.size)
        if zs.size > 2:
            d = np.diff(zs)
            spacing = float(np.median(d))
            if spacing > 1e-3:
                gaps = int(np.sum(np.round(d[d > 1.5 * spacing] / spacing) - 1))
    out = {"counts": counts, "n_files": len(files), "size_mb": round(sig[2] / 1e6, 1),
           "n_series": len(series), "main_series_slices": n_main,
           "slice_spacing_mm": None if spacing is None else round(spacing, 2), "missing_slices": gaps,
           "rois": sorted({canonical_roi_name(r) for r in rois if r}), "n_rois": len(set(rois)),
           "plan_refs_struct": bool(plan_refs & struct_uids) if plan_refs and struct_uids else None,
           "dose_refs_plan": bool(dose_refs & plan_uids) if dose_refs and plan_uids else None,
           "other_files": other, "unreadable": unreadable}
    _cache[str(folder)] = (sig, out)
    return out


def _issue(level: str, text: str) -> dict:
    return {"level": level, "text": text}


def _check(s: dict, kind: str, required: tuple[str, ...]) -> list[dict]:
    c, out = s["counts"], []
    if not c["CT"] and not c["MR"]:
        out.append(_issue("bad", "영상(CT/MR)이 없습니다"))
    for mod in ("RTSTRUCT", "RTPLAN"):
        if not c[mod]:
            out.append(_issue("bad", f"{mod}가 없습니다"))
        elif c[mod] > 1:
            out.append(_issue("info", f"{mod}가 {c[mod]}개입니다 (계획이 참조하는 것을 씁니다)"))
    if not c["RTDOSE"]:
        out.append(_issue("bad" if kind == "ebrt" else "info",
                          "RTDOSE가 없습니다" + (" — voxel 누적을 할 수 없습니다" if kind == "ebrt"
                                              else " (TG-43으로 다시 계산하므로 없어도 됩니다)")))
    if s["missing_slices"]:
        out.append(_issue("bad", f"영상 슬라이스 {s['missing_slices']}장이 빠진 것으로 보입니다 "
                                 f"(간격 {s['slice_spacing_mm']} mm)"))
    if s["n_series"] > 1:
        out.append(_issue("info", f"영상 시리즈가 {s['n_series']}개입니다 (구조물과 좌표계가 같은 것을 씁니다)"))
    if s["plan_refs_struct"] is False:
        out.append(_issue("warn", "RTPLAN이 참조하는 RTSTRUCT가 이 폴더에 없습니다"))
    if s["dose_refs_plan"] is False:
        out.append(_issue("warn", "RTDOSE가 참조하는 RTPLAN이 이 폴더에 없습니다"))
    if c["RTSTRUCT"] and kind == "bt":
        miss = [r for r in required if r not in s["rois"]]
        if miss:
            out.append(_issue("bad", "필수 구조물 없음: " + ", ".join(miss)))
    if s["unreadable"]:
        out.append(_issue("info", f"DICOM이 아닌 파일 {s['unreadable']}개"))
    return out


def data_report(engine) -> dict:
    """Check the DICOM composition and processing outputs of each case."""
    required = engine.cfg().required_structures
    cases = []
    for d in sorted(p for p in engine.data.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
        try:
            lay = find_case(d)
        except FileNotFoundError:
            # Folders not in the ebrt/, bt/fxN layout: treated as raw exports before import
            fl = _files(d)
            cases.append({"id": d.name, "label": d.name, "raw": True, "ebrt": None, "fractions": [],
                          "n_files": len(fl), "size_mb": round(sum(p.stat().st_size for p in fl) / 1e6, 1),
                          "issues": [_issue("info", "케이스 형식(ebrt/, bt/fxN)이 아닌 폴더입니다. 원본 export로 "
                                                    "보고 점검하지 않습니다.")], "n_bad": 0, "n_warn": 0})
            continue
        ebrt = None
        if lay.ebrt_dir is not None:
            s = scan_folder(lay.ebrt_dir)
            ebrt = {**s, "issues": _check(s, "ebrt", required)}
        fxs = []
        for k in sorted(lay.fractions):
            s = scan_folder(lay.fractions[k])
            st = engine.state(d.name, k)
            w = engine.work(d.name)
            conf = _read(engine.f(d.name, k, "confirmation.json"))
            export = ((conf or {}).get("current") or {}).get("export")
            outputs = {"prepared": engine.f(d.name, k, "overview.json").is_file(),
                       "registration": any((w / "registration").glob(f"fx{k}_to_*")),
                       "viewer": (w / "web" / f"fx{k}_bt.npz").is_file(),
                       "plan": engine.f(d.name, k, "plan.json").is_file(),
                       "confirmed": conf is not None,
                       "export": None if not export else
                       {"file": export["file"], "exists": (engine.outgoing / export["file"]).is_file()}}
            issues = _check(s, "bt", required)
            if export and not outputs["export"]["exists"]:
                issues.append(_issue("bad", f"확정한 RTPLAN 파일이 내보내기 폴더에 없습니다: {export['file']}"))
            if st.get("stage") == "error":
                issues.append(_issue("bad", "처리 오류: " + str(st.get("error", ""))[:160]))
            fxs.append({**s, "fx": k, "stage": st.get("stage", "new"), "updated": st.get("updated", ""),
                        "outputs": outputs, "issues": issues})
        top = [] if ebrt else [_issue("warn", "EBRT 폴더가 없습니다 — 처방 균일 가정으로만 계산합니다")]
        planned = lay.meta.get("bt_planned_fractions")
        every = top + (ebrt["issues"] if ebrt else []) + [i for f in fxs for i in f["issues"]]
        cases.append({"id": d.name, "label": lay.meta.get("patient_label", d.name), "planned": planned,
                      "ebrt": ebrt, "fractions": fxs, "issues": top,
                      "n_bad": sum(i["level"] == "bad" for i in every),
                      "n_warn": sum(i["level"] == "warn" for i in every)})
    inc = [p for p in engine.incoming.iterdir() if not p.name.startswith((".", "_"))]
    outg = sorted((p for p in engine.outgoing.iterdir() if p.is_file()),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    return {"cases": cases, "required_structures": list(required),
            "incoming": {"path": str(engine.incoming), "waiting": len(inc)},
            "outgoing": {"path": str(engine.outgoing),
                         "files": [{"name": p.name, "size_kb": round(p.stat().st_size / 1e3, 1),
                                    "time": time.strftime("%Y-%m-%d %H:%M:%S",
                                                          time.localtime(p.stat().st_mtime))}
                                   for p in outg[:200]]}}


def _read(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _fractions(engine):
    for d in sorted(p for p in engine.out.iterdir() if p.is_dir()):
        for p in sorted(d.glob("fx*_state.json")):
            m = re.fullmatch(r"fx(\d+)_state\.json", p.name)
            if m:
                yield d.name, int(m.group(1))


def jobs_report(engine, stage_text: dict) -> dict:
    """Jobs being computed now, the queue, and the latest state and elapsed time per fraction."""
    with engine.q.mutex:
        waiting = [{"kind": k, "case": c, "fx": f} for k, c, f, _ in list(engine.q.queue)]
    rows = []
    for case, fx in _fractions(engine):
        st = engine.state(case, fx)
        ov = _read(engine.f(case, fx, "overview.json")) or {}
        pl = _read(engine.f(case, fx, "plan.json")) or {}
        att = pl.get("attempts") or []
        rows.append({"case": case, "fx": fx, "stage": st.get("stage", "new"),
                     "stage_text": stage_text.get(st.get("stage"), "처리 전"),
                     "message": st.get("message", ""), "error": st.get("error"),
                     "updated": st.get("updated", ""), "verdict": st.get("verdict"),
                     "proposed_verdict": st.get("proposed_verdict"),
                     "prepare_s": ov.get("prepare_seconds"),
                     "plan_s": (pl.get("timing") or {}).get("total_s"),
                     "within_budget": (pl.get("timing") or {}).get("within_budget"),
                     "arm": pl.get("arm"), "plan_status": pl.get("status"),
                     "llm_calls": sum(int(a.get("llm_calls") or 0) for a in att) if att else None,
                     "last_log": (st.get("log") or [""])[-1]})
    rows.sort(key=lambda r: r["updated"], reverse=True)
    return {"current": engine.current, "queue": waiting, "fractions": rows}


def _analyse(name: str, lines: list[str], **extra) -> dict:
    return {"name": name, "n_lines": len(lines),
            "errors": [ln for ln in lines if _ERR.search(ln)][-30:],
            "warnings": [ln for ln in lines if _WARN.search(ln) and not _ERR.search(ln)][-30:],
            "n_errors": sum(bool(_ERR.search(ln)) for ln in lines),
            "n_warnings": sum(bool(_WARN.search(ln)) and not _ERR.search(ln) for ln in lines),
            "tail": lines[-400:], **extra}


def logs_report(engine) -> dict:
    """Show the per-fraction processing records and the batch-run logs in output/logs, split into errors and warnings."""
    out = []
    for case, fx in _fractions(engine):
        st = engine.state(case, fx)
        out.append(_analyse(f"{case} fx{fx}", list(st.get("log") or []), case=case, fx=fx,
                            kind="fraction", updated=st.get("updated", "")))
    logdir = engine.out / "logs"
    if logdir.is_dir():
        for p in sorted(logdir.glob("*.log")):
            try:
                lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            out.append(_analyse(p.name, lines, kind="file", case=None, fx=None,
                                updated=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p.stat().st_mtime))))
    return {"sources": out}


def _folder_size(p: Path) -> dict:
    hit = _sizes.get(str(p))
    if hit and time.time() - hit[0] < 60:
        return hit[1]
    n = size = 0
    for root, _, names in os.walk(p):
        for f in names:
            try:
                size += os.path.getsize(os.path.join(root, f))
                n += 1
            except OSError:
                pass
    out = {"path": str(p), "files": n, "size_mb": round(size / 1e6, 1)}
    _sizes[str(p)] = (time.time(), out)
    return out


def _version(mod: str) -> str:
    try:
        return str(getattr(__import__(mod), "__version__", "?"))
    except Exception:
        return "없음"


def system_report(engine, web_dir: Path) -> dict:
    du = shutil.disk_usage(engine.out)
    cfg = engine.cfg()
    return {"uptime_s": round(time.time() - STARTED),
            "python": sys.version.split()[0], "platform": platform.platform(),
            "packages": {m: _version(m) for m in ("numpy", "scipy", "pydicom", "SimpleITK", "matplotlib")},
            "disk": {"total_gb": round(du.total / 1e9, 1), "free_gb": round(du.free / 1e9, 1)},
            "folders": {k: _folder_size(p) for k, p in (("data", engine.data), ("output", engine.out),
                                                        ("incoming", engine.incoming),
                                                        ("outgoing", engine.outgoing))},
            "config": {"version": cfg.version, "hash": cfg.constraint_hash,
                       "required_structures": list(cfg.required_structures)},
            "web": "React 화면 (webapp_dist)" if web_dir.name == "webapp_dist" else "기본 화면 (webapp)",
            "sessions_cached": len(engine.sessions), "health": engine.health()}
