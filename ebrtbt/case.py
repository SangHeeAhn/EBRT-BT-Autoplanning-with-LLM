"""Reading a patient folder and building a session.

Folder layout (see data/README.md)
    <case>/
      case.json            (optional) prescription, planned fraction count, etc.
      ebrt/                EBRT planning CT, RTSTRUCT, RTPLAN, RTDOSE  (subfolders allowed)
      bt/fx1/ fx2/ ...     CT, RTSTRUCT, RTPLAN per BT fraction        (*.dcm, directly under the folder)

`open_session()` prepares, in one go, the TG-43 context of the current fraction, the treatment course (Course), the EBRT dose,
the registration and the voxel background. Without an EBRT folder it still works, assuming a uniform prescription dose.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pydicom

from brachyplan.dose.kernel import compute_kernel
from brachyplan.optim.pipeline import PlanContext, build_kernels, load_context

from .config import Config
from .course import Course, EbrtInfo, EbrtPhaseRx, FractionRecord
from .ebrt import EbrtPlan, ebrt_structure_metrics, load_ebrt
from .ingest import maybe_dicom
from .mapping import DisplacementFieldMapping, IdentityMapping, SpatialMapping
from .voxel import VoxelBackground, build_background

MODALITIES = ("CT", "MR", "RTSTRUCT", "RTPLAN", "RTDOSE")


_SCAN_TAGS = ["Modality", "SOPInstanceUID", "SeriesInstanceUID", "FrameOfReferenceUID",
              "ReferencedFrameOfReferenceSequence", "ReferencedStructureSetSequence"]


def scan_dicom(folder: str | Path, recursive: bool = True) -> dict[str, list[str]]:
    """Collect the DICOM files of a folder by modality (files without an extension are tried too).

    * If there are several RTSTRUCTs, the one referenced by the RTPLAN is put first (callers use [0]).
    * If there are several CT/MR series (scout, rescan, etc.), only one is kept: among the series sharing the
      frame of reference of the first RTSTRUCT, the one with the most slices.
    """
    out: dict[str, list[str]] = {m: [] for m in MODALITIES}
    folder = Path(folder)
    if not folder.is_dir():
        return out
    series: dict[str, tuple[str, str]] = {}          # image path -> (series UID, FoR)
    struct: dict[str, tuple[str, str]] = {}          # RTSTRUCT path -> (SOP UID, FoR)
    plan_refs: set[str] = set()
    it = folder.rglob("*") if recursive else folder.glob("*")
    for p in sorted(it):
        if not maybe_dicom(p):
            continue
        try:
            ds = pydicom.dcmread(str(p), stop_before_pixels=True, specific_tags=_SCAN_TAGS)
        except Exception:
            continue
        mod = str(getattr(ds, "Modality", ""))
        if mod not in out:
            continue
        out[mod].append(str(p))
        if mod in ("CT", "MR"):
            series[str(p)] = (str(getattr(ds, "SeriesInstanceUID", "") or ""),
                              str(getattr(ds, "FrameOfReferenceUID", "") or ""))
        elif mod == "RTSTRUCT":
            seq = ds.get("ReferencedFrameOfReferenceSequence", [])
            struct[str(p)] = (str(getattr(ds, "SOPInstanceUID", "") or ""),
                              str(getattr(seq[0], "FrameOfReferenceUID", "") or "") if len(seq) else "")
        elif mod == "RTPLAN":
            for r in ds.get("ReferencedStructureSetSequence", []):
                plan_refs.add(str(getattr(r, "ReferencedSOPInstanceUID", "") or ""))
    out["RTSTRUCT"].sort(key=lambda p: (struct[p][0] not in plan_refs, p))
    want = struct[out["RTSTRUCT"][0]][1] if out["RTSTRUCT"] else ""
    for mod in ("CT", "MR"):
        groups: dict[str, list[str]] = {}
        for p in out[mod]:
            groups.setdefault(series[p][0], []).append(p)
        if len(groups) > 1:
            out[mod] = max(groups.values(),
                           key=lambda g: (bool(want) and series[g[0]][1] == want, len(g)))
    return out


@dataclass
class CaseLayout:
    root: Path
    ebrt_dir: Path | None
    fractions: dict[int, Path]
    meta: dict

    @property
    def name(self) -> str:
        return self.root.name


def find_case(root: str | Path) -> CaseLayout:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"케이스 폴더가 없습니다: {root}")
    meta = {}
    if (root / "case.json").is_file():
        meta = json.loads((root / "case.json").read_text(encoding="utf-8"))
    fractions: dict[int, Path] = {}
    bt = root / "bt"
    if bt.is_dir():
        for d in sorted(bt.iterdir()):
            m = re.fullmatch(r"(?:fx|fr|fraction)[ _-]?(\d+)", d.name, re.I)
            if d.is_dir() and m:
                fractions[int(m.group(1))] = d
    if not fractions:
        raise FileNotFoundError(f"BT fraction 폴더가 없습니다: {bt}/fx1, fx2, ...")
    ebrt = root / "ebrt"
    return CaseLayout(root=root, ebrt_dir=ebrt if ebrt.is_dir() else None,
                      fractions=fractions, meta=meta)


# ---------------------------------------------------------------------------
class FractionPlan:
    """One BT fraction — a PlanContext with point-dose metrics added.

    evaluate(t) returns the structure DVH metrics (physical dose, Gy) and the point metrics from the settings (PointA, RV_point).
    It remembers the last evaluated dwell times so that image rendering can follow.
    """

    def __init__(self, ctx: PlanContext, cfg: Config, index: int, folder: str = ""):
        self.ctx, self.cfg, self.index, self.folder = ctx, cfg, index, folder
        self.last_t: np.ndarray | None = None
        self._points: dict[str, np.ndarray] = {}
        self._all_points = None
        aliases = cfg.raw.get("point_aliases") or {}
        for canon, names in aliases.items():
            want = {re.sub(r"[^a-z0-9]", "", n.lower()) for n in names}
            pts = [p for nm, p in ctx.plan.dose_points.items()
                   if re.sub(r"[^a-z0-9]", "", nm.lower()) in want]
            if pts:
                self._points[canon] = compute_kernel(ctx.calc, np.asarray(pts),
                                                     ctx.plan.dwells, ctx.sk)

    # PlanContext delegation ------------------------------------------------------
    def __getattr__(self, name):
        return getattr(self.ctx, name)

    @property
    def initial_t(self) -> np.ndarray:
        """Dwell times of the initial BT plan received from the TPS."""
        return self.ctx.clinical_t

    def point_doses(self, t) -> dict[str, float]:
        """Physical dose for 1 fx [Gy] at every dose reference point in the plan (names exactly as assigned in the TPS)."""
        if self._all_points is None:
            names = list(self.ctx.plan.dose_points)
            K = (compute_kernel(self.ctx.calc, np.asarray([self.ctx.plan.dose_points[n] for n in names]),
                                self.ctx.plan.dwells, self.ctx.sk) if names else None)
            self._all_points = (names, K)
        names, K = self._all_points
        if K is None:
            return {}
        d = K.T @ np.asarray(t, dtype=float)
        return {n: float(v) for n, v in zip(names, d)}

    def evaluate(self, t) -> dict[str, dict[str, float]]:
        t = np.asarray(t, dtype=float)
        self.last_t = t.copy()
        m = self.ctx.evaluate(t)
        for canon, K in self._points.items():
            d = K.T @ t
            # Point A is the left/right mean; OAR reference points use the maximum
            m[canon] = {"point_Gy": float(d.mean() if canon == "PointA" else d.max())}
        return m


def load_fraction(folder: str | Path, cfg: Config, index: int) -> FractionPlan:
    bt = cfg.section("bt")
    # Read only the structures used for planning. A real RTSTRUCT also contains BODY, femoral heads and
    # auto-segmented structures; reading them all makes the grid and influence matrix needlessly large.
    rois = bt.get("structures") or sorted(
        {c.structure for c in cfg.constraints if c.metric != "point_Gy"}
        | set(cfg.required_structures))
    ctx = load_context(str(folder), source_name=bt.get("source", "ir192_mHDR_v2_clrp"),
                       spacing_mm=float(bt.get("grid_spacing_mm", 2.0)), roi_names=rois)
    build_kernels(ctx)
    if not ctx.kernels:
        raise ValueError(f"구조물 마스크가 비어 있습니다 (RTSTRUCT 확인): {folder}")
    return FractionPlan(ctx, cfg, index, str(folder))


# ---------------------------------------------------------------------------
@dataclass
class Session:
    cfg: Config
    layout: CaseLayout
    fraction: FractionPlan
    course: Course
    ebrt_plan: EbrtPlan | None = None
    mapping: SpatialMapping | None = None
    background: VoxelBackground | None = None
    registration: dict = field(default_factory=dict)       # registration QA summary
    previous: list[FractionPlan] = field(default_factory=list)
    # completed fractions that can be carried over voxel-wise: (number, PlanContext, dwell times, mapping from this CT -> that CT)
    previous_maps: list = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def basis(self) -> str:
        return self.cfg.get("ebrt", "basis", "prescription")


def _prescription(layout: CaseLayout, cfg: Config) -> list[EbrtPhaseRx]:
    e = layout.meta.get("ebrt") or {}
    return [EbrtPhaseRx(
        dose_gy=float(e.get("dose_gy", cfg.get("ebrt", "default_dose_gy", 45.0))),
        fractions=int(e.get("fractions", cfg.get("ebrt", "default_fractions", 25))),
        label="pelvis")]


def _register(fixed_files, moving_files, cfg, roi_pts, cache: Path, mode: str, log):
    """Run registration (uses the cache). Returns: (mapping, QA summary dict)."""
    if mode == "identity":
        return IdentityMapping(), {"mode": "identity"}
    qa_path = cache.with_suffix(".json")
    from . import registration as reg
    reg_cfg = dict(cfg.section("registration"))
    if mode == "rigid":
        reg_cfg["mode"] = "rigid"
    # use the saved result only when the input files, settings and algorithm are unchanged
    inputs = [[(Path(p).name, Path(p).stat().st_size) for p in sorted(f[m])]
              for f in (fixed_files, moving_files) for m in ("CT", "RTSTRUCT")]
    finger = hashlib.sha1(json.dumps([inputs, reg_cfg, reg.ALGO_VERSION], sort_keys=True,
                                     default=str).encode("utf-8")).hexdigest()[:16]
    if cache.is_file() and qa_path.is_file():
        qa = json.loads(qa_path.read_text("utf-8"))
        if qa.get("fingerprint") == finger:
            return DisplacementFieldMapping.load(str(cache)), qa
    res = reg.register_ct(
        fixed_files["CT"], moving_files["CT"], reg_cfg,
        fixed_rtstruct=(fixed_files["RTSTRUCT"] or [None])[0],
        moving_rtstruct=(moving_files["RTSTRUCT"] or [None])[0],
        roi_points_mm=roi_pts, log=log)
    qa = {"mode": res.mode, "elapsed_s": round(res.elapsed_s, 1), "qa": res.qa,
          "summary": res.summary_lines(), "fingerprint": finger}
    cache.parent.mkdir(parents=True, exist_ok=True)
    res.mapping.save(str(cache))
    qa_path.write_text(json.dumps(qa, indent=1, ensure_ascii=False), encoding="utf-8")
    return res.mapping, qa


EBRT_METRICS_VERSION = 1


def registration_warnings(qa: dict, cfg: Config) -> tuple[list[str], list[str]]:
    """Warning text for when EBRT and BT structures are badly misaligned after registration, plus the names of those structures.

    Registration quality (DSC, HD95) has already been computed. Here the structures exceeding the criteria are picked and turned into sentences.
    The verdict (guard) uses DVH summation and is unaffected; the warning means that the voxel-accumulation reference values of the
    misaligned organs and the position of the overlaid EBRT dose are hard to trust.
    """
    q = cfg.raw.get("registration_qa") or {}
    dsc_min = float(q.get("structure_dsc_warn", 0.5))
    hd_max = float(q.get("structure_hd95_warn_mm", 20.0))
    mobile = set(q.get("mobile_structures") or [])
    fixed_bad, mobile_bad = [], []
    for name, v in (qa.get("structures") or {}).items():
        dsc, hd = v.get("dsc"), v.get("hd95_mm")
        why = []
        if dsc is not None and dsc < dsc_min:
            why.append(f"DSC {dsc:.2f}")
        if hd is not None and hd > hd_max:
            why.append(f"HD95 {hd:.0f} mm")
        if why:
            (mobile_bad if name in mobile else fixed_bad).append(f"{name} ({', '.join(why)})")
    out = []
    if fixed_bad:
        out.append("정합 후에도 EBRT와 BT의 구조물이 크게 어긋나 있습니다: " + ", ".join(fixed_bad) +
                   f" [기준 DSC {dsc_min:g} 미만 또는 HD95 {hd_max:g} mm 초과]. 이 장기의 voxel 누적값과 겹쳐 보는 "
                   "EBRT 선량 위치는 믿기 어렵습니다. 판정은 DVH 합산이라 영향이 없습니다. 영상을 눈으로 확인하십시오.")
    if mobile_bad:
        out.append("움직이는 장기의 겹침이 낮습니다: " + ", ".join(mobile_bad) +
                   ". 장은 촬영마다 위치가 달라 흔한 일이지만, 이 장기의 voxel 누적값은 참고하지 마십시오.")
    names = [x.split(" (")[0] for x in fixed_bad + mobile_bad]
    return out, names


def _ebrt_metrics_cached(plan: EbrtPlan, ebrt_files: dict, cfg: Config, cache: Path) -> dict:
    """EBRT structure DVH metrics. The calculation takes tens of seconds, so saved values are used if the input files and settings are unchanged."""
    spacing = float(cfg.get("accumulation", "ebrt_struct_spacing_mm", 2.5))
    inputs = [[(Path(p).name, Path(p).stat().st_size, Path(p).stat().st_mtime_ns) for p in sorted(ebrt_files[m])]
              for m in ("RTSTRUCT", "RTDOSE", "RTPLAN")]
    finger = hashlib.sha1(json.dumps(
        [inputs, spacing, [ph.fractions for ph in plan.phases], cfg.raw.get("alpha_beta"),
         [(c.structure, c.alpha_beta) for c in cfg.constraints],      # in case α/β was changed in the constraint table
         cfg.raw.get("roi_aliases"), EBRT_METRICS_VERSION], sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
    try:
        saved = json.loads(cache.read_text("utf-8"))
        if saved.get("fingerprint") == finger:
            return saved["metrics"]
    except (OSError, ValueError, KeyError):
        pass
    metrics = ebrt_structure_metrics(plan, ebrt_files["RTSTRUCT"][0], cfg.alpha_beta_of, spacing_mm=spacing)
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"fingerprint": finger, "metrics": metrics}, ensure_ascii=False,
                                    default=lambda o: o.item()), encoding="utf-8")
        metrics = json.loads(cache.read_text("utf-8"))["metrics"]     # use the same values as the saved copy
    except (OSError, TypeError, ValueError):
        pass
    return metrics


def open_session(
    case_dir: str | Path,
    cfg: Config,
    fraction: int | None = None,
    registration: str = "auto",          # auto | dir | rigid | identity | none
    work_dir: str | Path | None = None,
    log=print,
) -> Session:
    """Prepare everything needed to plan the current fraction from the case folder."""
    layout = find_case(case_dir)
    k = fraction or max(layout.fractions)
    if k not in layout.fractions:
        raise FileNotFoundError(f"fx{k} 폴더가 없습니다 (있는 것: {sorted(layout.fractions)})")
    work = Path(work_dir) if work_dir else Path("output") / layout.name
    notes: list[str] = []

    cur = load_fraction(layout.fractions[k], cfg, k)
    log(f"[BT] fx{k}: dwell {len(cur.ctx.plan.dwells)}개, 구조물 {sorted(cur.ctx.kernels)}")

    # --- completed fractions ------------------------------------------------------
    previous: list[FractionPlan] = []
    delivered: list[FractionRecord] = []
    for j in sorted(layout.fractions):
        if j >= k:
            continue
        fp = load_fraction(layout.fractions[j], cfg, j)
        previous.append(fp)
        delivered.append(FractionRecord(index=j, metrics=fp.evaluate(fp.initial_t),
                                        label=layout.fractions[j].name))
    missing = [j for j in range(1, k) if j not in layout.fractions]
    if missing:
        notes.append(f"fx{missing} 폴더가 없습니다 — 그 fraction은 이번 값이 반복된 것으로 가정합니다.")
        for j in missing:
            delivered.append(FractionRecord(index=j, metrics={}, label="missing"))
        delivered.sort(key=lambda r: r.index)

    # Planned fraction count: case.json > BT RTPLAN (NumberOfFractionsPlanned) > settings default
    plan_n = int(getattr(cur.ctx.plan, "n_fractions", 0) or 0)
    if "bt_planned_fractions" in layout.meta:
        planned = int(layout.meta["bt_planned_fractions"])
    elif plan_n > 1:
        planned = plan_n
    else:
        planned = int(cfg.get("bt", "planned_fractions", 5))
        notes.append(f"BT RTPLAN에 계획 fraction 수가 없어 설정 기본값 {planned} fx를 씁니다.")
    if planned < k:
        notes.append(f"계획 fraction 수({planned})보다 이번 fraction 번호({k})가 큽니다 — "
                     f"추가 fraction으로 보고 계획 수를 {k}로 둡니다.")
        planned = k
    course = Course(ebrt=EbrtInfo(phases=_prescription(layout, cfg)),
                    planned_fractions=planned, delivered=delivered)

    sess = Session(cfg=cfg, layout=layout, fraction=cur, course=course,
                   previous=previous, notes=notes)

    # --- EBRT ---------------------------------------------------------------
    if layout.ebrt_dir is None:
        notes.append("ebrt 폴더가 없습니다 — 처방 균일 가정만 사용합니다.")
        return sess
    ef = scan_dicom(layout.ebrt_dir)
    try:
        sess.ebrt_plan = load_ebrt(ef, fractions_override=course.ebrt.phases[0].fractions)
    except (FileNotFoundError, ValueError, NotImplementedError) as e:
        notes.append(f"EBRT 선량을 읽지 못했습니다 — 처방 균일 가정만 사용합니다: {e}")
        return sess
    log(f"[EBRT] {sess.ebrt_plan.summary()}")
    rx_n, rx_d = course.ebrt.phases[0].fractions, course.ebrt.phases[0].dose_gy
    phases = sess.ebrt_plan.phases
    if not any(ph.fractions == rx_n and (ph.prescription_gy is None
                                         or abs(ph.prescription_gy - rx_d) < 0.5) for ph in phases):
        seen = ", ".join(f"{'?' if ph.prescription_gy is None else format(ph.prescription_gy, 'g')} Gy/"
                         f"{ph.fractions} fx" for ph in phases)
        notes.append(f"RTPLAN의 처방({seen})이 판정에 쓰는 균일 가정 처방({rx_d:g} Gy/{rx_n} fx)과 "
                     f"다릅니다 — case.json의 ebrt(dose_gy, fractions)를 확인하십시오.")
    if len(phases) > 1:
        notes.append(f"EBRT 계획 {len(phases)}개({', '.join(ph.label or '?' for ph in phases)})를 순차 "
                     f"phase로 합산했습니다 — 재계획본이 섞여 있으면 중복 합산되니 ebrt 폴더를 확인하십시오.")
    for ph in phases:
        ref = ph.prescription_gy or (rx_d if len(phases) == 1 else None)
        if ref and not 0.6 * ref <= ph.dose.max <= 1.6 * ref:
            notes.append(f"EBRT RTDOSE({ph.label or '?'})의 최대선량 {ph.dose.max:.1f} Gy가 처방 "
                         f"{ref:g} Gy와 크게 다릅니다 — 1회분 선량이거나 다른 계획의 선량일 수 있습니다.")
    if ef["RTSTRUCT"]:
        course.ebrt.metrics_eqd2 = _ebrt_metrics_cached(sess.ebrt_plan, ef, cfg, work / "ebrt_metrics.json")
    else:
        notes.append("EBRT RTSTRUCT가 없어 환자별 EBRT DVH 합산(patient_dvh)은 계산하지 않습니다.")

    # --- registration + voxel background ---------------------------------------------------
    if registration == "none":
        return sess
    bf = scan_dicom(layout.fractions[k], recursive=False)
    mode = registration
    if mode in ("auto", "dir", "rigid") and not (bf["CT"] and ef["CT"]):
        notes.append("BT 또는 EBRT CT가 없어 정합을 하지 못했습니다 — voxel 누적을 생략합니다.")
        return sess
    roi = np.vstack([cur.ctx.grid.points_at(idx) for idx in cur.ctx.voxel_index.values()])
    try:
        sess.mapping, sess.registration = _register(
            bf, ef, cfg, roi, work / "registration" / f"fx{k}_to_ebrt.npz", mode, log)
    except Exception as e:                       # a registration failure does not block the decision path
        notes.append(f"정합 실패 — voxel 누적을 생략합니다: {e}")
        return sess
    # If a manual registration saved from the registration review screen exists, use it instead of the automatic result (rigid)
    from .manual_reg import session_override
    manual, sess.registration, warn = session_override(work, k, bf, ef, sess.registration)
    if manual is not None:
        sess.mapping = manual
    if warn:
        notes.append(f"정합: {warn}")
    for line in sess.registration.get("summary", []):
        log("[정합] " + line)
    rq = sess.registration.get("qa", {})
    notes.extend(f"정합: {w}" for w in rq.get("warnings", []))
    notes.extend(f"정합: {w}" for w in registration_warnings(rq, cfg)[0])
    if rq.get("posture", {}).get("differs"):
        acc = cfg.raw.setdefault("accumulation", {})
        sig = max(float(acc.get("uncertainty_sigma_mm", 0) or 0),
                  float(acc.get("uncertainty_sigma_mm_posture", 5.0)))
        acc["uncertainty_sigma_mm"] = sig
        po = rq["posture"]
        notes.append(f"EBRT({po['moving']})와 BT({po['fixed']})의 자세가 다릅니다 — 뼈 기준 rigid로 "
                     f"맞췄고, voxel 누적의 위치 불확실성을 ±{sig:g} mm로 넓혔습니다. 연부조직 변형이 "
                     f"커서 voxel 누적값은 참고용이며, 판정은 DVH 합산 경로를 따릅니다.")

    prev_maps = []
    if cfg.get("accumulation", "bt_to_bt_registration", True) and mode != "identity":
        for fp in previous:
            pf = scan_dicom(fp.folder, recursive=False)
            if not pf["CT"]:
                continue
            try:
                m, _ = _register(bf, pf, cfg, roi,
                                 work / "registration" / f"fx{k}_to_fx{fp.index}.npz", mode, log)
                prev_maps.append((fp.index, fp.ctx, fp.initial_t, m))
            except Exception as e:
                notes.append(f"fx{k}->fx{fp.index} 정합 실패 — 그 fraction은 DVH 합산으로 더합니다: {e}")
    sess.previous_maps = prev_maps
    sess.background = build_background(cur.ctx, sess.ebrt_plan, sess.mapping, cfg, prev_maps)
    notes.extend(sess.background.notes)
    return sess
