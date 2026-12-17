"""DICOM loading — CT / RTSTRUCT / RTPLAN / RTDOSE.

Coordinate system policy
-----------
This package uses the **DICOM patient coordinate system (mm)** as its internal standard.
ControlPoint3DPosition of RTPLAN, ContourData of RTSTRUCT and
ImagePositionPatient of CT all share the same Frame of Reference, so
they can be used as is without any conversion. (pyTG43 converts to IEC 61217, but
TG-43 only needs the source-local coordinate system, so the choice of global coordinate system is irrelevant.)
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pydicom


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class CTGeometry:
    """Geometry of a CT series. Used to define the dose grid and to rasterize structures."""

    origin: np.ndarray          # (3,) ImagePositionPatient of the first slice [mm]
    spacing: np.ndarray         # (3,) (dx, dy, dz) [mm]
    shape: tuple[int, int, int]  # (nz, ny, nx)
    z_positions: np.ndarray     # (nz,) slice z in ascending order [mm]
    hu: np.ndarray | None = None  # (nz, ny, nx) HU. None when load_pixels=False

    def voxel_volume_cm3(self) -> float:
        return float(np.prod(self.spacing)) / 1000.0


@dataclass
class Dwell:
    """A single dwell position."""

    position: np.ndarray   # (3,) [mm], DICOM patient coordinates
    time_s: float
    axis: np.ndarray       # (3,) unit vector, approximation of the source long axis
    channel: int


@dataclass
class PlanInfo:
    dwells: list[Dwell]
    sk_ref: float                 # ReferenceAirKermaRate [U = uGy m^2 / h]
    half_life_days: float
    isotope: str
    ref_date: datetime | None
    n_fractions: int
    fraction_dose_gy: float | None
    dose_points: dict[str, np.ndarray] = field(default_factory=dict)   # name -> (3,) mm
    dose_point_tps: dict[str, float] = field(default_factory=dict)     # name -> Gy/fx

    def total_time_s(self) -> float:
        return float(sum(d.time_s for d in self.dwells))

    def sk_at(self, when: datetime | None) -> float:
        """Decay-corrected air-kerma strength [U]."""
        if when is None or self.ref_date is None:
            return self.sk_ref
        days = (when - self.ref_date).total_seconds() / 86400.0
        return self.sk_ref * float(np.exp(-np.log(2.0) * days / self.half_life_days))


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def _parse_dt(date_value, time_value=None) -> datetime | None:
    if not date_value:
        return None
    s = str(date_value)[:8]
    try:
        dt = datetime.strptime(s, "%Y%m%d")
    except ValueError:
        return None
    if time_value:
        t = str(time_value).split(".")[0].ljust(6, "0")[:6]
        try:
            dt = dt.replace(hour=int(t[0:2]), minute=int(t[2:4]), second=int(t[4:6]))
        except ValueError:
            pass
    return dt


def find_files(case_dir: str) -> dict[str, list[str]]:
    """Find the file paths per modality in a directory (by tag, not by file name)."""
    out: dict[str, list[str]] = {"CT": [], "RTSTRUCT": [], "RTPLAN": [], "RTDOSE": []}
    for path in sorted(glob.glob(os.path.join(case_dir, "*.dcm"))):
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=["Modality"])
        except Exception:
            continue
        mod = str(getattr(ds, "Modality", ""))
        if mod in out:
            out[mod].append(path)
    return out


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
def load_ct(paths: list[str], load_pixels: bool = False) -> CTGeometry:
    if not paths:
        raise ValueError("CT 파일이 없습니다.")
    headers = []
    for p in paths:
        ds = pydicom.dcmread(p, stop_before_pixels=True)
        headers.append((float(ds.ImagePositionPatient[2]), p, ds))
    headers.sort(key=lambda x: x[0])

    z = np.array([h[0] for h in headers], dtype=float)
    first = headers[0][2]

    orient = np.asarray(first.ImageOrientationPatient, dtype=float)
    if not (np.allclose(orient[:3], [1, 0, 0]) and np.allclose(orient[3:], [0, 1, 0])):
        raise NotImplementedError(
            "축방향(axial) 정렬 CT만 지원합니다. ImageOrientationPatient = "
            f"{orient.tolist()}"
        )

    dz = np.diff(z)
    if len(dz) and (np.max(dz) - np.min(dz)) > 1e-3:
        raise ValueError(f"슬라이스 간격이 불균일합니다: {np.min(dz):.4f} ~ {np.max(dz):.4f} mm")
    dz_val = float(dz[0]) if len(dz) else float(getattr(first, "SliceThickness", 1.0))

    px = np.asarray(first.PixelSpacing, dtype=float)  # [row(y), col(x)]
    origin = np.asarray(first.ImagePositionPatient, dtype=float)
    shape = (len(headers), int(first.Rows), int(first.Columns))
    spacing = np.array([float(px[1]), float(px[0]), dz_val], dtype=float)  # (dx, dy, dz)

    hu = None
    if load_pixels:
        vol = np.empty(shape, dtype=np.int16)
        for i, (_, p, _) in enumerate(headers):
            ds = pydicom.dcmread(p)
            arr = ds.pixel_array.astype(np.int32)
            slope = float(getattr(ds, "RescaleSlope", 1.0))
            intercept = float(getattr(ds, "RescaleIntercept", 0.0))
            vol[i] = (arr * slope + intercept).astype(np.int16)
        hu = vol

    return CTGeometry(origin=origin, spacing=spacing, shape=shape, z_positions=z, hu=hu)


def load_plan(path: str, rtdose_path: str | None = None) -> PlanInfo:
    """Extract dwell / source information from the RTPLAN. If an RTDOSE exists, dose points are attached as well."""
    rp = pydicom.dcmread(path)

    if not hasattr(rp, "SourceSequence") or len(rp.SourceSequence) == 0:
        raise ValueError("RTPLAN에 SourceSequence가 없습니다 (brachytherapy plan이 아님).")
    src = rp.SourceSequence[0]
    sk_ref = float(src.ReferenceAirKermaRate)
    half_life = float(src.SourceIsotopeHalfLife)
    isotope = str(getattr(src, "SourceIsotopeName", "?"))
    ref_date = _parse_dt(getattr(src, "SourceStrengthReferenceDate", None),
                         getattr(src, "SourceStrengthReferenceTime", None))

    dwells: list[Dwell] = []
    for setup in rp.ApplicationSetupSequence:
        for ch in setup.ChannelSequence:
            cps = ch.BrachyControlPointSequence
            total_time = float(ch.ChannelTotalTime)
            final_w = float(ch.FinalCumulativeTimeWeight)
            if final_w <= 0:
                continue          # without weight information the times cannot be recovered
            # Channels with ChannelTotalTime == 0 (all dwell times 0) are **not skipped** either.
            # Their positions are valid, and the number of dwells must not change when an
            # exported RTPLAN is read back (rtplan_writer round-trip check).
            positions, times = [], []
            # Control points come in (arrival, departure) pairs. With an odd count the last one is ignored.
            for i in range(0, len(cps) - 1, 2):
                p = np.asarray(cps[i].ControlPoint3DPosition, dtype=float)
                w0 = float(cps[i].CumulativeTimeWeight)
                w1 = float(cps[i + 1].CumulativeTimeWeight)
                positions.append(p)
                times.append(0.0 if total_time <= 0
                             else (w1 - w0) / final_w * total_time)
            if not positions:
                continue
            arr = np.asarray(positions)
            n = len(arr)
            ch_num = int(ch.ChannelNumber)
            for k in range(n):
                a = arr[max(k - 1, 0)]
                b = arr[min(k + 1, n - 1)]
                vec = b - a
                norm = float(np.linalg.norm(vec))
                axis = vec / norm if norm > 1e-9 else np.array([0.0, 0.0, 1.0])
                dwells.append(Dwell(position=arr[k], time_s=float(times[k]),
                                    axis=axis, channel=ch_num))

    n_fx, fx_dose = 1, None
    if "FractionGroupSequence" in rp and len(rp.FractionGroupSequence):
        fg = rp.FractionGroupSequence[0]
        n_fx = int(getattr(fg, "NumberOfFractionsPlanned", 1) or 1)
        rbs = fg.get("ReferencedBrachyApplicationSetupSequence", [])
        if len(rbs) and "BrachyApplicationSetupDose" in rbs[0]:
            fx_dose = float(rbs[0].BrachyApplicationSetupDose)

    info = PlanInfo(
        dwells=dwells, sk_ref=sk_ref, half_life_days=half_life, isotope=isotope,
        ref_date=ref_date, n_fractions=n_fx, fraction_dose_gy=fx_dose,
    )

    # DoseReferenceSequence of RTPLAN = point doses computed by the TPS
    for dref in rp.get("DoseReferenceSequence", []):
        name = str(getattr(dref, "DoseReferenceDescription", "")).strip()
        if name and "TargetPrescriptionDose" in dref:
            info.dose_point_tps[name] = float(dref.TargetPrescriptionDose)

    # ROIs of RTDOSE = dose point coordinates
    if rtdose_path:
        rd = pydicom.dcmread(rtdose_path)
        names = {int(s.ROINumber): str(s.ROIName).strip()
                 for s in rd.get("StructureSetROISequence", [])}
        for roi in rd.get("ROIContourSequence", []):
            nm = names.get(int(roi.ReferencedROINumber))
            cs = roi.get("ContourSequence", [])
            if nm and len(cs):
                info.dose_points[nm] = np.asarray(cs[0].ContourData, dtype=float)[:3]

    return info


def dose_grid_present(rtdose_path: str) -> bool:
    """Check whether the RTDOSE actually contains a 3D dose grid."""
    rd = pydicom.dcmread(rtdose_path, stop_before_pixels=True)
    return "PixelData" in rd or "GridFrameOffsetVector" in rd


def check_frame_of_reference(files: dict[str, list[str]]) -> tuple[dict[str, str], list[str]]:
    """Collect the FrameOfReferenceUID per modality and find mismatches.

    RTSTRUCT/RTPLAN/RTDOSE must share the same FoR for dose-structure calculations to hold.
    If the CT has a different FoR, the CT cannot be used together with them without registration.

    Returns
    -------
    (modality -> FoR UID, list of warning messages)
    """
    fors: dict[str, str] = {}
    for mod, paths in files.items():
        if not paths:
            continue
        ds = pydicom.dcmread(paths[0], stop_before_pixels=True)
        if mod == "RTSTRUCT":
            seq = ds.get("ReferencedFrameOfReferenceSequence", [])
            uid = str(seq[0].FrameOfReferenceUID) if len(seq) else ""
        else:
            uid = str(getattr(ds, "FrameOfReferenceUID", ""))
        if uid:
            fors[mod] = uid

    warnings: list[str] = []
    plan_group = [m for m in ("RTSTRUCT", "RTPLAN", "RTDOSE") if m in fors]
    if plan_group:
        ref = fors[plan_group[0]]
        for m in plan_group[1:]:
            if fors[m] != ref:
                warnings.append(f"{plan_group[0]}와 {m}의 FrameOfReference가 다릅니다.")
        if "CT" in fors and fors["CT"] != ref:
            warnings.append(
                "CT의 FrameOfReference가 RTSTRUCT/RTPLAN과 다릅니다 — "
                "구조물은 다른 영상(예: MR)에 그려졌습니다. "
                "영상 등록(registration) 없이 CT를 선량/구조물과 함께 쓰면 안 됩니다."
            )
    return fors, warnings
