"""EBRT dose — RTDOSE loading, interpolation at arbitrary points, EQD2 conversion, structure DVH.

Supports multiple phases (e.g. pelvis 45 Gy/25 fx + nodal boost 10 Gy/5 fx).
Each phase has a different number of fractions, so EQD2 is computed per phase and summed.
SIB is handled automatically within a phase through the per-voxel d = D/n.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pydicom
from scipy.ndimage import map_coordinates

from brachyplan.dose.dvh import DVH
from brachyplan.dose.kernel import make_grid
from brachyplan.io.struct_to_mask import build_masks, contour_frame

from .eqd2 import eqd2_fractionated

TARGET_NAMES = ("GTV", "HR_CTV", "IR_CTV")


# ---------------------------------------------------------------------------
@dataclass
class DoseVolume:
    """Axis-aligned 3D dose grid [Gy]."""

    array: np.ndarray        # (nz, ny, nx), z ascending
    origin: np.ndarray       # (3,) centre of the first voxel (x, y, z) [mm]
    spacing: np.ndarray      # (3,) (dx, dy, dz) [mm]

    @property
    def max(self) -> float:
        return float(self.array.max())

    def sample(self, points_mm: np.ndarray) -> np.ndarray:
        """Trilinear interpolation at points in patient coordinates. 0 outside the grid."""
        p = np.atleast_2d(np.asarray(points_mm, dtype=float))
        idx = (p - self.origin) / self.spacing
        coords = np.stack([idx[:, 2], idx[:, 1], idx[:, 0]])
        return map_coordinates(self.array, coords, order=1, mode="constant", cval=0.0)

    def covers(self, points_mm: np.ndarray) -> float:
        """Fraction of the points lying inside the grid (0~1). For detecting registration/coordinate errors."""
        p = np.atleast_2d(np.asarray(points_mm, dtype=float))
        idx = (p - self.origin) / self.spacing
        hi = np.array(self.array.shape[::-1]) - 1
        inside = np.all((idx >= 0) & (idx <= hi), axis=1)
        return float(inside.mean()) if len(p) else 0.0


def load_rtdose(path: str | Path) -> tuple[DoseVolume, pydicom.Dataset]:
    ds = pydicom.dcmread(str(path))
    if str(getattr(ds, "Modality", "")) != "RTDOSE":
        raise ValueError(f"RTDOSE가 아닙니다: {path}")
    if "PixelData" not in ds:
        raise ValueError(f"RTDOSE에 3D 선량 격자가 없습니다 (dose point만 있음): {path}")
    units = str(getattr(ds, "DoseUnits", "GY")).upper()
    if units != "GY":
        raise ValueError(f"DoseUnits={units} — 절대선량(GY)만 지원합니다: {path}")
    orient = np.asarray(ds.ImageOrientationPatient, dtype=float)
    row, col = orient[:3], orient[3:]                    # directions in which the column index / row index increase
    sx, sy = float(row[0]), float(col[1])
    if not (np.allclose(np.abs(row), [1, 0, 0], atol=1e-3)
            and np.allclose(np.abs(col), [0, 1, 0], atol=1e-3)):
        raise NotImplementedError(
            f"축방향 선량 격자만 지원합니다. ImageOrientationPatient={orient.tolist()}")

    arr = ds.pixel_array.astype(np.float64) * float(ds.DoseGridScaling)
    if arr.ndim == 2:
        arr = arr[None]
    offsets = np.asarray(getattr(ds, "GridFrameOffsetVector", [0.0]), dtype=float)
    ipp = np.asarray(ds.ImagePositionPatient, dtype=float)
    if len(offsets) > 1 and abs(offsets[0]) > 1e-6:      # some TPSs write absolute positions
        offsets = offsets - offsets[0]
    z = ipp[2] + offsets                                # signed relative offsets
    if len(z) > 1:
        dz = np.diff(z)
        if np.max(np.abs(dz - dz[0])) > 1e-3:
            raise ValueError(f"선량 격자의 z 간격이 불균일합니다: {path}")
        if dz[0] < 0:                       # z descending -> flip to ascending
            arr, z = arr[::-1], z[::-1]
        dz0 = abs(float(dz[0]))
    else:
        dz0 = float(getattr(ds, "SliceThickness", 1.0) or 1.0)
    px = np.asarray(ds.PixelSpacing, dtype=float)       # [row(y), col(x)]
    dx, dy = float(px[1]), float(px[0])
    x0, y0 = float(ipp[0]), float(ipp[1])
    # In prone positions (HFP etc.) rows/columns run along patient -x / -y -> flip to +x / +y order
    if sx < 0:
        arr, x0 = arr[:, :, ::-1], x0 - (arr.shape[2] - 1) * dx
    if sy < 0:
        arr, y0 = arr[:, ::-1, :], y0 - (arr.shape[1] - 1) * dy
    vol = DoseVolume(array=np.ascontiguousarray(arr),
                     origin=np.array([x0, y0, float(z[0])]),
                     spacing=np.array([dx, dy, dz0]))
    return vol, ds


# ---------------------------------------------------------------------------
@dataclass
class EbrtPhase:
    dose: DoseVolume
    fractions: int
    label: str = ""
    prescription_gy: float | None = None
    technique: str = ""               # VMAT | IMRT | 3D-CRT | "" (unknown)
    position: str = ""                # HFS | HFP | FFS | FFP ...
    n_beams: int = 0


@dataclass
class EbrtPlan:
    phases: list[EbrtPhase] = field(default_factory=list)

    def physical_at(self, points_mm) -> np.ndarray:
        return sum(ph.dose.sample(points_mm) for ph in self.phases)

    def eqd2_at(self, points_mm, alpha_beta: float) -> np.ndarray:
        """EBRT EQD2 [Gy] at the points. Physical dose is interpolated first, then converted to EQD2."""
        out = np.zeros(len(np.atleast_2d(points_mm)))
        for ph in self.phases:
            out += eqd2_fractionated(ph.dose.sample(points_mm), ph.fractions, alpha_beta)
        return out

    def eqd2_volume(self, alpha_beta: float) -> DoseVolume:
        """Grid converted to EQD2 first (for warp_order = eqd2_then_warp). Based on the grid of the first phase."""
        ref = self.phases[0].dose
        nz, ny, nx = ref.array.shape
        x = ref.origin[0] + np.arange(nx) * ref.spacing[0]
        y = ref.origin[1] + np.arange(ny) * ref.spacing[1]
        z = ref.origin[2] + np.arange(nz) * ref.spacing[2]
        Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
        pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
        return DoseVolume(self.eqd2_at(pts, alpha_beta).reshape(ref.array.shape),
                          ref.origin.copy(), ref.spacing.copy())

    @property
    def technique(self) -> str:
        return "/".join(sorted({ph.technique for ph in self.phases if ph.technique}))

    @property
    def position(self) -> str:
        return "/".join(sorted({ph.position for ph in self.phases if ph.position}))

    def summary(self) -> list[dict]:
        return [{"label": ph.label, "fractions": ph.fractions,
                 "prescription_gy": ph.prescription_gy, "max_gy": round(ph.dose.max, 2),
                 "technique": ph.technique, "position": ph.position, "n_beams": ph.n_beams}
                for ph in self.phases]


def is_prone(position: str) -> bool:
    """Whether the PatientPosition string is a prone position (HFP, FFP)."""
    return any(p.strip().upper().endswith("P") and len(p.strip()) == 3
               for p in str(position).split("/"))


def plan_technique(rp: pydicom.Dataset) -> tuple[str, str, int]:
    """Read (technique, position, number of treatment beams) from an external-beam RTPLAN.

    If any beam delivers while rotating it is VMAT; if the MLC moves during delivery at a fixed gantry (DYNAMIC) or
    there are many segments it is IMRT; everything else (static fields, including field-in-field with 4 segments or fewer)
    is treated as 3D-CRT. Setup beams are not counted.
    """
    arc = modulated = False
    n = 0
    for b in rp.get("BeamSequence", []):
        if str(getattr(b, "TreatmentDeliveryType", "TREATMENT")).upper() != "TREATMENT":
            continue
        n += 1
        cps = b.get("ControlPointSequence", [])
        rot = {str(getattr(cp, "GantryRotationDirection", "NONE") or "NONE").upper() for cp in cps}
        if rot - {"NONE"}:
            arc = True
        elif str(getattr(b, "BeamType", "STATIC")).upper() == "DYNAMIC" or len(cps) > 8:
            # a few control-point pairs in a STATIC beam are field-in-field (3D-CRT) segments
            modulated = True
    tech = "" if n == 0 else "VMAT" if arc else "IMRT" if modulated else "3D-CRT"
    pos = sorted({str(ps.PatientPosition).upper() for ps in rp.get("PatientSetupSequence", [])
                  if getattr(ps, "PatientPosition", "")})
    return tech, "/".join(pos), n


def _plan_fractions(rp: pydicom.Dataset) -> tuple[int | None, float | None]:
    n, rx = None, None
    fgs = rp.get("FractionGroupSequence", [])
    if len(fgs):
        n = int(getattr(fgs[0], "NumberOfFractionsPlanned", 0) or 0) or None
    for dr in rp.get("DoseReferenceSequence", []):
        if "TargetPrescriptionDose" in dr:
            v = float(dr.TargetPrescriptionDose)
            rx = v if rx is None else max(rx, v)
    return n, rx


def load_ebrt(files: dict[str, list[str]], fractions_override: int | None = None) -> EbrtPlan:
    """Read the EBRT dose from the per-modality file lists.

    * The number of fractions is read from the RTPLAN referenced by the RTDOSE. If absent, fractions_override.
    * If one RTPLAN has several BEAM-level RTDOSEs they are summed. If a PLAN sum exists, only that is used.
    * If there are several RTPLANs, each is treated as an independent phase (sequential boost).
    """
    plans: dict[str, tuple] = {}
    ct_pos = ""
    if files.get("CT"):
        ct_pos = str(getattr(pydicom.dcmread(files["CT"][0], stop_before_pixels=True,
                                             specific_tags=["PatientPosition"]),
                             "PatientPosition", "") or "").upper()
    for p in files.get("RTPLAN", []):
        rp = pydicom.dcmread(p, stop_before_pixels=True)
        if "BeamSequence" not in rp and "IonBeamSequence" not in rp:
            continue                                  # exclude brachy plans etc.
        n, rx = _plan_fractions(rp)
        plans[str(rp.SOPInstanceUID)] = (n, rx, str(getattr(rp, "RTPlanLabel", "")),
                                         *plan_technique(rp))

    groups: dict[str, list[tuple[DoseVolume, str]]] = {}
    skipped: list[str] = []
    for p in files.get("RTDOSE", []):
        try:
            vol, ds = load_rtdose(p)
        except ValueError as e:
            skipped.append(str(e).split(":")[0])
            continue
        ref = ds.get("ReferencedRTPlanSequence", [])
        uid = str(ref[0].ReferencedSOPInstanceUID) if len(ref) else "_unreferenced"
        groups.setdefault(uid, []).append((vol, str(getattr(ds, "DoseSummationType", "PLAN")).upper()))
    if not groups:
        raise FileNotFoundError("3D 선량 격자가 있는 EBRT RTDOSE를 찾지 못했습니다."
                                + (f" (건너뛴 사유: {'; '.join(sorted(set(skipped)))})" if skipped else ""))

    phases: list[EbrtPhase] = []
    for uid, items in groups.items():
        plan_like = [v for v, t in items if t in ("PLAN", "MULTI_PLAN", "FRACTION")]
        if plan_like:
            vol = plan_like[0]
        else:                                          # BEAM level -> sum
            vol = items[0][0]
            for other, _ in items[1:]:
                if other.array.shape != vol.array.shape or not np.allclose(other.origin, vol.origin):
                    raise ValueError("BEAM 단위 RTDOSE의 격자가 서로 달라 합산할 수 없습니다.")
                vol = DoseVolume(vol.array + other.array, vol.origin, vol.spacing)
        n, rx, label, tech, pos, nb = plans.get(uid, (None, None, "", "", "", 0))
        n = n or fractions_override
        if not n:
            raise ValueError(
                "EBRT 분할수를 알 수 없습니다. RTPLAN을 함께 넣거나 case.json의 "
                "ebrt.fractions를 지정하십시오.")
        phases.append(EbrtPhase(dose=vol, fractions=int(n), label=label, prescription_gy=rx,
                                technique=tech, position=pos or ct_pos, n_beams=nb))
    return EbrtPlan(phases=phases)


# ---------------------------------------------------------------------------
def ebrt_structure_metrics(
    plan: EbrtPlan,
    rtstruct_path: str,
    alpha_beta_of,
    spacing_mm: float = 2.5,
    roi_names: list[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Compute **EQD2-based** DVH metrics from the structures on the EBRT CT (no DIR).

    This is the EBRT term of the 'patient_dvh' summation method. The returned metric names are the same as on the BT side
    (D90_Gy, D98_Gy, D2cm3_Gy), and the unit is EQD2 [Gy].
    """
    frame = contour_frame(rtstruct_path, roi_names)
    rs = pydicom.dcmread(rtstruct_path)
    pts = [np.asarray(c.ContourData, float).reshape(-1, 3)
           for roi in rs.get("ROIContourSequence", [])
           for c in roi.get("ContourSequence", [])]
    grid = make_grid(np.vstack(pts), rotation=frame.rotation,
                     spacing_mm=spacing_mm, margin_mm=spacing_mm * 2)
    masks = build_masks(rtstruct_path, grid, roi_names)
    out: dict[str, dict[str, float]] = {}
    for name, mask in masks.items():
        idx = np.flatnonzero(mask.ravel())
        if len(idx) == 0:
            continue
        p = grid.points_at(idx)
        ab = float(alpha_beta_of(name))
        dvh = DVH(name, plan.eqd2_at(p, ab), grid.voxel_volume_cm3)
        phys = DVH(name, plan.physical_at(p), grid.voxel_volume_cm3)
        row = {"volume_cm3": dvh.volume_cm3, "alpha_beta": ab,
               "Dmean_Gy": dvh.mean, "physical_Dmean_Gy": phys.mean,
               "coverage": plan.phases[0].dose.covers(p)}
        if name in TARGET_NAMES:
            row["D90_Gy"], row["D98_Gy"] = dvh.D_percent(90), dvh.D_percent(98)
        else:
            row["D2cm3_Gy"] = dvh.D_cc(2.0)
            row["physical_D2cm3_Gy"] = phys.D_cc(2.0)
        out[name] = row
    return out
