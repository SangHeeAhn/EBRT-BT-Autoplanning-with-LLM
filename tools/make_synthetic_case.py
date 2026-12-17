#!/usr/bin/env python3
"""Generate a synthetic phantom case — DICOM for testing the whole pipeline without patient data.

What is created (all fictitious geometry, no identifying information)
    <out>/ebrt/        CT, RTSTRUCT, RTPLAN(25 fx), RTDOSE(45 Gy uniform + optional boost)
    <out>/bt/fx1, fx2  CT(with applicator), RTSTRUCT, brachy RTPLAN(uniform dwell time)
    <out>/case.json

EBRT and BT have different coordinate frames (known shift), and bladder size and rectum position differ,
mimicking a situation that needs deformable registration. The ground-truth shift is recorded in synthetic_truth of case.json.

    python tools/make_synthetic_case.py --out data/SYN001 --boost
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CT_UID = "1.2.840.10008.5.1.4.1.1.2"
RTDOSE_UID = "1.2.840.10008.5.1.4.1.1.481.2"
RTSTRUCT_UID = "1.2.840.10008.5.1.4.1.1.481.3"
RTPLAN_UID = "1.2.840.10008.5.1.4.1.1.481.5"
BRACHY_PLAN_UID = RTPLAN_UID

SPACING = np.array([3.0, 3.0, 3.0])          # (dx, dy, dz) mm


# ---------------------------------------------------------------------------
# Anatomy model (anatomical coordinates, mm). Ellipsoid: (center, radii) / cylinder: (center xy, radius, z range)
# ---------------------------------------------------------------------------
def anatomy(bladder_scale: float = 1.0, rectum_shift_y: float = 0.0) -> dict:
    return {
        "GTV":     ("ell", (0, 0, 0), (8, 7, 9)),
        "HR_CTV":  ("ell", (0, 0, 0), (18, 15, 20)),
        "IR_CTV":  ("ell", (0, 0, 0), (26, 22, 28)),
        "Bladder": ("ell", (0, -22 - 26 * bladder_scale, 5),
                    (36 * bladder_scale, 26 * bladder_scale, 28 * bladder_scale)),
        "Rectum":  ("cyl", (0, 36 + rectum_shift_y), 13, (-45, 45)),
        "Sigmoid": ("ell", (24, 14, 48), (16, 12, 14)),
    }


def inside(shape, X, Y, Z) -> np.ndarray:
    if shape[0] == "ell":
        (cx, cy, cz), (rx, ry, rz) = shape[1], shape[2]
        return ((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2 + ((Z - cz) / rz) ** 2 <= 1.0
    (cx, cy), r, (z0, z1) = shape[1], shape[2], shape[3]
    return ((X - cx) ** 2 + (Y - cy) ** 2 <= r ** 2) & (Z >= z0) & (Z <= z1)


def contour_at(shape, z: float, n: int = 48) -> np.ndarray | None:
    """Closed contour (N,2) of the cross-section at anatomical coordinate z. None if there is no cross-section."""
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    if shape[0] == "ell":
        (cx, cy, cz), (rx, ry, rz) = shape[1], shape[2]
        u = 1.0 - ((z - cz) / rz) ** 2
        if u <= 0.02:
            return None
        s = np.sqrt(u)
        return np.stack([cx + rx * s * np.cos(ang), cy + ry * s * np.sin(ang)], axis=1)
    (cx, cy), r, (z0, z1) = shape[1], shape[2], shape[3]
    if not (z0 <= z <= z1):
        return None
    return np.stack([cx + r * np.cos(ang), cy + r * np.sin(ang)], axis=1)


# Standard applicator (anatomical coordinates): tandem + left/right ovoids
def dwell_positions() -> dict[int, np.ndarray]:
    tandem = np.array([[0.0, 0.0, z] for z in np.arange(-20.0, 36.0, 5.0)])
    left = np.array([[-15.0, 0.0, z] for z in (-28.0, -23.0, -18.0)])
    right = np.array([[15.0, 0.0, z] for z in (-28.0, -23.0, -18.0)])
    return {1: tandem, 2: left, 3: right}


# ---------------------------------------------------------------------------
# DICOM writing
# ---------------------------------------------------------------------------
def _base(sop_class: str, modality: str, study_uid: str, patient_id: str) -> FileDataset:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = sop_class
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = sop_class
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = modality
    ds.PatientName = "SYNTHETIC^PHANTOM"
    ds.PatientID = patient_id
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = generate_uid()
    ds.StudyDate = "20260101"
    ds.Manufacturer = "ebrtbt synthetic"
    return ds


def _save(ds: FileDataset, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(str(path), enforce_file_format=True)


def grid_axes(shape_zyx, origin):
    nz, ny, nx = shape_zyx
    return (origin[0] + np.arange(nx) * SPACING[0],
            origin[1] + np.arange(ny) * SPACING[1],
            origin[2] + np.arange(nz) * SPACING[2])


def make_hu(shapes: dict, offset: np.ndarray, shape_zyx, origin, applicator: bool,
            couch: str = "posterior") -> np.ndarray:
    """HU on a grid in frame coordinates. offset = shift from anatomical to frame coordinates."""
    x, y, z = grid_axes(shape_zyx, origin)
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    Xa, Ya, Za = X - offset[0], Y - offset[1], Z - offset[2]      # anatomical coordinates
    hu = np.full(shape_zyx, -1000.0)
    body = (Xa / 165.0) ** 2 + (Ya / 105.0) ** 2 <= 1.0
    hu[body] = 0.0
    # Table: imaged on the back side (+y) when supine, on the belly side (-y) when prone
    cy = 114.0 if couch == "posterior" else -114.0
    hu[(np.abs(Ya - cy) <= 4.5) & (np.abs(Xa) <= 175.0)] = 350.0
    for sx in (-1, 1):                                           # pelvic bones (registration reference)
        bone = ((Xa - sx * 95) / 22.0) ** 2 + ((Ya - 10) / 45.0) ** 2 + (Za / 70.0) ** 2 <= 1.0
        hu[bone] = 700.0
    sac = (Xa / 35.0) ** 2 + ((Ya - 78) / 14.0) ** 2 + ((Za - 20) / 60.0) ** 2 <= 1.0
    hu[sac] = 600.0
    for name, val in (("IR_CTV", 45.0), ("HR_CTV", 60.0), ("Sigmoid", -60.0),
                      ("Rectum", -120.0), ("Bladder", 90.0)):
        hu[inside(shapes[name], Xa, Ya, Za)] = val
    if applicator:
        for pts in dwell_positions().values():
            for p in pts:
                hu[(Xa - p[0]) ** 2 + (Ya - p[1]) ** 2 + (Za - p[2]) ** 2 <= 3.0 ** 2] = 3000.0
    return hu


def write_ct(folder: Path, hu: np.ndarray, origin, for_uid: str, study: str, pid: str,
             position: str = "HFS") -> None:
    """If position is HFP/FFP, write rows/columns running toward patient -x / -y, as a real scanner does."""
    series = generate_uid()
    prone = position.endswith("P")
    for k in range(hu.shape[0]):
        ds = _base(CT_UID, "CT", study, pid)
        ds.SeriesInstanceUID = series
        ds.FrameOfReferenceUID = for_uid
        ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
        ds.InstanceNumber = k + 1
        ds.PatientPosition = position
        z = float(origin[2] + k * SPACING[2])
        if prone:
            ds.ImagePositionPatient = [float(origin[0] + (hu.shape[2] - 1) * SPACING[0]),
                                       float(origin[1] + (hu.shape[1] - 1) * SPACING[1]), z]
            ds.ImageOrientationPatient = [-1, 0, 0, 0, -1, 0]
        else:
            ds.ImagePositionPatient = [float(origin[0]), float(origin[1]), z]
            ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.PixelSpacing = [float(SPACING[1]), float(SPACING[0])]
        ds.SliceThickness = float(SPACING[2])
        ds.Rows, ds.Columns = hu.shape[1], hu.shape[2]
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
        ds.PixelRepresentation = 1
        ds.RescaleIntercept, ds.RescaleSlope = 0, 1
        ds.PixelData = (hu[k][::-1, ::-1] if prone else hu[k]).astype("<i2").tobytes()
        _save(ds, folder / f"CT_{k + 1:03d}.dcm")


def write_rtstruct(path: Path, shapes: dict, offset, z_values, for_uid, study, pid) -> None:
    ds = _base(RTSTRUCT_UID, "RTSTRUCT", study, pid)
    ds.StructureSetLabel = "SYN"
    ref = Dataset()
    ref.FrameOfReferenceUID = for_uid
    ds.ReferencedFrameOfReferenceSequence = Sequence([ref])
    rois, cons = [], []
    for num, (name, shape) in enumerate(shapes.items(), start=1):
        r = Dataset()
        r.ROINumber, r.ROIName = num, name
        r.ReferencedFrameOfReferenceUID = for_uid
        r.ROIGenerationAlgorithm = "MANUAL"
        rois.append(r)
        items = []
        for z in z_values:
            xy = contour_at(shape, z - offset[2])
            if xy is None:
                continue
            c = Dataset()
            c.ContourGeometricType = "CLOSED_PLANAR"
            c.NumberOfContourPoints = len(xy)
            pts = np.column_stack([xy[:, 0] + offset[0], xy[:, 1] + offset[1],
                                   np.full(len(xy), z)])
            c.ContourData = [float(round(v, 3)) for v in pts.ravel()]
            items.append(c)
        rc = Dataset()
        rc.ReferencedROINumber = num
        rc.ContourSequence = Sequence(items)
        cons.append(rc)
    ds.StructureSetROISequence = Sequence(rois)
    ds.ROIContourSequence = Sequence(cons)
    _save(ds, path)


def write_brachy_plan(path: Path, offset, times: dict[int, np.ndarray], n_fx: int,
                      rx_gy: float, for_uid, study, pid) -> None:
    ds = _base(BRACHY_PLAN_UID, "RTPLAN", study, pid)
    ds.RTPlanLabel = "SYN_BT"
    ds.FrameOfReferenceUID = for_uid
    ds.BrachyTreatmentTechnique = "INTRACAVITARY"
    ds.BrachyTreatmentType = "HDR"
    src = Dataset()
    src.SourceNumber = 1
    src.SourceType = "LINE"
    src.SourceIsotopeName = "Ir-192"
    src.SourceIsotopeHalfLife = 73.83
    src.ReferenceAirKermaRate = 40000.0
    src.SourceStrengthReferenceDate = "20260101"
    src.SourceStrengthReferenceTime = "120000"
    ds.SourceSequence = Sequence([src])
    channels = []
    for ch_num, pts in dwell_positions().items():
        t = np.asarray(times[ch_num], dtype=float)
        total = float(t.sum())
        cum = np.concatenate([[0.0], np.cumsum(t)])
        cps = []
        for k, p in enumerate(pts):
            for w in (cum[k], cum[k + 1]):
                cp = Dataset()
                cp.ControlPointIndex = len(cps)
                cp.ControlPoint3DPosition = [float(v) for v in (p + offset)]
                cp.CumulativeTimeWeight = float(w)
                cp.ControlPointRelativePosition = float(k * 5.0)
                cps.append(cp)
        ch = Dataset()
        ch.ChannelNumber = ch_num
        ch.ChannelTotalTime = total
        ch.FinalCumulativeTimeWeight = total
        ch.NumberOfControlPoints = len(cps)
        ch.ReferencedSourceNumber = 1
        ch.SourceMovementType = "STEPWISE"
        ch.BrachyControlPointSequence = Sequence(cps)
        channels.append(ch)
    setup = Dataset()
    setup.ApplicationSetupNumber = 1
    setup.ApplicationSetupType = "TANDEM_OVOID"
    setup.ChannelSequence = Sequence(channels)
    ds.ApplicationSetupSequence = Sequence([setup])
    rb = Dataset()
    rb.ReferencedBrachyApplicationSetupNumber = 1
    rb.BrachyApplicationSetupDose = float(rx_gy)
    fg = Dataset()
    fg.FractionGroupNumber = 1
    fg.NumberOfFractionsPlanned = int(n_fx)
    fg.NumberOfBrachyApplicationSetups = 1
    fg.ReferencedBrachyApplicationSetupSequence = Sequence([rb])
    ds.FractionGroupSequence = Sequence([fg])
    ds.ApprovalStatus = "UNAPPROVED"
    _save(ds, path)


def write_ebrt_plan_and_dose(folder: Path, dose: np.ndarray, origin, n_fx: int,
                             for_uid, study, pid, technique: str = "VMAT",
                             position: str = "HFS") -> None:
    rp = _base(RTPLAN_UID, "RTPLAN", study, pid)
    rp.RTPlanLabel = "SYN_EBRT"
    rp.FrameOfReferenceUID = for_uid
    beams = []
    angles = [181.0, 179.0] if technique == "VMAT" else [0.0, 90.0, 180.0, 270.0]
    for i, ang in enumerate(angles, start=1):
        beam = Dataset()
        beam.BeamNumber, beam.BeamName = i, f"{technique}{i}"
        beam.TreatmentDeliveryType = "TREATMENT"
        beam.BeamType = "DYNAMIC" if technique == "VMAT" else "STATIC"
        cps = []
        for j in range(2):
            cp = Dataset()
            cp.ControlPointIndex = j
            cp.GantryAngle = ang
            if j == 0:
                cp.GantryRotationDirection = ("CW" if i % 2 else "CC") if technique == "VMAT" else "NONE"
            cp.CumulativeMetersetWeight = float(j)
            cps.append(cp)
        beam.ControlPointSequence = Sequence(cps)
        beam.NumberOfControlPoints = 2
        beams.append(beam)
    rp.BeamSequence = Sequence(beams)
    setup = Dataset()
    setup.PatientSetupNumber, setup.PatientPosition = 1, position
    rp.PatientSetupSequence = Sequence([setup])
    fg = Dataset()
    fg.FractionGroupNumber = 1
    fg.NumberOfFractionsPlanned = int(n_fx)
    rp.FractionGroupSequence = Sequence([fg])
    _save(rp, folder / "RP_ebrt.dcm")

    rd = _base(RTDOSE_UID, "RTDOSE", study, pid)
    rd.FrameOfReferenceUID = for_uid
    ref = Dataset()
    ref.ReferencedSOPClassUID = RTPLAN_UID
    ref.ReferencedSOPInstanceUID = rp.SOPInstanceUID
    rd.ReferencedRTPlanSequence = Sequence([ref])
    rd.DoseUnits, rd.DoseType, rd.DoseSummationType = "GY", "PHYSICAL", "PLAN"
    scale = float(dose.max()) / 60000.0
    rd.DoseGridScaling = scale
    rd.NumberOfFrames = dose.shape[0]
    rd.GridFrameOffsetVector = [float(k * SPACING[2]) for k in range(dose.shape[0])]
    rd.FrameIncrementPointer = pydicom.tag.Tag(0x3004, 0x000C)
    prone = position.endswith("P")
    if prone:
        rd.ImagePositionPatient = [float(origin[0] + (dose.shape[2] - 1) * SPACING[0]),
                                   float(origin[1] + (dose.shape[1] - 1) * SPACING[1]),
                                   float(origin[2])]
        rd.ImageOrientationPatient = [-1, 0, 0, 0, -1, 0]
        dose = dose[:, ::-1, ::-1]
    else:
        rd.ImagePositionPatient = [float(v) for v in origin]
        rd.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    rd.PixelSpacing = [float(SPACING[1]), float(SPACING[0])]
    rd.Rows, rd.Columns = dose.shape[1], dose.shape[2]
    rd.SamplesPerPixel = 1
    rd.PhotometricInterpretation = "MONOCHROME2"
    rd.BitsAllocated, rd.BitsStored, rd.HighBit = 32, 32, 31
    rd.PixelRepresentation = 0
    rd.PixelData = np.round(dose / scale).astype("<u4").tobytes()
    _save(rd, folder / "RD_ebrt.dcm")


# ---------------------------------------------------------------------------
def make_case(out: str | Path, boost: bool = True, n_bt_fractions: int = 2,
              planned_fractions: int = 5, ebrt_shift=(12.0, -8.0, 30.0),
              bt_time_s: float | None = None, quiet: bool = False,
              technique: str = "VMAT", prone: bool = False) -> Path:
    """technique = "VMAT" | "3D-CRT". If prone=True, the EBRT CT is made in the prone position (HFP):
    the image orientation is flipped, the table is imaged on the belly side, the bladder is fuller and the rectum is pushed further."""
    out = Path(out)
    pid = "SYN" + out.name[-3:].upper()
    study = generate_uid()
    truth = {"ebrt_shift_mm": list(ebrt_shift), "bt_shifts_mm": {}}

    # --- EBRT: bladder fuller and rectum 5 mm posterior, no applicator -----------------
    e_pos = "HFP" if prone else "HFS"
    e_shapes = anatomy(bladder_scale=1.3, rectum_shift_y=8.0) if prone \
        else anatomy(bladder_scale=1.2, rectum_shift_y=5.0)
    e_off = np.asarray(ebrt_shift, dtype=float)
    e_shape = (64, 84, 124)                                    # (nz, ny, nx)
    e_origin = e_off + np.array([-184.5, -124.5, -94.5])
    e_for = generate_uid()
    hu = make_hu(e_shapes, e_off, e_shape, e_origin, applicator=False,
                 couch="anterior" if prone else "posterior")
    write_ct(out / "ebrt", hu, e_origin, e_for, study, pid, position=e_pos)
    x, y, z = grid_axes(e_shape, e_origin)
    write_rtstruct(out / "ebrt" / "RS_ebrt.dcm",
                   {k: v for k, v in e_shapes.items() if k in ("Bladder", "Rectum", "Sigmoid")},
                   e_off, z, e_for, study, pid)
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    Xa, Ya, Za = X - e_off[0], Y - e_off[1], Z - e_off[2]
    r = np.sqrt((Xa / 110.0) ** 2 + (Ya / 85.0) ** 2 + (Za / 85.0) ** 2)
    dose = 45.0 / (1.0 + np.exp((r - 1.0) * 14.0))             # pelvis 45 Gy, falling off at the edge
    if boost:                                                  # SIB boost toward the rectum and sigmoid
        d2 = (Xa - 28) ** 2 + (Ya - 30) ** 2 + (Za - 25) ** 2
        dose = dose + 12.5 * np.exp(-d2 / (2 * 16.0 ** 2))
    dose[hu < -500] = 0.0
    write_ebrt_plan_and_dose(out / "ebrt", dose, e_origin, 25, e_for, study, pid,
                             technique=technique, position=e_pos)

    # --- BT fraction ---------------------------------------------------------
    from brachyplan.optim.pipeline import build_kernels, load_context
    variants = [(1.0, 0.0, (0.0, 0.0, 0.0)), (0.85, -3.0, (3.0, -2.0, 6.0)),
                (1.1, 2.0, (-2.0, 3.0, -3.0)), (0.95, 0.0, (1.0, 1.0, 2.0)),
                (1.0, -2.0, (0.0, -1.0, 4.0))]
    for i in range(n_bt_fractions):
        scale, rshift, off = variants[i % len(variants)]
        off = np.asarray(off, dtype=float)
        shapes = anatomy(scale, rshift)
        folder = out / "bt" / f"fx{i + 1}"
        b_shape = (56, 84, 124)
        b_origin = off + np.array([-184.5, -124.5, -82.5])
        b_for = generate_uid()
        write_ct(folder, make_hu(shapes, off, b_shape, b_origin, applicator=True),
                 b_origin, b_for, study, pid)
        _, _, bz = grid_axes(b_shape, b_origin)
        write_rtstruct(folder / "RS_bt.dcm", shapes, off, bz, b_for, study, pid)
        times = {ch: np.full(len(p), 10.0) for ch, p in dwell_positions().items()}
        plan_path = folder / "RP_bt.dcm"
        write_brachy_plan(plan_path, off, times, planned_fractions, 5.5, b_for, study, pid)
        if bt_time_s is None:
            # scale the uniform dwell times so that HR-CTV D90 = 5.5 Gy (a deliberately non-optimal initial plan)
            ctx = load_context(str(folder), spacing_mm=2.5)
            build_kernels(ctx, ["HR_CTV"])
            d90 = ctx.evaluate(ctx.clinical_t)["HR_CTV"]["D90_Gy"]
            times = {ch: t * (5.5 / d90) for ch, t in times.items()}
        else:
            times = {ch: np.full(len(p), float(bt_time_s)) for ch, p in dwell_positions().items()}
        write_brachy_plan(plan_path, off, times, planned_fractions, 5.5, b_for, study, pid)
        truth["bt_shifts_mm"][f"fx{i + 1}"] = list(off)

    meta = {
        "description": "합성 팬텀 (tools/make_synthetic_case.py). 환자 데이터 아님.",
        "bt_planned_fractions": planned_fractions,
        "ebrt": {"dose_gy": 45.0, "fractions": 25},
        "clinical_context": "FIGO IIB, 초기 종양 4 cm, EBRT 후 잔존 종양 작음. 직장 쪽 SIB boost 병행.",
        "synthetic_truth": truth,
    }
    (out / "case.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    if not quiet:
        print(f"합성 케이스 생성: {out}  (EBRT {'boost 포함' if boost else '균일'}, BT {n_bt_fractions} fx)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/SYN001")
    ap.add_argument("--boost", action="store_true", help="직장 쪽 EBRT boost 추가")
    ap.add_argument("--fractions", type=int, default=2, help="만들 BT fraction 수")
    ap.add_argument("--planned", type=int, default=5, help="계획 BT fraction 수")
    ap.add_argument("--technique", default="VMAT", choices=["VMAT", "3D-CRT"])
    ap.add_argument("--prone", action="store_true", help="EBRT CT를 엎드린 자세(HFP)로")
    a = ap.parse_args()
    make_case(a.out, boost=a.boost, n_bt_fractions=a.fractions, planned_fractions=a.planned,
              technique=a.technique, prone=a.prone)
