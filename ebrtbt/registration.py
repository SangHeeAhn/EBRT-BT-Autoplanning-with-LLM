"""CT-CT registration (SimpleITK) — rigid + B-spline deformable registration, plus independent validation metrics.

Direction: fixed = BT CT, moving = EBRT CT (or an earlier BT CT). The resulting transform maps points in
fixed coordinates to moving coordinates. Dwell times are optimized on the BT CT, so bringing the EBRT dose
onto the BT CT is the right direction.

Method (config registration.mode)
  intensity : based on CT intensity (Mattes MI)
  structure : aligns mask images of the common structures (bladder, rectum, etc.) (contour-based).
              More stable between EBRT and BT, where applicator and filling differences are large.
  rigid     : rigid only, no deformation
  auto      : structure if there are 2 or more common guide structures, otherwise intensity

Posture (config registration.rigid_metric = auto | soft | bone)
  3D-CRT is sometimes imaged prone (belly board) while BT is imaged supine.
  DICOM patient coordinates are patient-based (LPS), so the image need not be rotated by 180 degrees, but
    * soft tissue (bowel, bladder, abdominal wall) shifts considerably along gravity and the pelvic tilt changes, and
    * the couch and belly board appear on the opposite side of the patient.
  So when the posture differs (auto), the rigid stage is aligned **on bone only**: everything outside the body (couch) is erased,
  the correlation coefficient of the bone-intensity image is used as the metric, and the pelvic tilt (pitch) is started from several
  initial values and the best one is chosen. Without common structures, intensity-based deformable registration is not done (rigid only).

Validation: DSC/HD95 of holdout structures not used in the registration are reported separately. The DSC of the
structures used in the registration does not by itself validate it.

Without SimpleITK only this module is unusable. The rest (accumulation, guard, agent) still works.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pydicom
from scipy.ndimage import (binary_dilation, binary_erosion, binary_opening,
                           distance_transform_edt, gaussian_filter, label, map_coordinates)

from brachyplan.dose.kernel import DoseGrid
from brachyplan.io.struct_to_mask import build_masks

from .mapping import DisplacementFieldMapping, RigidMapping

ALGO_VERSION = 3          # bump when the registration method changes (cache invalidation)

try:
    import SimpleITK as sitk
    HAVE_SITK = True
except ImportError:  # pragma: no cover
    sitk = None
    HAVE_SITK = False


@dataclass
class RegistrationResult:
    mapping: DisplacementFieldMapping
    rigid: RigidMapping
    mode: str
    qa: dict = field(default_factory=dict)
    elapsed_s: float = 0.0

    def summary_lines(self) -> list[str]:
        lines = [f"정합 방식 {self.mode}, {self.elapsed_s:.1f}s — {self.mapping.describe()}"]
        po = self.qa.get("posture") or {}
        if po:
            lines.append(f"  자세: BT {po.get('fixed') or '?'} / 상대 {po.get('moving') or '?'}"
                         + (" — 자세가 달라 뼈 기준 rigid 사용" if po.get("differs") else "")
                         + f", rigid metric = {self.qa.get('rigid_metric')}")
        ro = self.qa.get("rigid") or {}
        if ro:
            lines.append("  rigid 회전 (x, y, z) = (%.1f, %.1f, %.1f) deg, 뼈 DSC %s" % (
                *ro.get("rotation_deg", (0, 0, 0)),
                "-" if ro.get("bone_dsc") is None else f"{ro['bone_dsc']:.2f}"))
        for w in self.qa.get("warnings") or []:
            lines.append(f"  [주의] {w}")
        j = self.qa.get("jacobian", {})
        if j:
            lines.append(f"  야코비 행렬식 최소 {j['min']:.2f}, 접힘(≤0) {j['folding_pct']:.2f}%")
        for name, r in (self.qa.get("structures") or {}).items():
            tag = "검증(holdout)" if r["role"] == "holdout" else "정합에 사용"
            lines.append(f"  {name:<9}{tag:<12} DSC {r['dsc_rigid']:.2f} -> {r['dsc']:.2f}, "
                         f"HD95 {r['hd95_rigid_mm']:.1f} -> {r['hd95_mm']:.1f} mm")
        return lines


# ---------------------------------------------------------------------------
def read_ct(paths: list[str]):
    """CT series -> sitk.Image (HU, float32). Read sorted by ascending z."""
    if not HAVE_SITK:
        raise RuntimeError("SimpleITK가 설치되어 있지 않습니다 (pip install SimpleITK).")
    if not paths:
        raise FileNotFoundError("CT 파일이 없습니다.")
    keyed = []
    for p in paths:
        ds = pydicom.dcmread(p, stop_before_pixels=True,
                             specific_tags=["ImagePositionPatient"])
        keyed.append((float(ds.ImagePositionPatient[2]), p))
    keyed.sort()
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames([p for _, p in keyed])
    return sitk.Cast(reader.Execute(), sitk.sitkFloat32)


def patient_position(paths: list[str]) -> str:
    """PatientPosition of the CT (HFS, HFP, ...). '' if absent."""
    if not paths:
        return ""
    ds = pydicom.dcmread(paths[0], stop_before_pixels=True, specific_tags=["PatientPosition"])
    return str(getattr(ds, "PatientPosition", "") or "").upper()


def is_prone(position: str) -> bool:
    return len(position) == 3 and position.upper().endswith("P")


def _resample_to_grid(img, origin, spacing, size, default=-1000.0, interp=None):
    ref = sitk.Image([int(s) for s in size], sitk.sitkFloat32)
    ref.SetOrigin([float(v) for v in origin])
    ref.SetSpacing([float(v) for v in spacing])
    return sitk.Resample(img, ref, sitk.Transform(), interp or sitk.sitkLinear,
                         default, sitk.sitkFloat32)


def _work_grid(img, spacing_mm: float, lo=None, hi=None):
    """Working grid (axis-aligned, isotropic). If lo/hi are given, crop to that box."""
    n = [v - 1 for v in img.GetSize()]                 # includes the direction matrix (prone has x and y flipped)
    corners = np.array([img.TransformIndexToPhysicalPoint((i, j, k))
                        for i in (0, n[0]) for j in (0, n[1]) for k in (0, n[2])])
    a, b = corners.min(axis=0), corners.max(axis=0)
    if lo is not None:
        a, b = np.maximum(a, lo), np.minimum(b, hi)
    size = np.maximum(np.ceil((b - a) / spacing_mm).astype(int) + 1, 4)
    return a, np.full(3, float(spacing_mm)), size


def _grid_of(img) -> DoseGrid:
    sx, sy, sz = img.GetSize()
    return DoseGrid(origin=np.array(img.GetOrigin()), spacing=np.array(img.GetSpacing()),
                    shape=(sz, sy, sx))


def _masks_on(img, rtstruct_path: str | None, names: list[str]) -> dict[str, np.ndarray]:
    if not rtstruct_path or not names:
        return {}
    return build_masks(rtstruct_path, _grid_of(img), names)


def _structure_image(masks: dict[str, np.ndarray], names: list[str], like,
                     bone: np.ndarray | None = None):
    """Image with a different intensity per structure, then smoothed (for MeanSquares registration).

    Bone (CT threshold) is added as one channel. Aligning structures alone drags the regions between them
    without any basis, so the immobile bone acts as an anchor for the deformation.
    """
    arr = np.zeros(like.GetSize()[::-1], dtype=np.float32)
    for level, name in enumerate(names, start=1):
        arr += level * gaussian_filter(masks[name].astype(np.float32), sigma=1.0)
    if bone is not None:
        arr += (len(names) + 1) * gaussian_filter(bone.astype(np.float32), sigma=1.0)
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(like)
    return out


def _body_mask(hu: np.ndarray) -> np.ndarray:
    """Body mask (largest connected component). Removes the couch and belly board."""
    m = binary_opening(hu > -300, iterations=2)
    lab, n = label(m)
    if n == 0:
        return np.ones_like(m)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return binary_dilation(lab == int(np.argmax(sizes)), iterations=1)


def _bone_image(hu: np.ndarray, like, metal_hu: float, strip_couch: bool):
    """Bone-intensity image (only the 150-1000 HU range is kept) and bone mask."""
    bone = (hu > 150) & (hu < metal_hu)
    if strip_couch:
        bone &= _body_mask(hu)
    bone &= ~binary_dilation(hu >= metal_hu, iterations=2)      # exclude streaks around the applicator
    arr = np.where(bone, np.clip(hu, 150, 1000) - 150.0, 0.0).astype(np.float32)
    img = sitk.GetImageFromArray(gaussian_filter(arr, 0.7))
    img.CopyInformation(like)
    return img, bone


def _as_euler(tx):
    """Extract the Euler3D from the generic Transform (or Composite) returned by Execute()."""
    try:
        return sitk.Euler3DTransform(tx)
    except RuntimeError:
        comp = sitk.CompositeTransform(tx)
        comp.FlattenTransform()
        return sitk.Euler3DTransform(comp.GetNthTransform(0))


def _demons_field(img_f, img_m, rigid_tx, cfg_reg: dict) -> np.ndarray:
    """Displacement u [mm], (nz, ny, nx, 3), obtained with diffeomorphic demons (Vercauteren 2009).

    The rigidly moved moving image is aligned on the fixed grid: warped(p) = moving_rigid(p + u(p)).
    The displacement field is smoothed with a Gaussian every iteration and updated through the exponential map, so the result is smooth and does not fold
    (B-spline + MeanSquares stretched the space between structures without constraint and distorted the image).
    It starts at a coarse resolution and solves at successively finer ones.
    """
    m_rigid = sitk.Resample(img_m, img_f, rigid_tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    sigma_mm = float(cfg_reg.get("demons_sigma_mm", 6.0))
    iters = list(cfg_reg.get("demons_iterations") or [80, 50, 25])
    field = None
    for shrink, n_it in zip((4, 2, 1)[-len(iters):], iters):
        if shrink > 1:
            sm = [0.5 * shrink * s for s in img_f.GetSpacing()]
            f = sitk.Shrink(sitk.SmoothingRecursiveGaussian(img_f, sm), [shrink] * 3)
            m = sitk.Shrink(sitk.SmoothingRecursiveGaussian(m_rigid, sm), [shrink] * 3)
        else:
            f, m = img_f, m_rigid
        d = sitk.DiffeomorphicDemonsRegistrationFilter()
        d.SetNumberOfIterations(int(n_it))
        d.SetSmoothDisplacementField(True)
        d.SetStandardDeviations(max(sigma_mm / f.GetSpacing()[0], 1.0))      # in voxel units
        d.SetMaximumUpdateStepLength(2.0)
        if field is None:
            field = d.Execute(f, m)
        else:
            init = sitk.Resample(field, f, sitk.Transform(), sitk.sitkLinear, 0.0, field.GetPixelID())
            field = d.Execute(f, m, init)
    if field.GetSize() != img_f.GetSize():
        field = sitk.Resample(field, img_f, sitk.Transform(), sitk.sitkLinear, 0.0, field.GetPixelID())
    return sitk.GetArrayFromImage(field).astype(np.float64)


def _rigid_matrix(tx) -> np.ndarray:
    A = np.array(tx.GetMatrix()).reshape(3, 3)
    c = np.array(tx.GetCenter())
    t = np.array(tx.GetTranslation())
    m = np.eye(4)
    m[:3, :3] = A
    m[:3, 3] = c + t - A @ c
    return m


# ---------------------------------------------------------------------------
def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return float(2.0 * np.logical_and(a, b).sum() / s) if s else float("nan")


def hd95(a: np.ndarray, b: np.ndarray, spacing_zyx) -> float:
    """Symmetric 95th-percentile surface distance [mm]."""
    if not a.any() or not b.any():
        return float("nan")
    sa = a & ~binary_erosion(a)
    sb = b & ~binary_erosion(b)
    da = distance_transform_edt(~sb, sampling=spacing_zyx)[sa]
    db = distance_transform_edt(~sa, sampling=spacing_zyx)[sb]
    return float(np.percentile(np.concatenate([da, db]), 95))


def _warp_mask(mask_moving: np.ndarray, moving_img, fixed_img, mapping) -> np.ndarray:
    """Bring the moving mask onto the fixed grid (pull-back)."""
    g = _grid_of(fixed_img)
    q = mapping.map_points(g.points())
    idx = (q - np.array(moving_img.GetOrigin())) / np.array(moving_img.GetSpacing())
    v = map_coordinates(mask_moving.astype(np.float32),
                        np.stack([idx[:, 2], idx[:, 1], idx[:, 0]]), order=1, cval=0.0)
    return (v >= 0.5).reshape(g.shape)


# ---------------------------------------------------------------------------
def register_ct(
    fixed_paths: list[str],
    moving_paths: list[str],
    cfg_reg: dict,
    fixed_rtstruct: str | None = None,
    moving_rtstruct: str | None = None,
    roi_points_mm: np.ndarray | None = None,
    log=print,
) -> RegistrationResult:
    """Register moving (EBRT CT) to fixed (BT CT)."""
    if not HAVE_SITK:
        raise RuntimeError("SimpleITK가 설치되어 있지 않습니다 (pip install SimpleITK).")
    return register_images(
        read_ct(fixed_paths), read_ct(moving_paths), cfg_reg, fixed_rtstruct, moving_rtstruct,
        roi_points_mm, patient_position(fixed_paths), patient_position(moving_paths), log)


def register_images(
    fixed_full, moving_full, cfg_reg: dict,
    fixed_rtstruct: str | None = None,
    moving_rtstruct: str | None = None,
    roi_points_mm: np.ndarray | None = None,
    fixed_position: str = "", moving_position: str = "",
    log=print,
) -> RegistrationResult:
    started = time.time()
    sp = float(cfg_reg.get("work_spacing_mm", 3.0))
    margin = float(cfg_reg.get("roi_margin_mm", 40.0))
    guide_cfg = list(cfg_reg.get("guide_structures") or [])
    holdout_cfg = list(cfg_reg.get("holdout_structures") or [])
    metal_hu = float(cfg_reg.get("metal_hu", 2000))

    posture_differs = bool(fixed_position and moving_position
                           and is_prone(fixed_position) != is_prone(moving_position))
    rigid_metric = str(cfg_reg.get("rigid_metric", "auto"))
    if rigid_metric == "auto":
        rigid_metric = "bone" if posture_differs else "soft"
    if rigid_metric == "bone":                      # widen so that enough of the pelvic bone is included
        margin = max(margin, float(cfg_reg.get("bone_roi_margin_mm", 80.0)))
    warnings: list[str] = []

    lo = hi = None
    if roi_points_mm is not None and len(roi_points_mm):
        lo = np.min(roi_points_mm, axis=0) - margin
        hi = np.max(roi_points_mm, axis=0) + margin
    fo, fs, fsize = _work_grid(fixed_full, sp, lo, hi)
    fixed = _resample_to_grid(fixed_full, fo, fs, fsize)
    mo, ms, msize = _work_grid(moving_full, sp)
    moving = _resample_to_grid(moving_full, mo, ms, msize)

    # --- Structure masks (working grid) ------------------------------------------
    wanted = sorted(set(guide_cfg) | set(holdout_cfg))
    f_masks = _masks_on(fixed, fixed_rtstruct, wanted)
    m_masks = _masks_on(moving, moving_rtstruct, wanted)
    common = [n for n in wanted if n in f_masks and n in m_masks
              and f_masks[n].any() and m_masks[n].any()]
    guide = [n for n in common if n in guide_cfg and n not in holdout_cfg]
    holdout = [n for n in common if n in holdout_cfg]

    mode = str(cfg_reg.get("mode", "auto"))
    if mode == "auto":
        mode = "structure" if len(guide) >= 2 else "intensity"
    if mode == "structure" and not guide:
        log("  [정합] 공통 guide 구조물이 없어 intensity 방식으로 바꿉니다.")
        mode = "intensity"
    if mode == "intensity" and posture_differs and not cfg_reg.get("prone_intensity_dir", False):
        warnings.append("자세가 다른데 공통 구조물이 없어 변형정합을 하지 않았습니다 (뼈 기준 rigid만). "
                        "EBRT RTSTRUCT에 방광·직장을 그리면 구조물 기반 변형정합을 씁니다.")
        mode = "rigid"

    # --- Intensity preprocessing: exclude metal (applicator) from the metric, clip to the soft-tissue range ----
    f_arr = sitk.GetArrayFromImage(fixed)
    m_arr = sitk.GetArrayFromImage(moving)
    metal = binary_dilation(f_arr > metal_hu, iterations=2)
    f_mask_img = sitk.GetImageFromArray((~metal).astype(np.uint8))
    f_mask_img.CopyInformation(fixed)
    fixed_c = sitk.Clamp(fixed, sitk.sitkFloat32, -200.0, 400.0)
    moving_c = sitk.Clamp(moving, sitk.sitkFloat32, -200.0, 400.0)
    f_bone_img, f_bone = _bone_image(f_arr, fixed, metal_hu, strip_couch=True)
    m_bone_img, m_bone = _bone_image(m_arr, moving, metal_hu, strip_couch=True)

    # --- Initial translation: centroid of common structures, else bone centroid (same z range), else image center ----
    def centroid(masks, img, names):
        g = _grid_of(img)
        pts = [g.points_at(np.flatnonzero(masks[n].ravel())) for n in names]
        return np.vstack(pts).mean(axis=0)

    def mask_centroid(mask, img):
        return _grid_of(img).points_at(np.flatnonzero(mask.ravel())).mean(axis=0)

    z_candidates = [0.0]
    if common:
        cf, cm = centroid(f_masks, fixed, common), centroid(m_masks, moving, common)
    elif f_bone.sum() > 200 and m_bone.sum() > 200:
        cf, cm = mask_centroid(f_bone, fixed), mask_centroid(m_bone, moving)
        # moving is the whole CT, so the z of the bone centroid is unreliable -> start z from several values
        half = 0.5 * (msize[2] - fsize[2]) * sp
        if half > 30:
            z_candidates = [float(v) for v in np.arange(-half, half + 1, 30.0)]
            cm = cm.copy()
            cm[2] = mo[2] + 0.5 * (msize[2] - 1) * sp
    else:
        cf = np.array(fixed.TransformContinuousIndexToPhysicalPoint(
            [(v - 1) / 2.0 for v in fixed.GetSize()]))
        cm = np.array(moving.TransformContinuousIndexToPhysicalPoint(
            [(v - 1) / 2.0 for v in moving.GetSize()]))

    def make_init(pitch_deg: float, dz: float):
        tx = sitk.Euler3DTransform()
        tx.SetCenter([float(v) for v in cf])
        tx.SetRotation(float(np.deg2rad(pitch_deg)), 0.0, 0.0)
        t = cm - cf
        tx.SetTranslation([float(t[0]), float(t[1]), float(t[2] + dz)])
        return tx

    # --- 1) rigid --------------------------------------------------------------
    R = sitk.ImageRegistrationMethod()
    if rigid_metric == "bone":
        R.SetMetricAsCorrelation()
        near = binary_dilation(f_bone, iterations=4) & ~metal
        bm = sitk.GetImageFromArray(near.astype(np.uint8))
        bm.CopyInformation(fixed)
        R.SetMetricFixedMask(bm)
        img_rf, img_rm = f_bone_img, m_bone_img
        pitches = [float(v) for v in cfg_reg.get("pitch_starts_deg", [0, -12, 12, -24, 24])]
    else:
        R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=48)
        R.SetMetricSamplingStrategy(R.RANDOM)
        R.SetMetricSamplingPercentage(0.25, 1)
        R.SetMetricFixedMask(f_mask_img)
        img_rf, img_rm = fixed_c, moving_c
        pitches = [0.0]
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(
        learningRate=2.0, minStep=1e-3,
        numberOfIterations=int(cfg_reg.get("rigid_iterations", 200)),
        gradientMagnitudeTolerance=1e-6)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([4, 2, 1])
    R.SetSmoothingSigmasPerLevel([2.0, 1.0, 0.0])

    starts = [(p, dz) for p in pitches for dz in z_candidates]
    if len(starts) > 1:                             # shortlist with a cheap evaluation, then optimize only the top 3
        scored = []
        for p, dz in starts:
            R.SetInitialTransform(make_init(p, dz), inPlace=False)
            try:
                scored.append((R.MetricEvaluate(img_rf, img_rm), p, dz))
            except RuntimeError:
                pass
        scored.sort()
        starts = [(p, dz) for _, p, dz in scored[:3]] or [(0.0, 0.0)]
    best = None
    for p, dz in starts:
        init = make_init(p, dz)
        R.SetInitialTransform(init, inPlace=False)
        try:
            tx = R.Execute(img_rf, img_rm)
            val = R.GetMetricValue()
        except RuntimeError as e:                   # insufficient overlap, etc.
            log(f"  [정합] rigid 시작점 (pitch {p:.0f} deg, dz {dz:.0f} mm) 실패: {str(e)[:80]}")
            continue
        if best is None or val < best[0]:
            best = (val, tx, p, dz)
    if best is None:
        log("  [정합] rigid 최적화 실패 — 초기 이동만 사용합니다.")
        warnings.append("rigid 최적화가 실패해 초기 이동만 썼습니다.")
        rigid_tx = make_init(0.0, 0.0)
    else:
        rigid_tx = best[1]
    rigid_tx = _as_euler(rigid_tx)
    rigid = RigidMapping(_rigid_matrix(rigid_tx))
    rot = [float(np.rad2deg(v)) for v in (rigid_tx.GetAngleX(), rigid_tx.GetAngleY(),
                                          rigid_tx.GetAngleZ())]
    bone_dsc = None
    if f_bone.sum() > 200 and m_bone.sum() > 200:
        bone_dsc = round(dice(f_bone, _warp_mask(m_bone, moving, fixed, rigid) & ~metal), 3)
        if bone_dsc < float(cfg_reg.get("bone_dsc_warn", 0.5)):
            warnings.append(f"rigid 후 뼈 겹침 DSC {bone_dsc:.2f} — 정합이 어긋났을 수 있습니다. "
                            f"화면에서 뼈 위치를 확인하십시오.")
    if max(abs(v) for v in rot) > float(cfg_reg.get("rotation_warn_deg", 25.0)):
        warnings.append("rigid 회전이 %.0f도로 큽니다 — 결과를 눈으로 확인하십시오." %
                        max(abs(v) for v in rot))

    # --- 2) B-spline ----------------------------------------------------------
    composite = sitk.CompositeTransform(3)
    composite.AddTransform(rigid_tx)
    # Deformation method when structure-based: demons (default) or bspline. Intensity-based must exclude metal (applicator) from
    # the metric, so it keeps using B-spline, which can take a mask.
    method = str(cfg_reg.get("deformable_method", "demons")) if mode == "structure" else "bspline"
    demons_u = None
    if mode == "structure" and method == "demons":
        try:
            demons_u = _demons_field(
                _structure_image(f_masks, guide, fixed, f_bone & (f_arr > 250)),
                _structure_image(m_masks, guide, moving, m_bone & (m_arr > 250)), rigid_tx, cfg_reg)
        except RuntimeError as e:
            log(f"  [정합] demons 실패 — B-spline으로 바꿉니다: {str(e)[:120]}")
            method = "bspline"
    if mode in ("intensity", "structure") and demons_u is None:
        if mode == "structure":
            img_f = _structure_image(f_masks, guide, fixed, f_bone & (f_arr > 250))
            img_m = _structure_image(m_masks, guide, moving, m_bone & (m_arr > 250))
        else:
            img_f, img_m = fixed_c, moving_c
        phys = np.array(fixed.GetSize()) * np.array(fixed.GetSpacing())
        mesh = [max(int(round(v / float(cfg_reg.get("bspline_grid_mm", 30.0)))), 2) for v in phys]
        bspline = sitk.BSplineTransformInitializer(fixed, mesh, order=3)
        B = sitk.ImageRegistrationMethod()
        if mode == "structure":
            B.SetMetricAsMeanSquares()
        else:
            B.SetMetricAsMattesMutualInformation(numberOfHistogramBins=48)
            B.SetMetricSamplingStrategy(B.RANDOM)
            B.SetMetricSamplingPercentage(0.3, 1)
            B.SetMetricFixedMask(f_mask_img)
        B.SetInterpolator(sitk.sitkLinear)
        B.SetOptimizerAsLBFGSB(
            gradientConvergenceTolerance=1e-5,
            numberOfIterations=int(cfg_reg.get("bspline_iterations", 60)),
            maximumNumberOfCorrections=5, maximumNumberOfFunctionEvaluations=500,
            costFunctionConvergenceFactor=1e7)
        B.SetShrinkFactorsPerLevel([2, 1])
        B.SetSmoothingSigmasPerLevel([1.0, 0.0])
        B.SetMovingInitialTransform(rigid_tx)
        B.SetInitialTransform(bspline, inPlace=True)
        try:
            B.Execute(img_f, img_m)
            composite.AddTransform(bspline)        # the one added later is applied first
        except RuntimeError as e:
            log(f"  [정합] B-spline 실패 — rigid 결과만 사용합니다: {str(e)[:120]}")
            mode = "rigid"

    # --- Convert to a displacement field ---------------------------------------
    if demons_u is not None:
        # q = R(p + u(p)): rigid is applied after the demons displacement
        nx_, ny_, nz_ = fixed.GetSize()
        K, J, I = np.meshgrid(np.arange(nz_), np.arange(ny_), np.arange(nx_), indexing="ij")
        P = np.array(fixed.GetOrigin()) + np.stack([I, J, K], axis=-1) * np.array(fixed.GetSpacing())
        Q = rigid.map_points((P + demons_u).reshape(-1, 3)).reshape(P.shape)
        mapping = DisplacementFieldMapping(Q - P, fixed.GetOrigin(), fixed.GetSpacing(),
                                           note=f"[{mode}, demons]")
    else:
        df = sitk.TransformToDisplacementField(
            composite, sitk.sitkVectorFloat64, fixed.GetSize(), fixed.GetOrigin(),
            fixed.GetSpacing(), fixed.GetDirection())
        mapping = DisplacementFieldMapping(sitk.GetArrayFromImage(df), fixed.GetOrigin(),
                                           fixed.GetSpacing(), note=f"[{mode}]")

    # --- Validation -----------------------------------------------------------------
    spacing_zyx = fixed.GetSpacing()[::-1]
    qa: dict = {"structures": {}, "guide": guide, "holdout": holdout,
                "method": "rigid" if mode == "rigid" else method,
                "algo_version": ALGO_VERSION, "rigid_metric": rigid_metric,
                "posture": {"fixed": fixed_position, "moving": moving_position,
                            "differs": posture_differs},
                "rigid": {"rotation_deg": [round(v, 2) for v in rot], "bone_dsc": bone_dsc,
                          "n_starts": len(starts),
                          "matrix": [[float(x) for x in row] for row in rigid.matrix]},   # for the rigid overlay view on screen
                "warnings": warnings}
    det = mapping.jacobian_determinant()
    qa["jacobian"] = {"min": float(det.min()),
                      "folding_pct": float(100.0 * np.mean(det <= 0))}
    for name in common:
        fm = f_masks[name]
        w_rigid = _warp_mask(m_masks[name], moving, fixed, rigid)
        w_final = _warp_mask(m_masks[name], moving, fixed, mapping)
        qa["structures"][name] = {
            "role": "holdout" if name in holdout else ("guide" if mode == "structure" else "unused"),
            "dsc_rigid": round(dice(fm, w_rigid), 3), "dsc": round(dice(fm, w_final), 3),
            "hd95_rigid_mm": round(hd95(fm, w_rigid, spacing_zyx), 2),
            "hd95_mm": round(hd95(fm, w_final, spacing_zyx), 2),
        }
    return RegistrationResult(mapping=mapping, rigid=rigid, mode=mode, qa=qa,
                              elapsed_s=time.time() - started)



def surface_distances(a: np.ndarray, b: np.ndarray, spacing_zyx) -> tuple[float, float]:
    """(mean surface distance MDA, 95th-percentile surface distance HD95) [mm]. Symmetric distance between the two contour surfaces."""
    if not a.any() or not b.any():
        return float("nan"), float("nan")
    sa = a & ~binary_erosion(a)
    sb = b & ~binary_erosion(b)
    d = np.concatenate([distance_transform_edt(~sb, sampling=spacing_zyx)[sa],
                        distance_transform_edt(~sa, sampling=spacing_zyx)[sb]])
    return float(d.mean()), float(np.percentile(d, 95))


def mapping_qa(
    fixed_paths: list[str],
    moving_paths: list[str],
    cfg_reg: dict,
    mapping,
    fixed_rtstruct: str | None = None,
    moving_rtstruct: str | None = None,
    roi_points_mm: np.ndarray | None = None,
) -> dict:
    """Registration quality metrics for a given mapping (BT -> the other CT).

    For each common structure it computes DSC, mean surface distance (MDA), HD95 and centroid distance, and also reports the bone-overlap DSC.
    DSC and MDA are the metrics AAPM TG-132 (Brock et al., Med Phys 2017) recommends for registration validation.
    They are computed on the same working grid as the automatic registration, so automatic and manual results can be compared directly.
    """
    if not HAVE_SITK:
        raise RuntimeError("SimpleITK가 설치되어 있지 않습니다 (pip install SimpleITK).")
    fixed_full, moving_full = read_ct(fixed_paths), read_ct(moving_paths)
    sp = float(cfg_reg.get("work_spacing_mm", 3.0))
    margin = max(float(cfg_reg.get("roi_margin_mm", 40.0)), float(cfg_reg.get("bone_roi_margin_mm", 80.0)))
    metal_hu = float(cfg_reg.get("metal_hu", 2000))
    lo = hi = None
    if roi_points_mm is not None and len(roi_points_mm):
        lo = np.min(roi_points_mm, axis=0) - margin
        hi = np.max(roi_points_mm, axis=0) + margin
    fo, fs, fsize = _work_grid(fixed_full, sp, lo, hi)
    fixed = _resample_to_grid(fixed_full, fo, fs, fsize)
    mo, ms, msize = _work_grid(moving_full, sp)
    moving = _resample_to_grid(moving_full, mo, ms, msize)
    wanted = sorted(set(cfg_reg.get("guide_structures") or []) | set(cfg_reg.get("holdout_structures") or []))
    f_masks = _masks_on(fixed, fixed_rtstruct, wanted)
    m_masks = _masks_on(moving, moving_rtstruct, wanted)
    common = [n for n in wanted if n in f_masks and n in m_masks and f_masks[n].any() and m_masks[n].any()]
    f_arr, m_arr = sitk.GetArrayFromImage(fixed), sitk.GetArrayFromImage(moving)
    metal = binary_dilation(f_arr > metal_hu, iterations=2)
    _, f_bone = _bone_image(f_arr, fixed, metal_hu, strip_couch=True)
    _, m_bone = _bone_image(m_arr, moving, metal_hu, strip_couch=True)
    bone_dsc = bone_mda = None
    if f_bone.sum() > 200 and m_bone.sum() > 200:
        wb = _warp_mask(m_bone, moving, fixed, mapping) & ~metal
        bone_dsc = round(dice(f_bone, wb), 3)
        bone_mda = round(surface_distances(f_bone, wb, fixed.GetSpacing()[::-1])[0], 2)
    spacing_zyx = fixed.GetSpacing()[::-1]
    g = _grid_of(fixed)
    com = lambda m: g.points_at(np.flatnonzero(m.ravel())).mean(axis=0)   # noqa: E731
    structures = {}
    for name in common:
        w = _warp_mask(m_masks[name], moving, fixed, mapping)
        mda, h95 = surface_distances(f_masks[name], w, spacing_zyx)
        structures[name] = {"dsc": round(dice(f_masks[name], w), 3), "mda_mm": round(mda, 2), "hd95_mm": round(h95, 2),
                            "centroid_mm": round(float(np.linalg.norm(com(f_masks[name]) - com(w))), 2) if w.any() else None}
    return {"structures": structures, "bone_dsc": bone_dsc, "bone_mda_mm": bone_mda, "work_spacing_mm": sp}


def rigid_qa(fixed_paths, moving_paths, cfg_reg: dict, matrix: np.ndarray,
             fixed_rtstruct: str | None = None, moving_rtstruct: str | None = None,
             roi_points_mm: np.ndarray | None = None) -> dict:
    """Return the quality of a given rigid transform in the same shape as the automatic registration's QA (used when saving a manual registration)."""
    from scipy.spatial.transform import Rotation
    rigid = RigidMapping(np.asarray(matrix, dtype=float))
    q = mapping_qa(fixed_paths, moving_paths, cfg_reg, rigid, fixed_rtstruct, moving_rtstruct, roi_points_mm)
    warnings: list[str] = []
    if q["bone_dsc"] is not None and q["bone_dsc"] < float(cfg_reg.get("bone_dsc_warn", 0.5)):
        warnings.append(f"수동 정합 후 뼈 겹침 DSC {q['bone_dsc']:.2f} — 뼈 위치를 다시 확인하십시오.")
    structures = {n: {"role": "manual", "dsc_rigid": v["dsc"], "dsc": v["dsc"], "hd95_rigid_mm": v["hd95_mm"],
                      "hd95_mm": v["hd95_mm"], "mda_mm": v["mda_mm"], "centroid_mm": v["centroid_mm"]}
                  for n, v in q["structures"].items()}
    rot = Rotation.from_matrix(rigid.matrix[:3, :3]).as_euler("xyz", degrees=True)
    return {"structures": structures, "bone_dsc": q["bone_dsc"], "bone_mda_mm": q["bone_mda_mm"], "warnings": warnings,
            "rotation_deg": [round(float(v), 2) for v in rot]}
