"""Export optimized dwell times as an RTPLAN DICOM.

Strategy — copy the original and modify **only the time-related tags**
----------------------------------------------------
This tool does not change dwell **positions** (it uses the channel and control-point geometry
of the original RTPLAN as is). So there is no need to build an RTPLAN from scratch, and it must not be done.
The safest approach is to copy the original and update only the following.

  Updated
    - ChannelSequence[].ChannelTotalTime
    - BrachyControlPointSequence[].CumulativeTimeWeight  (arrival/departure pair)
    - ChannelSequence[].FinalCumulativeTimeWeight
    - ApplicationSetupSequence[].TotalReferenceAirKerma  = S_K x sum(t) / 3600
    - SOPInstanceUID / SeriesInstanceUID (required because it is a new instance)
    - ApprovalStatus = UNAPPROVED (see the safety section below)
    - RTPlanLabel / RTPlanName / RTPlanDescription (machine-generated marking)
    - (optional) recompute DoseReferenceSequence[].TargetPrescriptionDose

  Left untouched
    - ControlPoint3DPosition, ControlPointRelativePosition (geometry unchanged)
    - SourceSequence (source, S_K, reference date)
    - StudyInstanceUID, FrameOfReferenceUID (same study / frame of reference)
    - Patient identifiers such as PatientID

Weight scale
-------------
In DICOM, CumulativeTimeWeight is relative and the absolute time is given by ChannelTotalTime.
In the original of this case, (total weight / total time) was constant over the whole plan
(13.730131 s per weight unit). That scale is kept as is so the file follows the convention
of the original. If the scale is unknown, weight = seconds is used (not a standard violation).

★ Safety
-------
- **ApprovalStatus is forced to UNAPPROVED**. A machine-generated plan must not
  appear as "approved". The review information of the original (ReviewerName etc.) is removed too.
- A machine-generated marking is left in the label and description.
- Times are **quantized** to the afterloader time resolution (default 0.1 s), and the resulting dose
  change is reported. Ignoring quantization makes the computed dose differ from the delivered dose.
- This file is for **research use**. It must be re-imported into the TPS, have its dose recomputed and
  pass independent verification; it must not be used for delivery as is.
"""

from __future__ import annotations

import datetime
import math
from dataclasses import dataclass, field

import numpy as np
import pydicom
from pydicom.uid import generate_uid

# DICOM DS (Decimal String) is limited to 16 characters
_DS_MAX = 16


def _ds(value: float) -> str:
    """String that fits the DS VR. Reduces significant digits so it does not exceed 16 characters."""
    v = float(value)
    if v == 0:
        return "0.0"
    for prec in range(12, -1, -1):
        s = f"{v:.{prec}f}"
        if len(s) <= _DS_MAX:
            return s
    return f"{v:.6e}"[:_DS_MAX]


def quantize_times(times_s, resolution_s: float = 0.1) -> np.ndarray:
    """Round to the afterloader time resolution. Left unchanged if resolution_s <= 0."""
    t = np.asarray(times_s, dtype=float)
    if resolution_s and resolution_s > 0:
        t = np.round(t / resolution_s) * resolution_s
    return np.maximum(t, 0.0)


@dataclass
class ExportReport:
    out_path: str
    sop_instance_uid: str
    series_instance_uid: str
    n_dwells: int
    total_time_s: float
    total_time_original_s: float
    trak: float
    trak_original: float
    time_resolution_s: float
    max_quantization_shift_s: float
    channels: list[dict] = field(default_factory=list)
    empty_channels: list[int] = field(default_factory=list)
    dose_points_updated: dict[str, float] = field(default_factory=dict)
    dose_points_original: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"출력       : {self.out_path}",
            f"SOP UID    : {self.sop_instance_uid}",
            f"dwell      : {self.n_dwells}개",
            f"총 조사시간: {self.total_time_s:.2f} s "
            f"(원본 {self.total_time_original_s:.2f} s)",
            f"TRAK       : {self.trak:.4f} (원본 {self.trak_original:.4f})",
            f"시간 양자화: {self.time_resolution_s:g} s, "
            f"최대 이동 {self.max_quantization_shift_s:.4f} s",
            "",
            f"{'ch':>3}{'dwell':>7}{'원본(s)':>10}{'최적화(s)':>11}",
            "-" * 31,
        ]
        for c in self.channels:
            lines.append(f"{c['channel']:>3}{c['n_dwells']:>7}"
                         f"{c['total_time_original_s']:10.2f}{c['total_time_s']:11.2f}")
        if self.dose_points_updated:
            lines.append("")
            lines.append("재계산된 dose point (Gy/fx) — 원본 대비")
            lines.append(f"  {'point':<22}{'원본':>8}{'신규':>8}{'변화%':>8}")
            lines.append("  " + "-" * 46)
            worst = ("", 0.0)
            for k, v in self.dose_points_updated.items():
                o = self.dose_points_original.get(k)
                if o:
                    pct = 100.0 * (v - o) / o
                    if abs(pct) > abs(worst[1]):
                        worst = (k, pct)
                    lines.append(f"  {k:<22}{o:8.3f}{v:8.3f}{pct:+8.1f}")
                else:
                    lines.append(f"  {k:<22}{'-':>8}{v:8.3f}{'-':>8}")
            if worst[0]:
                lines.append(f"  -> 최대 변화: {worst[0]} {worst[1]:+.0f}% "
                             f"— 리뷰 시 반드시 확인하십시오")
        for w in self.warnings:
            lines.append(f"[WARN] {w}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
def uid_root_of(uid: str) -> str:
    """Estimate the organization root of a UID — the leading part without the last 3 components.

    Nucletron/Oncentra uses the form `1.3.6.1.4.1.2452.6.<a>.<b>.<c>.<d>`.
    Keeping the same root makes it less likely to trip the receiving system's
    UID whitelist or length assumptions.
    """
    parts = str(uid).split(".")
    return ".".join(parts[:-3]) if len(parts) > 4 else str(uid)


def short_uid(root: str, max_len: int = 60) -> str:
    """Create a random UID under `root`, keeping its length at or below `max_len`.

    Why this is needed
    -----------
    pydicom's `generate_uid()` creates UIDs of exactly 64 characters. The DICOM limit is 64, so this
    is not a violation, but older parsers that do not allow for 65 bytes including the null terminator
    are known to break. If the UIDs of the original plan are 60-61 characters long, it is safer
    to match that length range.
    """
    import random
    root = str(root).rstrip(".")
    budget = max_len - len(root) - 1
    if budget < 4:
        raise ValueError(f"UID 루트가 너무 깁니다: {root!r} (max_len={max_len})")
    # The first digit must not be 0 (no leading zeros)
    digits = [str(random.randint(1, 9))]
    digits += [str(random.randint(0, 9)) for _ in range(budget - 1)]
    return root + "." + "".join(digits)


def _weight_scale(rtplan) -> float:
    """(total CumulativeTimeWeight / total ChannelTotalTime) of the original [weight per second].

    1.0 if it cannot be determined (weight = seconds).
    """
    w_sum = 0.0
    t_sum = 0.0
    for setup in rtplan.ApplicationSetupSequence:
        for ch in setup.ChannelSequence:
            f = float(getattr(ch, "FinalCumulativeTimeWeight", 0) or 0)
            t = float(getattr(ch, "ChannelTotalTime", 0) or 0)
            if f > 0 and t > 0:
                w_sum += f
                t_sum += t
    return (w_sum / t_sum) if (w_sum > 0 and t_sum > 0) else 1.0


def write_rtplan(
    src_rtplan_path: str,
    out_path: str,
    dwell_times_s,
    *,
    time_resolution_s: float = 0.1,
    label_suffix: str = "_AI",
    description: str = "brachyplan optimized (RESEARCH, NOT FOR TREATMENT)",
    recompute_dose_points_with=None,
    keep_series_uid: bool = False,
    uid_style: str = "pydicom",
    new_private_uid: bool = False,
) -> ExportReport:
    """Save an RTPLAN with updated dwell times.

    Parameters
    ----------
    dwell_times_s : (n_dwell,) in seconds. Must be in the **dwell order of the original RTPLAN**
        (the order produced by `brachyplan.io.load_plan`: by channel -> by control-point pair).
    time_resolution_s : afterloader time resolution. 0 means no quantization.
    recompute_dose_points_with : if a (calc, sk) tuple is given, the point doses of
        DoseReferenceSequence are recomputed with TG-43 and updated.
    keep_series_uid : if True, SeriesInstanceUID is kept as in the original. Used when the receiving
        TPS fully reconstructs only plans of "series it created itself".
    uid_style : how new UIDs are generated.
        "pydicom" — `generate_uid()` (64 characters, pydicom registered root). Standard-compliant.
        "source"  — inherits the organization root of the original UID and matches its length too.
                    For compatibility with older receiving systems. **This borrows another vendor's
                    UID root, so do not use it for distribution/transfer outside research purposes.**
    new_private_uid : if True, the vendor-private plan identification UID (0021,1000) is also newly
        issued. A workaround for when the receiving TPS uses this tag to judge plan identity and
        ignores the import as a duplicate.
    """
    ds = pydicom.dcmread(src_rtplan_path)

    if not hasattr(ds, "ApplicationSetupSequence"):
        raise ValueError("brachytherapy RTPLAN이 아닙니다 (ApplicationSetupSequence 없음)")

    # --- check the number of dwells -------------------------------------
    pairs: list[tuple] = []          # (setup, channel, [(cp_arrive, cp_depart), ...])
    for setup in ds.ApplicationSetupSequence:
        for ch in setup.ChannelSequence:
            cps = ch.BrachyControlPointSequence
            cp_pairs = [(cps[i], cps[i + 1]) for i in range(0, len(cps) - 1, 2)]
            pairs.append((setup, ch, cp_pairs))

    n_expected = sum(len(p[2]) for p in pairs)
    t_new = quantize_times(dwell_times_s, time_resolution_s)
    if t_new.shape != (n_expected,):
        raise ValueError(
            f"dwell 수 불일치: 입력 {np.asarray(dwell_times_s).shape} vs "
            f"RTPLAN {n_expected}개. 같은 케이스의 RTPLAN인지 확인하십시오."
        )
    t_raw = np.asarray(dwell_times_s, dtype=float)
    max_shift = float(np.max(np.abs(t_new - t_raw))) if len(t_new) else 0.0

    scale = _weight_scale(ds)
    warnings: list[str] = []
    channels: list[dict] = []
    empty_channels: list[int] = []

    # --- update per channel ----------------------------------------------
    k = 0
    total_time = 0.0
    total_time_orig = 0.0
    for setup, ch, cp_pairs in pairs:
        n = len(cp_pairs)
        times = t_new[k:k + n]
        k += n
        t_orig = float(getattr(ch, "ChannelTotalTime", 0) or 0)
        t_sum = float(np.sum(times))
        total_time += t_sum
        total_time_orig += t_orig

        cum = 0.0
        for (cp_a, cp_d), dt in zip(cp_pairs, times):
            cp_a.CumulativeTimeWeight = _ds(cum * scale)
            cum += float(dt)
            cp_d.CumulativeTimeWeight = _ds(cum * scale)

        ch.ChannelTotalTime = _ds(t_sum)
        if t_sum > 0:
            ch.FinalCumulativeTimeWeight = _ds(cum * scale)
        else:
            # avoid 0/0: all weights 0, Final is 1
            ch.FinalCumulativeTimeWeight = _ds(1.0)
            empty_channels.append(int(ch.ChannelNumber))
            warnings.append(
                f"채널 {ch.ChannelNumber}의 dwell time이 전부 0입니다 "
                f"(FinalCumulativeTimeWeight=1, 가중치 0으로 기록). "
                f"TPS/조사기가 빈 채널을 거부할 수 있습니다."
            )
        channels.append({
            "channel": int(ch.ChannelNumber),
            "n_dwells": n,
            "total_time_s": t_sum,
            "total_time_original_s": t_orig,
        })

    # --- recompute TRAK --------------------------------------------------
    sk = float(ds.SourceSequence[0].ReferenceAirKermaRate)
    trak_orig = float(getattr(ds.ApplicationSetupSequence[0],
                              "TotalReferenceAirKerma", 0) or 0)
    trak = sk * total_time / 3600.0
    # With several application setups the channel times would have to be summed per setup,
    # but the cervical IC/IS plans handled by this tool have a single setup.
    if len(ds.ApplicationSetupSequence) == 1:
        ds.ApplicationSetupSequence[0].TotalReferenceAirKerma = _ds(trak)
    else:
        warnings.append(
            f"ApplicationSetup이 {len(ds.ApplicationSetupSequence)}개입니다 — "
            f"TotalReferenceAirKerma를 갱신하지 않았습니다. 직접 확인하십시오."
        )

    # --- recompute dose points (optional) ---------------------------------
    updated_points: dict[str, float] = {}
    original_points: dict[str, float] = {}
    if recompute_dose_points_with is not None and "DoseReferenceSequence" in ds:
        calc, sk_calc = recompute_dose_points_with
        from .dicom_loader import load_plan
        # rebuild the dwells with the updated times (positions same as the original)
        tmp = load_plan(src_rtplan_path)
        for d, ti in zip(tmp.dwells, t_new):
            d.time_s = float(ti)
        # dose point coordinates are in the RTDOSE, so skip if the RTPLAN has no coordinates
        for dref in ds.DoseReferenceSequence:
            name = str(getattr(dref, "DoseReferenceDescription", "")).strip()
            pos = getattr(dref, "DoseReferencePointCoordinates", None)
            if not name or pos is None:
                continue
            p = np.asarray(pos, dtype=float)[None, :3]
            prev = getattr(dref, "TargetPrescriptionDose", None)
            if prev is not None:
                original_points[name] = float(prev)
            gy = float(calc.dose_at_points(p, tmp.dwells, sk_calc)[0])
            dref.TargetPrescriptionDose = _ds(gy)
            updated_points[name] = gy
        if not updated_points:
            warnings.append(
                "DoseReferenceSequence에 좌표(DoseReferencePointCoordinates)가 없어 "
                "point 선량을 재계산하지 못했습니다. 기록된 값은 원본(구버전) 값입니다."
            )

    # --- identifiers / approval status -------------------------------------
    now = datetime.datetime.now()
    old_sop = str(getattr(ds, "SOPInstanceUID", ""))
    old_series = str(getattr(ds, "SeriesInstanceUID", ""))

    if uid_style == "source" and old_sop:
        root = uid_root_of(old_sop)
        make_uid = lambda ref: short_uid(root, max_len=max(len(ref), 32))  # noqa: E731
        warnings.append(
            f"uid_style=source — 새 UID를 원본 루트({root})에 만들었습니다. "
            f"타 벤더 UID 루트를 사용하므로 연구용으로만 쓰십시오."
        )
    elif uid_style == "source":
        make_uid = lambda ref: generate_uid()                              # noqa: E731
        warnings.append("원본 SOPInstanceUID가 없어 uid_style=source를 적용하지 못했습니다")
    elif uid_style == "pydicom":
        make_uid = lambda ref: generate_uid()                              # noqa: E731
    else:
        raise ValueError(f"uid_style은 'pydicom' 또는 'source'여야 합니다: {uid_style!r}")

    ds.SOPInstanceUID = make_uid(old_sop)
    if "file_meta" in dir(ds) and ds.file_meta is not None:
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    if not keep_series_uid:
        ds.SeriesInstanceUID = make_uid(old_series or old_sop)

    # Vendor-private plan identification UID. Its meaning is an undisclosed specification, so by default it is left alone.
    if new_private_uid:
        tag = pydicom.tag.Tag(0x0021, 0x1000)
        if tag in ds and str(getattr(ds[tag], "VR", "")) == "UI":
            ds[tag].value = make_uid(str(ds[tag].value))
            warnings.append("私有 태그 (0021,1000)에 새 UID를 발급했습니다 "
                            "— 의미가 비공개 사양이므로 import 결과를 확인하십시오")
        else:
            warnings.append("私有 태그 (0021,1000)이 없거나 UI가 아니어서 "
                            "new_private_uid를 적용하지 못했습니다")
    ds.InstanceCreationDate = now.strftime("%Y%m%d")
    ds.InstanceCreationTime = now.strftime("%H%M%S")
    ds.RTPlanDate = now.strftime("%Y%m%d")
    ds.RTPlanTime = now.strftime("%H%M%S")

    # A machine-generated plan must never be 'approved'
    ds.ApprovalStatus = "UNAPPROVED"
    for tag in ("ReviewDate", "ReviewTime", "ReviewerName"):
        if tag in ds:
            delattr(ds, tag)

    base_label = str(getattr(ds, "RTPlanLabel", "PLAN"))
    ds.RTPlanLabel = (base_label + label_suffix)[:16]          # SH: 16 characters
    ds.RTPlanName = (str(getattr(ds, "RTPlanName", base_label)) + label_suffix)[:64]
    ds.RTPlanDescription = description[:64]
    ds.SeriesDescription = description[:64]

    ds.save_as(out_path, enforce_file_format=True) \
        if _supports_enforce() else ds.save_as(out_path)

    return ExportReport(
        out_path=out_path,
        sop_instance_uid=str(ds.SOPInstanceUID),
        series_instance_uid=str(ds.SeriesInstanceUID),
        n_dwells=n_expected,
        total_time_s=total_time,
        total_time_original_s=total_time_orig,
        trak=trak,
        trak_original=trak_orig,
        time_resolution_s=time_resolution_s,
        max_quantization_shift_s=max_shift,
        channels=channels,
        empty_channels=empty_channels,
        dose_points_updated=updated_points,
        dose_points_original=original_points,
        warnings=warnings,
    )


def _supports_enforce() -> bool:
    """Whether pydicom 3.x save_as(enforce_file_format=...) is supported."""
    import inspect
    try:
        return "enforce_file_format" in inspect.signature(
            pydicom.Dataset.save_as).parameters
    except (TypeError, ValueError):   # pragma: no cover
        return False


# ---------------------------------------------------------------------------
def verify_rtplan(out_path: str, expected_times_s,
                  tol_s: float = 1e-6) -> tuple[bool, list[str]]:
    """**Re-read** the saved file and check the consistency of dwell times and TRAK.

    This verifies not only the writing code but also whether the values survive
    the DICOM round trip (including DS string conversion).
    """
    from .dicom_loader import load_plan
    msgs: list[str] = []
    plan = load_plan(out_path)
    got = np.array([d.time_s for d in plan.dwells], dtype=float)
    want = np.asarray(expected_times_s, dtype=float)

    ok = True
    if got.shape != want.shape:
        return False, [f"dwell 수 불일치: {got.shape} vs {want.shape}"]
    err = float(np.max(np.abs(got - want))) if len(got) else 0.0
    if err > tol_s:
        ok = False
        msgs.append(f"dwell time 왕복 오차 {err:.3e} s > {tol_s:g} s")
    else:
        msgs.append(f"dwell time 왕복 오차 {err:.3e} s  OK")

    ds = pydicom.dcmread(out_path, stop_before_pixels=True)
    sk = float(ds.SourceSequence[0].ReferenceAirKermaRate)
    trak_file = float(ds.ApplicationSetupSequence[0].TotalReferenceAirKerma)
    trak_calc = sk * float(np.sum(got)) / 3600.0
    if trak_calc > 0 and abs(trak_file - trak_calc) / trak_calc > 1e-4:
        ok = False
        msgs.append(f"TRAK 불일치: 파일 {trak_file:.4f} vs 계산 {trak_calc:.4f}")
    else:
        msgs.append(f"TRAK {trak_file:.4f} = S_K x sum(t)/3600  OK")

    if str(ds.ApprovalStatus).upper() != "UNAPPROVED":
        ok = False
        msgs.append(f"ApprovalStatus가 {ds.ApprovalStatus} — UNAPPROVED여야 합니다")
    else:
        msgs.append("ApprovalStatus = UNAPPROVED  OK")

    # weight monotonicity
    for setup in ds.ApplicationSetupSequence:
        for ch in setup.ChannelSequence:
            w = [float(cp.CumulativeTimeWeight) for cp in ch.BrachyControlPointSequence]
            if any(b < a - 1e-9 for a, b in zip(w, w[1:])):
                ok = False
                msgs.append(f"채널 {ch.ChannelNumber}: CumulativeTimeWeight가 감소함")
            if w and abs(w[0]) > 1e-9:
                ok = False
                msgs.append(f"채널 {ch.ChannelNumber}: 첫 가중치가 0이 아님 ({w[0]})")
            f = float(ch.FinalCumulativeTimeWeight)
            if w and float(ch.ChannelTotalTime) > 0 and abs(w[-1] - f) > 1e-6 * max(f, 1):
                ok = False
                msgs.append(f"채널 {ch.ChannelNumber}: 마지막 가중치 {w[-1]} != "
                            f"FinalCumulativeTimeWeight {f}")
    if ok:
        msgs.append("CumulativeTimeWeight 단조성 / 시작 0 / Final 일치  OK")
    return ok, msgs


def dose_change_from_quantization(ctx, t_raw, t_quantized) -> dict[str, float]:
    """Change in structure metrics due to quantization [Gy]. (for reporting)"""
    a = ctx.evaluate(np.asarray(t_raw, dtype=float))
    b = ctx.evaluate(np.asarray(t_quantized, dtype=float))
    out: dict[str, float] = {}
    for name in a:
        for metric in ("D90_Gy", "D98_Gy", "D2cm3_Gy"):
            if metric in a[name] and metric in b[name]:
                d = b[name][metric] - a[name][metric]
                if not math.isnan(d):
                    out[f"{name}.{metric.replace('_Gy', '')}"] = d
    return out
