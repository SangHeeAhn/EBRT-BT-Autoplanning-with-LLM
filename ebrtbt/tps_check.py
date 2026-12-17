"""TPS 선량 검증 — TPS(Oncentra 등)가 계산한 BT 선량을 자체 TG-43 엔진으로 다시 계산해 비교한다.

같은 RTPLAN(dwell 위치·시간, 선원 세기)으로 계산한 두 값을 세 가지로 본다.
  1) 점 선량   : RTPLAN의 dose reference point (A점, ICRU 직장점 등)
  2) DVH 지표  : 구조물 복셀에서 TPS 3D 선량 격자 값 vs TG-43 값 (D90, D98, D2cm3, D0.1cm3)
  3) 선량 분포 : TPS 격자의 임상 선량 범위(처방의 50~300 %) 복셀에서 점별 차이

TPS와 이 엔진은 둘 다 TG-43 형식이지만 선원 자료표(g(r), F(r, θ), Λ)의 출처가 다를 수 있어
1~2 % 안팎의 차이는 정상이다. 그보다 크면 선원 세기·기준일, 선원 모델, dwell 방향을 의심한다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from brachyplan.dose.dvh import DVH
from brachyplan.qa.point_check import check_dose_points, check_structure_volumes

from .ebrt import load_rtdose

DEFAULTS = {
    "point_tolerance_pct": 2.0,       # 점 선량 허용 차이
    "dvh_tolerance_pct": 3.0,         # DVH 지표 허용 차이
    "local_tolerance_pct": 5.0,       # 분포 비교: 점별 허용 차이
    "local_pass_rate_pct": 95.0,      # 분포 비교: 허용 차이 안에 들어야 하는 복셀 비율
    "range_pct_of_rx": [50.0, 300.0],  # 분포 비교에 쓰는 선량 범위 (처방 대비 %)
    "max_points": 60000,
    "volume_tolerance_pct": 5.0,      # 구조물 부피: 윤곽(폴리곤) 부피와 계산 격자 부피의 허용 차이
}


def _pct(a: float, b: float) -> float:
    return float(100.0 * (a - b) / b) if b else float("nan")


def tps_check(fraction, cfg=None, rtdose_paths: list[str] | None = None) -> dict:
    """fraction(FractionPlan)의 TPS 선량을 TG-43으로 재계산해 비교한다. 결과는 JSON으로 쓸 수 있는 dict."""
    opt = {**DEFAULTS, **((cfg.raw.get("tps_check") if cfg is not None else None) or {})}
    ctx = fraction.ctx
    plan, t, rx = ctx.plan, ctx.clinical_t, float(ctx.prescription_gy)
    out: dict = {
        "source_model": getattr(ctx.calc.src, "name", "") or "",
        "sk_u": round(float(ctx.sk), 1), "prescription_gy": rx,
        "tolerance": {k: opt[k] for k in ("point_tolerance_pct", "dvh_tolerance_pct",
                                          "local_tolerance_pct", "local_pass_rate_pct")},
        "points": [], "structures": [], "distribution": None, "notes": [], "status": "none",
    }
    checks: list[bool] = []

    # --- 1) 점 선량 -----------------------------------------------------------
    res, _ = check_dose_points(ctx.calc, plan, ctx.sk, opt["point_tolerance_pct"])
    for r in res:
        ok = bool(abs(r.diff_pct) <= opt["point_tolerance_pct"])
        out["points"].append({"name": r.name, "tps_gy": round(r.tps_gy, 3), "calc_gy": round(r.calc_gy, 3),
                              "diff_pct": round(r.diff_pct, 2), "ok": ok})
        checks.append(ok)
    if not res:
        out["notes"].append("RTPLAN에 TPS 점 선량(dose reference)이 없어 점 비교는 하지 않았습니다.")

    # --- TPS 3D 선량 격자 -----------------------------------------------------
    if rtdose_paths is None:
        from .case import scan_dicom
        rtdose_paths = scan_dicom(fraction.folder, recursive=False)["RTDOSE"] if fraction.folder else []
    vol = None
    for p in rtdose_paths:
        try:
            vol, ds = load_rtdose(p)
        except (ValueError, NotImplementedError):
            continue
        if str(getattr(ds, "DoseSummationType", "PLAN")).upper() not in ("PLAN", "FRACTION", "BRACHY"):
            vol = None
            continue
        break
    if vol is None:
        out["notes"].append("BT RTDOSE에 3D 선량 격자가 없어 DVH·분포 비교는 하지 않았습니다 "
                            "(TPS에서 내보낼 때 dose grid를 포함하십시오).")
    else:
        out["grid"] = {"shape": list(vol.array.shape), "spacing_mm": [round(float(v), 2) for v in vol.spacing],
                       "max_gy": round(vol.max, 1)}
        # --- 2) DVH 지표 ------------------------------------------------------
        vv = ctx.grid.voxel_volume_cm3
        targets = set(getattr(cfg, "targets", None) or ("HR_CTV", "GTV", "IR_CTV"))
        for name, idx in ctx.voxel_index.items():
            pts = ctx.grid.points_at(idx)
            cover = vol.covers(pts)
            row = {"name": name, "coverage_pct": round(100 * cover, 1), "metrics": []}
            calc_d = ctx.kernels[name].T @ t
            tps_d = vol.sample(pts)
            is_target = name in targets or "CTV" in name.upper() or "GTV" in name.upper()
            if cover < 0.995:
                # TPS 격자는 선원 주변만 담는다. OAR은 격자 밖(저선량) 부분을 TG-43 값으로 채워 비교한다.
                # 가장 뜨거운 2 cm³가 모두 격자 안에 있을 때만 D2cm³ 비교가 성립한다.
                hi_idx = (vol.array.shape[2] - 1, vol.array.shape[1] - 1, vol.array.shape[0] - 1)
                ijk = (pts - vol.origin) / vol.spacing
                inside = np.all((ijk >= 0) & (ijk <= np.array(hi_idx)), axis=1)
                d2 = DVH(name, calc_d, vv).D_cc(2.0)
                if is_target or not inside.any() or float(calc_d[~inside].max()) >= d2:
                    row["skipped"] = "TPS 선량 격자가 구조물의 고선량 부분을 다 덮지 않습니다"
                    out["structures"].append(row)
                    continue
                tps_d = np.where(inside, tps_d, calc_d)
                row["partial"] = True
            a, b = DVH(name, tps_d, vv), DVH(name, calc_d, vv)
            pairs = ([("D90", a.D_percent(90), b.D_percent(90)), ("D98", a.D_percent(98), b.D_percent(98))]
                     if is_target else
                     [("D2cm³", a.D_cc(2.0), b.D_cc(2.0)), ("D0.1cm³", a.D_cc(0.1), b.D_cc(0.1))])
            for label, tps, calc in pairs:
                d = _pct(calc, tps)
                ok = bool(abs(d) <= opt["dvh_tolerance_pct"])
                # D0.1cm³는 몇 복셀로 정해져 보간 차이에 민감하다: 참고값으로만 본다
                gated = label != "D0.1cm³"
                row["metrics"].append({"metric": label, "tps_gy": round(float(tps), 2), "calc_gy": round(float(calc), 2),
                                       "diff_pct": round(d, 2), "ok": ok, "gated": gated})
                if gated:
                    checks.append(ok)
            out["structures"].append(row)

        # --- 3) 선량 분포 -----------------------------------------------------
        lo, hi = (rx * float(v) / 100.0 for v in opt["range_pct_of_rx"])
        sel = np.flatnonzero((vol.array >= lo) & (vol.array <= hi))
        if len(sel):
            if len(sel) > opt["max_points"]:
                sel = sel[np.linspace(0, len(sel) - 1, int(opt["max_points"])).astype(np.int64)]
            kk, jj, ii = np.unravel_index(sel, vol.array.shape)
            pts = vol.origin + np.stack([ii, jj, kk], axis=1) * vol.spacing
            tps = vol.array.ravel()[sel]
            calc = np.concatenate([ctx.calc.dose_at_points(pts[s:s + 20000], plan.dwells, ctx.sk)
                                   for s in range(0, len(pts), 20000)])
            d = 100.0 * (calc - tps) / tps
            rate = float(100.0 * np.mean(np.abs(d) <= opt["local_tolerance_pct"]))
            ok = bool(rate >= opt["local_pass_rate_pct"])
            out["distribution"] = {
                "n_points": int(len(sel)), "range_gy": [round(lo, 2), round(hi, 2)],
                "mean_diff_pct": round(float(d.mean()), 2), "median_diff_pct": round(float(np.median(d)), 2),
                "p95_abs_diff_pct": round(float(np.percentile(np.abs(d), 95)), 2),
                "max_abs_diff_pct": round(float(np.abs(d).max()), 2),
                "within_2pct": round(float(100.0 * np.mean(np.abs(d) <= 2.0)), 1),
                "within_tolerance": round(rate, 1), "ok": ok,
            }
            checks.append(ok)

    # --- 4) 구조물 부피: 윤곽에서 직접 구한 부피 vs 계산 격자(복셀)로 만든 부피 ------
    # 격자화가 구조물을 제대로 담았는지 본다 (DVH 지표의 전제). 판정에는 넣지 않고 경고만 한다.
    out["volumes"] = []
    try:
        from .case import scan_dicom as _scan
        rs = _scan(fraction.folder, recursive=False)["RTSTRUCT"] if fraction.folder else []
        if rs:
            rows, _ = check_structure_volumes(rs[0], ctx.masks, ctx.grid.spacing, opt["volume_tolerance_pct"],
                                              frame=ctx.frame)
            for name, v_ref, v_ras, diff, gated in rows:
                ok = bool(not gated or abs(diff) <= opt["volume_tolerance_pct"])
                out["volumes"].append({"name": name, "contour_cm3": round(float(v_ref), 2),
                                       "grid_cm3": round(float(v_ras), 2), "diff_pct": round(float(diff), 2),
                                       "gated": bool(gated), "ok": ok})
                if not ok:
                    out["notes"].append(f"{name}: 계산 격자의 부피가 윤곽 부피와 {diff:+.1f} % 다릅니다 — "
                                        f"윤곽(구멍·끝 슬라이스)을 확인하십시오. 같은 장기로 묶인 윤곽이 "
                                        f"여러 개면(이름 별칭 합침) 그만큼 크게 나옵니다.")
    except Exception as e:                                   # 부가 검사이므로 실패해도 선량 비교는 남긴다
        out["notes"].append(f"구조물 부피 검사를 하지 못했습니다: {type(e).__name__}: {e}")

    if checks:
        out["status"] = "pass" if all(checks) else "fail"
    return out


def format_report(r: dict) -> str:
    """콘솔용 요약."""
    tol = r["tolerance"]
    lines = [f"TPS 선량 검증 (TG-43, 선원 {r['source_model'] or '?'}, Sk {r['sk_u']} U) — "
             + {"pass": "일치", "fail": "차이 있음", "none": "비교할 TPS 선량 없음"}[r["status"]]]
    if r["points"]:
        lines.append(f"  점 선량 (허용 ±{tol['point_tolerance_pct']:g} %)")
        for p in r["points"]:
            lines.append(f"    {p['name']:<20}{p['tps_gy']:9.3f}{p['calc_gy']:9.3f}{p['diff_pct']:+8.2f} %  {'OK' if p['ok'] else 'FAIL'}")
    if r["structures"]:
        lines.append(f"  DVH 지표 (허용 ±{tol['dvh_tolerance_pct']:g} %)")
        for s in r["structures"]:
            for m in s["metrics"]:
                flag = "OK" if m["ok"] else ("FAIL" if m["gated"] else "참고")
                lines.append(f"    {s['name']:<12}{m['metric']:<9}{m['tps_gy']:9.2f}{m['calc_gy']:9.2f}{m['diff_pct']:+8.2f} %  {flag}")
            if s.get("skipped"):
                lines.append(f"    {s['name']:<12}{s['skipped']}")
    if r.get("volumes"):
        lines.append(f"  구조물 부피 (윤곽 vs 계산 격자, 허용 ±{DEFAULTS['volume_tolerance_pct']:g} %)")
        for v in r["volumes"]:
            flag = "OK" if v["ok"] and v["gated"] else ("참고" if not v["gated"] else "확인")
            lines.append(f"    {v['name']:<12}{v['contour_cm3']:9.2f}{v['grid_cm3']:9.2f}{v['diff_pct']:+8.2f} %  {flag}")
    d = r["distribution"]
    if d:
        lines.append(f"  선량 분포 ({d['range_gy'][0]:g}~{d['range_gy'][1]:g} Gy, {d['n_points']}점): 평균 {d['mean_diff_pct']:+.2f} %, "
                     f"95 % 지점 |차이| {d['p95_abs_diff_pct']:.2f} %, ±{tol['local_tolerance_pct']:g} % 안 {d['within_tolerance']:.1f} % "
                     f"({'OK' if d['ok'] else 'FAIL'})")
    lines += ["  * " + n for n in r["notes"]]
    return "\n".join(lines)


if __name__ == "__main__":      # python -m ebrtbt.tps_check <케이스 폴더> [fraction]
    import sys

    from .case import find_case, load_fraction
    from .config import load_config
    cfg_ = load_config(str(Path(__file__).resolve().parent.parent / "config" / "default.json"), {})
    lay = find_case(sys.argv[1])
    k_ = int(sys.argv[2]) if len(sys.argv) > 2 else max(lay.fractions)
    print(format_report(tps_check(load_fraction(lay.fractions[k_], cfg_, k_), cfg_)))
