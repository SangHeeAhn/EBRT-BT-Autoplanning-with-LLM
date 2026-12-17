"""dwell time 변경의 안전 점검과, 내보낸 RTPLAN을 다시 읽어 확인하는 절차.

두 가지를 한다.
  1) change_checks : 초기안 대비 시간 변경이 지나치지 않은지 본다 (선량 판정과 별개).
     level은 ok / caution / block. block이면 확정할 때 사유를 적어야 한다.
  2) readback      : 저장한 RTPLAN을 다시 열어, 들어 있는 dwell time이 확정한 값과
     같은지, 시간·식별자 외의 항목(위치, 선원 세기 등)이 원본과 같은지 확인한다.

기준값은 config의 "safety" 절. 기관 기준에 맞춰 바꿔 쓴다.
"""

from __future__ import annotations

import hashlib

import numpy as np

DEFAULTS = {
    "time_resolution_s": 0.1,
    "total_time_change_caution_pct": 20.0,
    "total_time_change_block_pct": 50.0,
    "channel_time_change_caution_pct": 50.0,
    "dwell_change_caution_factor": 3.0,      # 한 위치가 초기안의 몇 배(또는 1/몇) 이상 바뀌면 주의
    "dwell_change_min_abs_s": 5.0,           # 위 배율 검사를 적용할 최소 변화량
    "dwell_max_caution_factor": 2.0,         # 가장 긴 dwell이 초기안 최댓값의 몇 배를 넘으면 주의
    "dwell_max_block_factor": 4.0,
    "dwell_max_block_s": None,               # 절대 상한 [s]. null이면 검사하지 않는다
    "short_dwell_caution_s": 0.3,            # 0은 아니지만 이보다 짧은 dwell
    "new_active_caution_count": 1,           # 초기안에서 0이던 위치가 켜진 개수
}

# 내보낼 때 바뀌어도 되는 항목. 이 밖의 차이가 있으면 파일을 내보내지 않는다.
ALLOWED_CHANGES = {
    "CumulativeTimeWeight", "ChannelTotalTime", "FinalCumulativeTimeWeight",
    "TotalReferenceAirKerma", "SOPInstanceUID", "SeriesInstanceUID",
    "InstanceCreationDate", "InstanceCreationTime", "RTPlanDate", "RTPlanTime",
    "ApprovalStatus", "ReviewDate", "ReviewTime", "ReviewerName",
    "RTPlanLabel", "RTPlanName", "RTPlanDescription", "SeriesDescription",
}


def settings(cfg) -> dict:
    s = dict(DEFAULTS)
    raw = getattr(cfg, "raw", None) or {}
    s.update({k: v for k, v in (raw.get("safety") or {}).items() if not k.startswith("_")})
    return s


def quantize(t, resolution_s: float) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    if resolution_s and resolution_s > 0:
        t = np.round(t / resolution_s) * resolution_s
    return np.maximum(t, 0.0)


def change_checks(t, t0, channel_of, cfg) -> dict:
    """초기안 t0에서 t로 바꿀 때의 점검 결과."""
    s = settings(cfg)
    t = np.asarray(t, dtype=float)
    t0 = np.asarray(t0, dtype=float)
    ch = np.asarray(channel_of)
    items: list[dict] = []

    def add(check, level, text, positions=None):
        items.append({"check": check, "level": level, "text": text,
                      "positions": [int(i) + 1 for i in (positions if positions is not None else [])]})

    if t.shape != t0.shape or not np.all(np.isfinite(t)) or np.any(t < 0):
        add("valid", "block", "dwell time 개수가 다르거나 음수·비정상 값이 있습니다.")
        return {"level": "block", "items": items, "summary": {}}

    tq = quantize(t, s["time_resolution_s"])
    tot0, tot = float(t0.sum()), float(tq.sum())
    chg = 100.0 * (tot - tot0) / tot0 if tot0 > 0 else 0.0

    # 1) 총 시간 (= TRAK) 변화
    lvl = ("block" if abs(chg) > s["total_time_change_block_pct"]
           else "caution" if abs(chg) > s["total_time_change_caution_pct"] else "ok")
    add("total_time", lvl, f"총 시간 {tot0:.1f} → {tot:.1f} s ({chg:+.1f} %). "
        f"주의 ±{s['total_time_change_caution_pct']:g} %, 차단 ±{s['total_time_change_block_pct']:g} %.")

    # 2) 카테터별 시간 변화
    big = []
    for c in sorted(set(ch.tolist())):
        a, b = float(t0[ch == c].sum()), float(tq[ch == c].sum())
        if a > 0 and abs(b - a) / a * 100.0 > s["channel_time_change_caution_pct"]:
            big.append(f"{c}번 {a:.1f} → {b:.1f} s ({100 * (b - a) / a:+.0f} %)")
        elif a == 0 and b > 0:
            big.append(f"{c}번 0 → {b:.1f} s (새로 사용)")
        if a > 0 and b == 0:
            add("empty_channel", "block", f"{c}번 카테터의 시간이 모두 0이 됩니다. TPS나 조사기가 빈 채널을 거부할 수 있습니다.")
    add("channel_time", "caution" if big else "ok",
        ("카테터별 시간이 크게 바뀜: " + "; ".join(big)) if big
        else f"카테터별 시간 변화가 모두 ±{s['channel_time_change_caution_pct']:g} % 이내.")

    # 3) 한 위치의 큰 변화
    f, m = s["dwell_change_caution_factor"], s["dwell_change_min_abs_s"]
    d = tq - t0
    idx = [i for i in range(len(tq)) if abs(d[i]) >= m and t0[i] > 0
           and (tq[i] > f * t0[i] or tq[i] < t0[i] / f)]
    add("dwell_change", "caution" if idx else "ok",
        (f"초기안의 {f:g}배 이상 또는 1/{f:g} 이하로 바뀐 위치 {len(idx)}개.") if idx
        else f"한 위치가 {f:g}배 이상(또는 1/{f:g} 이하)으로 바뀐 곳 없음.", idx)

    # 4) 가장 긴 dwell
    mx0, mx = float(t0.max()) if len(t0) else 0.0, float(tq.max()) if len(tq) else 0.0
    lvl = "ok"
    if mx0 > 0 and mx > s["dwell_max_block_factor"] * mx0:
        lvl = "block"
    elif mx0 > 0 and mx > s["dwell_max_caution_factor"] * mx0:
        lvl = "caution"
    if s.get("dwell_max_block_s") is not None and mx > float(s["dwell_max_block_s"]):
        lvl = "block"
    add("dwell_max", lvl, f"가장 긴 dwell {mx0:.1f} → {mx:.1f} s"
        + (f" (초기안 최댓값의 {mx / mx0:.1f}배)." if mx0 > 0 else "."),
        [int(np.argmax(tq))] if lvl != "ok" else [])

    # 5) 새로 켜진 위치, 꺼진 위치, 아주 짧은 dwell
    on = [i for i in range(len(tq)) if t0[i] == 0 and tq[i] > 0]
    off = [i for i in range(len(tq)) if t0[i] > 0 and tq[i] == 0]
    add("activated", "caution" if len(on) >= s["new_active_caution_count"] else "ok",
        f"초기안에서 0이던 위치 {len(on)}개가 켜짐, 켜져 있던 위치 {len(off)}개가 0이 됨.", on + off)
    short = [i for i in range(len(tq)) if 0 < tq[i] < s["short_dwell_caution_s"]]
    add("short_dwell", "caution" if short else "ok",
        (f"{s['short_dwell_caution_s']:g} s보다 짧은 dwell {len(short)}개. 조사기가 그대로 수행하는지 확인하십시오.")
        if short else f"{s['short_dwell_caution_s']:g} s보다 짧은 dwell 없음.", short)

    # 6) 반올림
    shift = float(np.max(np.abs(tq - t))) if len(t) else 0.0
    add("rounding", "ok", f"저장할 때 {s['time_resolution_s']:g} s 단위로 반올림합니다 (최대 {shift:.3f} s 차이).")

    level = "block" if any(i["level"] == "block" for i in items) else \
        "caution" if any(i["level"] == "caution" for i in items) else "ok"
    n_changed = int(np.sum(np.abs(d) >= s["time_resolution_s"] / 2))
    return {"level": level, "items": items,
            "summary": {"total_initial_s": round(tot0, 1), "total_s": round(tot, 1),
                        "total_change_pct": round(chg, 1), "n_dwells": int(len(tq)),
                        "n_changed": n_changed,
                        "max_increase_s": round(float(d.max()), 1) if len(d) else 0.0,
                        "max_decrease_s": round(float(d.min()), 1) if len(d) else 0.0,
                        "times_to_save_s": [round(float(v), 1) for v in tq]}}


# ---------------------------------------------------------------------------
def _walk(ds, path=""):
    for el in ds:
        name = el.keyword or str(el.tag)
        if el.VR == "SQ":
            for i, item in enumerate(el.value):
                yield from _walk(item, f"{path}{name}[{i}].")
        else:
            yield path + name, name, el.value


def tag_differences(src_path: str, out_path: str) -> list[str]:
    """두 RTPLAN에서 값이 다른 항목 중, 바뀌어도 되는 목록에 없는 것의 경로."""
    import pydicom
    a = dict((p, (n, v)) for p, n, v in _walk(pydicom.dcmread(src_path)))
    b = dict((p, (n, v)) for p, n, v in _walk(pydicom.dcmread(out_path)))
    bad = []
    for p in sorted(set(a) | set(b)):
        name = (a.get(p) or b.get(p))[0]
        if name in ALLOWED_CHANGES:
            continue
        if p not in a or p not in b:
            bad.append(p + (" (원본에만 있음)" if p in a else " (새 파일에만 있음)"))
        elif str(a[p][1]) != str(b[p][1]):
            bad.append(p)
    return bad


def file_times(path: str) -> tuple[list[float], list[dict]]:
    """RTPLAN에서 dwell time [s]과 위치 정보를 직접 계산한다 (쓰기 코드와 독립).

    시간 = ChannelTotalTime x (가중치 차이) / FinalCumulativeTimeWeight
    """
    import pydicom
    ds = pydicom.dcmread(path)
    times, rows = [], []
    for setup in ds.ApplicationSetupSequence:
        for ch in setup.ChannelSequence:
            cps = ch.BrachyControlPointSequence
            total = float(getattr(ch, "ChannelTotalTime", 0) or 0)
            final = float(getattr(ch, "FinalCumulativeTimeWeight", 0) or 0)
            for k, i in enumerate(range(0, len(cps) - 1, 2)):
                w = float(cps[i + 1].CumulativeTimeWeight) - float(cps[i].CumulativeTimeWeight)
                t = total * w / final if final > 0 else 0.0
                times.append(t)
                rows.append({"channel": int(ch.ChannelNumber), "index": k + 1,
                             "position_mm": round(float(getattr(cps[i], "ControlPointRelativePosition", 0) or 0), 1)})
    return times, rows


def readback(src_path: str, out_path: str, expected_s, tol_s: float = 0.005) -> dict:
    """저장한 파일을 다시 읽어 확인한다. ok가 False면 그 파일을 쓰면 안 된다."""
    import pydicom
    exp = np.asarray(expected_s, dtype=float)
    got, _ = file_times(out_path)
    got = np.asarray(got, dtype=float)
    msgs, ok = [], True
    if got.shape != exp.shape:
        return {"ok": False, "messages": [f"dwell 개수가 다릅니다: 파일 {got.size}개, 확정 {exp.size}개"],
                "times_s": [round(float(v), 3) for v in got]}
    err = float(np.max(np.abs(got - exp))) if len(got) else 0.0
    if err > tol_s:
        ok = False
        bad = [int(i) + 1 for i in np.where(np.abs(got - exp) > tol_s)[0][:10]]
        msgs.append(f"파일의 dwell time이 확정한 값과 다릅니다 (최대 {err:.3f} s, 위치 {bad})")
    else:
        msgs.append(f"dwell time {len(got)}개가 확정한 값과 일치 (최대 차이 {err:.4f} s)")
    diff = tag_differences(src_path, out_path)
    if diff:
        ok = False
        msgs.append(f"시간·식별자 외에 원본과 다른 항목 {len(diff)}개: " + ", ".join(diff[:5]))
    else:
        msgs.append("위치·선원 세기 등 시간과 식별자 외의 항목은 원본과 같음")
    ds = pydicom.dcmread(out_path, stop_before_pixels=True)
    if str(getattr(ds, "ApprovalStatus", "")).upper() != "UNAPPROVED":
        ok = False
        msgs.append("ApprovalStatus가 UNAPPROVED가 아닙니다")
    else:
        msgs.append("승인 상태 UNAPPROVED")
    with open(out_path, "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    return {"ok": ok, "messages": msgs, "max_time_error_s": round(err, 4),
            "times_s": [round(float(v), 3) for v in got], "sha256": sha,
            "other_tags_changed": diff[:20]}
