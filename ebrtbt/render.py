"""VLM 입력과 의사 검토용 그림 (PNG bytes).

  dose_slices_png : 표적을 지나는 3개 단면의 예상 총 EQD2 지도 + 구조물 윤곽
  dvh_png         : 이번 fraction의 DVH (표적: 부피 %, OAR: 절대부피 cm^3)와 목표선

그림 안의 숫자는 모두 결정론적 계산 결과다. 판정은 그림이 아니라 가드가 한다.
matplotlib이 없으면 이 모듈만 쓸 수 없다 (text/규칙 에이전트는 동작한다).
"""

from __future__ import annotations

import io

import numpy as np

from brachyplan.dose.kernel import compute_kernel

from .accumulate import prescription_eqd2
from .eqd2 import AB_OAR, eqd2_single

COLORS = {
    "HR_CTV": "#d62728", "IR_CTV": "#ff7f0e", "GTV": "#8c1c13",
    "Bladder": "#e6c229", "Rectum": "#8c564b", "Sigmoid": "#2ca02c",
    "Bowel": "#17becf", "Urethra": "#9467bd", "Anus": "#7f7f7f",
}
TARGETS = ("GTV", "HR_CTV", "IR_CTV")


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _png(fig, dpi: int = 110) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    _plt().close(fig)
    return buf.getvalue()


class SliceRenderer:
    """단면 kernel을 한 번만 만들어 두고, dwell time이 바뀔 때마다 빠르게 다시 그린다."""

    def __init__(self, session, n_slices: int = 3):
        self.s = session
        ctx = session.fraction.ctx
        nz, ny, nx = ctx.grid.shape
        ref = ctx.masks.get("HR_CTV")
        if ref is None or not ref.any():
            ref = np.any(np.stack(list(ctx.masks.values())), axis=0)
        zs = np.flatnonzero(ref.any(axis=(1, 2)))
        qs = np.linspace(0.2, 0.8, n_slices) if n_slices > 1 else [0.5]
        self.z = sorted({int(zs[int(round(q * (len(zs) - 1)))]) for q in qs})
        self.kernels, self.ebrt, self.xy = [], [], []
        ab = AB_OAR
        for z in self.z:
            idx = z * ny * nx + np.arange(ny * nx)
            pts = ctx.grid.points_at(idx)
            self.kernels.append(compute_kernel(ctx.calc, pts, ctx.plan.dwells, ctx.sk))
            # 환자좌표 (x: 환자 왼쪽이 +, y: 뒤쪽이 +) — 통상적인 axial 방향으로 그리기 위해 보관
            self.xy.append((pts[:, 0].reshape(ny, nx), pts[:, 1].reshape(ny, nx)))
            if session.ebrt_plan is not None and session.mapping is not None:
                e = session.ebrt_plan.eqd2_at(session.mapping.map_points(pts), ab)
            else:
                e = np.full(len(pts), prescription_eqd2(session.course, ab))
            self.ebrt.append(e.reshape(ny, nx))
        self.voxel_ebrt = session.ebrt_plan is not None and session.mapping is not None

    def png(self, t: np.ndarray, title: str = "") -> bytes:
        plt = _plt()
        ctx = self.s.fraction.ctx
        nz, ny, nx = ctx.grid.shape
        n = self.s.course.planned_fractions
        fig, axes = plt.subplots(1, len(self.z), figsize=(5.2 * len(self.z), 5.0), squeeze=False)
        im = None
        for ax, z, K, e, (X, Y) in zip(axes[0], self.z, self.kernels, self.ebrt, self.xy):
            d = (K.T @ np.asarray(t, dtype=float)).reshape(ny, nx)
            total = e + n * eqd2_single(d, AB_OAR)
            im = ax.pcolormesh(X, Y, np.clip(total, 0, 130), cmap="turbo", vmin=40, vmax=130,
                               shading="gouraud", rasterized=True)
            cs = ax.contour(X, Y, total, levels=[65, 75, 90], colors="white", linewidths=0.9)
            ax.clabel(cs, fmt="%d", fontsize=7)
            for name, mask in ctx.masks.items():
                if mask[z].any():
                    col = COLORS.get(name, "#ffffff")
                    ax.contour(X, Y, mask[z].astype(float), levels=[0.5], colors=[col],
                               linewidths=1.6)
                    sel = mask[z]
                    # 표적은 겹쳐 있으므로 윤곽 위쪽에, OAR은 윤곽 한가운데에 이름을 쓴다
                    ty = float(Y[sel].min()) - 2.0 if name in TARGETS else float(Y[sel].mean())
                    ax.text(float(X[sel].mean()), ty, name, fontsize=7,
                            color=col, ha="center", va="bottom",
                            bbox=dict(facecolor="black", alpha=0.45, pad=0.6, lw=0))
            ax.set_aspect("equal")
            ax.invert_yaxis()                       # 앞쪽(anterior, -y)이 위로
            ax.set_title(f"slice {z + 1}/{nz}  (top = anterior, left = patient right)", fontsize=8)
            ax.set_xticks([]), ax.set_yticks([])
        cb = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, pad=0.02)
        cb.set_label("EQD2 (a/b=3) [Gy]")
        src = "EBRT dose warped by registration" if self.voxel_ebrt else "EBRT uniform prescription"
        fig.suptitle(f"{title}  Projected total EQD2 = {src} + this plan x {n} fx  "
                     f"(white isodose: 65/75/90 Gy)", fontsize=10)
        return _png(fig)


def dvh_png(fraction, t: np.ndarray, goals: list, title: str = "") -> bytes:
    """이번 fraction의 DVH. 세로 점선 = aim, 실선 = limit (fraction당 물리선량)."""
    plt = _plt()
    ctx = fraction.ctx
    doses = ctx.structure_doses(np.asarray(t, dtype=float))
    vv = ctx.grid.voxel_volume_cm3
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    xmax = 14.0
    for name, d in doses.items():
        if not len(d):
            continue
        s = np.sort(d)[::-1]
        col = COLORS.get(name, "#333333")
        if name in TARGETS:
            a1.plot(s, 100.0 * np.arange(1, len(s) + 1) / len(s), color=col, label=name, lw=1.8)
        else:
            a2.plot(s, np.arange(1, len(s) + 1) * vv, color=col, label=name, lw=1.8)
    for g in goals:
        ax = a1 if g.structure in TARGETS else a2
        ax.axvline(g.limit, color=COLORS.get(g.structure, "#333333"),
                   ls="-" if g.hard else "--", lw=1.0, alpha=0.9)
    a1.axhline(90, color="gray", lw=0.6, ls=":"), a1.axhline(98, color="gray", lw=0.6, ls=":")
    a1.set(xlim=(0, xmax), ylim=(80, 100.5), xlabel="dose this fraction [Gy]",
           ylabel="volume [%]", title="Targets (read D90 / D98 at dotted lines)")
    a2.axhline(2.0, color="gray", lw=0.8, ls=":")
    a2.set(xlim=(0, xmax), ylim=(0, 10), xlabel="dose this fraction [Gy]",
           ylabel="volume [cm^3]", title="OARs (read D2cm3 at the 2 cm^3 line)")
    for ax in (a1, a2):
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle(f"{title}  DVH of this BT fraction. Vertical dashed = planning aim, "
                 f"solid = limit, converted to dose per fraction.", fontsize=10)
    return _png(fig)
