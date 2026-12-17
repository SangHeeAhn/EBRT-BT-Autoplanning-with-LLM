"""Box-constrained inverse optimization of dwell times.

    min_t  J(t)    s.t.  0 <= t <= t_max

J is convex and C^1, so the global optimum has a unique value (see objectives.py).

Backends
------
* "lbfgsb"  : scipy.optimize.minimize(method="L-BFGS-B"). Default, fastest.
* "fista"   : accelerated projected gradient method (Beck & Teboulle). A fallback that runs on numpy alone.
              Kept because it must also run on clinical PCs without scipy.

Both backends must converge to the same solution; the tests verify this.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .objectives import OptimizationProblem

try:  # scipy is an optional dependency
    from scipy.optimize import minimize as _scipy_minimize
    HAVE_SCIPY = True
except ImportError:  # pragma: no cover
    HAVE_SCIPY = False


@dataclass
class OptResult:
    t: np.ndarray
    objective: float
    n_iter: int
    converged: bool
    backend: str
    kkt_residual: float
    message: str = ""

    def __str__(self) -> str:
        return (f"[{self.backend}] J={self.objective:.6g}  iter={self.n_iter}  "
                f"KKT={self.kkt_residual:.3e}  "
                f"{'converged' if self.converged else 'NOT converged'}")


# ---------------------------------------------------------------------------
def kkt_residual(problem: OptimizationProblem, t: np.ndarray) -> float:
    """Box-constrained first-order optimality residual (projected gradient norm, infinity norm).

    interior (0 < t < t_max) : |g| must be 0
    lower bound (t = 0)      : g must be >= 0  -> violation = max(0, -g)
    upper bound (t = t_max)  : g must be <= 0  -> violation = max(0,  g)
    """
    _, g = problem.value_and_grad(t)
    lo = t <= 1e-12
    hi = t >= problem.t_max - 1e-12
    r = g.copy()
    r[lo] = np.minimum(g[lo], 0.0)   # at the lower bound only a negative gradient is a violation
    r[hi] = np.maximum(g[hi], 0.0)
    return float(np.max(np.abs(r))) if len(r) else 0.0


def _project(t: np.ndarray, t_max: float) -> np.ndarray:
    return np.clip(t, 0.0, t_max)


# ---------------------------------------------------------------------------
def _solve_fista(
    problem: OptimizationProblem,
    t0: np.ndarray,
    max_iter: int,
    tol: float,
) -> OptResult:
    """Accelerated projected gradient method + backtracking line search (Beck & Teboulle 2009)."""
    t = _project(np.asarray(t0, dtype=float), problem.t_max)
    y = t.copy()
    theta = 1.0
    J, g = problem.value_and_grad(y)

    # initial estimate of the Lipschitz constant
    L = max(float(np.linalg.norm(g)) / max(float(np.linalg.norm(t)), 1.0), 1e-6)

    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        Jy, gy = problem.value_and_grad(y)

        # backtracking: J(t_new) <= Jy + gy.(t_new-y) + L/2 |t_new-y|^2
        for _ in range(60):
            t_new = _project(y - gy / L, problem.t_max)
            step = t_new - y
            Jn = problem.value(t_new)
            if Jn <= Jy + float(gy @ step) + 0.5 * L * float(step @ step) + 1e-14:
                break
            L *= 2.0
        else:  # pragma: no cover
            break

        theta_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * theta ** 2))
        y = t_new + ((theta - 1.0) / theta_new) * (t_new - t)
        y = _project(y, problem.t_max)

        delta = float(np.max(np.abs(t_new - t)))
        t, theta = t_new, theta_new
        L = max(L * 0.9, 1e-9)   # gradually relax an L that has grown too large

        if delta < tol:
            break

    J = problem.value(t)
    res = kkt_residual(problem, t)
    return OptResult(t=t, objective=J, n_iter=n_iter, converged=res < 1e-4,
                     backend="fista", kkt_residual=res)


def _solve_lbfgsb(
    problem: OptimizationProblem,
    t0: np.ndarray,
    max_iter: int,
    tol: float,
) -> OptResult:
    fun = problem.value_and_grad
    bounds = [(0.0, problem.t_max)] * problem.n_dwell
    r = _scipy_minimize(
        fun, _project(np.asarray(t0, float), problem.t_max),
        jac=True, method="L-BFGS-B", bounds=bounds,
        options={"maxiter": max_iter, "ftol": 1e-16, "gtol": tol, "maxcor": 30},
    )
    res = kkt_residual(problem, r.x)
    return OptResult(t=np.asarray(r.x), objective=float(r.fun), n_iter=int(r.nit),
                     converged=bool(r.success) and res < 1e-3,
                     backend="lbfgsb", kkt_residual=res, message=str(r.message))


# ---------------------------------------------------------------------------
def optimize_dwell_times(
    problem: OptimizationProblem,
    t0: np.ndarray | None = None,
    backend: str = "auto",
    max_iter: int = 2000,
    tol: float = 1e-8,
) -> OptResult:
    """Dwell time optimization.

    Parameters
    ----------
    t0      : initial value [s]. If None, every dwell starts at t_max/10.
    backend : "auto" | "lbfgsb" | "fista"
    """
    n = problem.n_dwell
    if t0 is None:
        t0 = np.full(n, problem.t_max / 10.0)
    t0 = np.asarray(t0, dtype=float)
    if t0.shape != (n,):
        raise ValueError(f"t0 형상 불일치: {t0.shape} != ({n},)")

    if backend == "auto":
        backend = "lbfgsb" if HAVE_SCIPY else "fista"
    if backend == "lbfgsb" and not HAVE_SCIPY:
        raise RuntimeError("scipy가 없습니다. backend='fista'를 쓰십시오.")

    if backend == "lbfgsb":
        return _solve_lbfgsb(problem, t0, max_iter, tol)
    if backend == "fista":
        return _solve_fista(problem, t0, max_iter, tol)
    raise ValueError(f"알 수 없는 backend: {backend}")


def check_gradient(
    problem: OptimizationProblem,
    t: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Analytic gradient vs central differences. Returns the maximum relative error."""
    t = np.asarray(t, dtype=float)
    _, g = problem.value_and_grad(t)
    worst = 0.0
    for k in range(len(t)):
        tp, tm = t.copy(), t.copy()
        tp[k] += eps
        tm[k] -= eps
        num = (problem.value(tp) - problem.value(tm)) / (2 * eps)
        denom = max(abs(num), abs(g[k]), 1e-8)
        worst = max(worst, abs(num - g[k]) / denom)
    return worst
