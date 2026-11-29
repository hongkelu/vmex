"""Log every fresh trial of a three-term single stage against its linear model.

Wraps a driver: for every new trial, the actual change of the objective and of the constraint rows from the last point
a gradient was taken at, against the gradient's linear prediction, so a failing line search shows whether the values or
the gradient are off.  One ``[ls]`` line per trial (``REJECTED`` for a rejected one), with its scaled step (trust-box
units); ``edgemap.py`` bins them by step size.

    python tools/three_terms/trial_log.py DRIVER ARGS...
"""
import runpy
import sys

import numpy as np
from vmex.core import freeboundary_three_terms_problem as p

P = p.ThreeTermsFreeBoundaryProblem
_solve, _vg, _cj = P._solve, P.value_and_grad, P.constraint_jac
LS = {}


def value_and_grad(self, x):
    f, g = _vg(self, x)
    LS.update(x=np.array(x, dtype=float), f=float(f), g=np.array(g, dtype=float), J=None)
    return f, g


def constraint_jac(self, x):
    J = _cj(self, x)
    if "x" in LS and np.array_equal(LS["x"], np.asarray(x, dtype=float)):
        LS.update(J=np.array(J, dtype=float), c=np.array(self.constraint_values(x), dtype=float))
    return J


def solve(self, x):
    key = np.asarray(x, dtype=float).tobytes()
    new = key not in self._cache
    sol = _solve(self, x)
    if new and "x" in LS and LS.get("J") is not None:
        dx = np.asarray(x, dtype=float) - LS["x"]
        box = float(np.max(np.abs(dx) / self.scales))  # the scaled step (trust-box units, MAX_STEP)
        if sol is None:
            print(f"[ls] |dx| {np.linalg.norm(dx):.3e} box {box:.2e} REJECTED", flush=True)
        elif np.any(dx):
            v = np.asarray(sol["values"], dtype=float)
            af, pf = v[0] - LS["f"], LS["g"] @ dx
            ac, pc = v[1:] - LS["c"], LS["J"] @ dx
            k = int(np.argmax(np.abs(ac - pc)))
            print(f"[ls] |dx| {np.linalg.norm(dx):.3e} box {box:.2e} objective actual {af:+.3e} predicted {pf:+.3e} | rows: "
                  f"|actual - predicted| / |predicted| {np.linalg.norm(ac - pc) / max(np.linalg.norm(pc), 1e-300):.2f}, "
                  f"worst row {k} of {ac.size}: actual {ac[k]:+.3e} predicted {pc[k]:+.3e} (value {v[1 + k]:+.3e})",
                  flush=True)
    return sol


P._solve, P.value_and_grad, P.constraint_jac = solve, value_and_grad, constraint_jac
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
