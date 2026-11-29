"""Evaluation benchmark of the three-term free boundary.

Runs a driver until its problem is built and, at the seed's (or restart's) fit, times warm evaluations of the
free-boundary model at small random boundary perturbations (ESS-scaled), split into the equilibrium solve and the
interface rows as a polish round sees them, with the solver's counters; then exits.

    python tools/three_terms/eval_bench.py DRIVER ARGS...

Environment: ``EB_N`` evaluations (8), ``EB_T`` the perturbation size (1e-3), ``EB_SAVE`` a path prefix to save each
evaluation's fit rows and values.
"""
import os
import runpy
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from vmex.core.freeboundary_three_terms_problem import ThreeTermsFreeBoundaryProblem as P

_init = P.__init__


def _bench(self):
    model = self.model
    x0 = np.asarray(self.accepted.parameters, dtype=float)
    sol = self._cache[x0.tobytes()]
    xj = jnp.asarray(x0)
    params, field = self._params_at(xj), self.field(xj)
    nb = model.n_boundary
    b0 = np.asarray(sol["x"], dtype=float)[:nb]
    D = np.asarray(model.x_scale[:nb], dtype=float)
    rng = np.random.default_rng(0)
    n, t = int(os.environ.get("EB_N", "8")), float(os.environ.get("EB_T", "1e-3"))
    f = model.fixed
    print(f"[bench] mpol {f.mpol} ntor {f.ntor} ns {getattr(f, 'ns_array', None)} ntheta {getattr(f, 'ntheta', None)} "
          f"nzeta {getattr(f, 'nzeta', None)}; {nb} boundary coordinates", flush=True)
    ts, tr = [], []
    for k in range(n + 1):
        u = rng.standard_normal(nb)
        b = b0 + t * D * u / np.linalg.norm(u)
        params_x = model.with_boundary(params, jnp.asarray(b))
        from vmex.core import implicit as _im
        st0 = dict(_im._SOLVE_STATS.get(model.cfg, {}))
        a = time.time()
        solved = model.solve(params_x, None)
        jax.block_until_ready(solved[0] if solved is not None else 0)
        s = time.time() - a
        if solved is None:
            print(f"[bench] {k}: solve failed ({s:.2f} s)", flush=True)
            continue
        a = time.time()
        rows = np.asarray(model._rows(solved[0], params_x, field))
        r = time.time() - a
        if os.environ.get("EB_SAVE"):  # the fit rows and the problem's values, to compare solves across tolerances
            np.savez(f"{os.environ['EB_SAVE']}-{k}.npz", rows=rows,
                     values=np.asarray(self._rows(solved[0], params_x, xj)))
        st1 = _im._SOLVE_STATS.get(model.cfg, {})
        d = {key: st1.get(key, 0) - st0.get(key, 0) for key in ("iterations", "solve_seconds", "refinement_seconds",
             "refinement_steps", "refinement_krylov_iterations", "refinement_factorizations", "block_factorizations", "block_bands_reused", "abandoned_rungs")}
        print(f"[bench] {k}: solve {s:.2f} s, rows {r:.2f} s, |rows| {np.linalg.norm(rows):.4e}; "
              + " ".join(f"{key} {v:.3g}" for key, v in d.items()), flush=True)
        if k:  # the first includes compilation
            ts.append(s)
            tr.append(r)
    peak = jax.devices()[0].memory_stats().get("peak_bytes_in_use", 0) / 2**30 if jax.devices()[0].platform == "gpu" \
        else float("nan")
    print(f"[bench] mean solve {np.mean(ts):.2f} s, rows {np.mean(tr):.2f} s over {len(ts)}; peak {peak:.1f} GiB",
          flush=True)


def __init__(self, *a, **k):
    _init(self, *a, **k)
    _bench(self)
    sys.exit(0)


P.__init__ = __init__
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
