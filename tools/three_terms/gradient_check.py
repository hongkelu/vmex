"""Gradient check of a three-term single stage at a production design.

Runs a driver up to its optimizer call (``vmex.core.optimize.minimize``) and, instead of optimizing, compares the
problem's design gradient with central differences of its trials along random design directions (unit max norm in the
problem's scales).  Prints, per direction and step, the objective's and each constraint row's relative error (rows whose
difference is below 1e-12 of their scale are skipped), the trials' polish rounds and, for two steps h and 2h, the
Richardson-extrapolated error.  A correct gradient agrees with gate-converged trials to about 1e-8 in the objective
(X-point, QA, QH at 8 x 8 modes).

    python tools/three_terms/gradient_check.py DRIVER ARGS...

Environment: ``NDIR`` directions (3), ``GH`` the steps ("2e-4,4e-4"), ``SEED`` the directions' seed (0).  The trust
region must admit the steps (they are far inside its 1e-2 floor).
"""
import os
import runpy
import sys
import time
import numpy as np

import vmex.core.optimize as copt

NDIR = int(os.environ.get("NDIR", 3))
STEPS = [float(h) for h in os.environ.get("GH", "2e-4,4e-4").split(",")]


def check(problem, x0=None, **kwargs):
    x0 = np.asarray(problem.accepted.parameters if x0 is None else x0, dtype=float)
    t0 = time.time()
    f0, g = problem.value_and_grad(x0)
    jac = np.atleast_2d(problem.constraint_jac(x0))
    scales = np.broadcast_to(np.asarray(getattr(problem, "scales", 1.0), dtype=float), x0.shape)
    print(f"[gcheck] gradient at the start: {time.time() - t0:.0f} s; {x0.size} design coordinates, "
          f"{jac.shape[0]} constraint rows", flush=True)
    rng = np.random.default_rng(int(os.environ.get("SEED", 0)))
    grows = np.vstack([np.asarray(g)[None], jac])
    for k in range(NDIR):
        d = rng.standard_normal(x0.size) * scales
        d /= np.max(np.abs(d / scales))
        pred = grows @ d
        fds = {}
        for h in STEPS:
            vals = []
            for s in (1, -1):
                x = x0 + s * h * d
                r0 = problem.stats.get("polish_rounds", 0)
                t = time.time()
                v = np.r_[problem.fun(x), problem.constraint_values(x)]
                vals.append(v)
                print(f"[gcheck] dir {k} h {s * h:+.0e}: {problem.stats.get('polish_rounds', 0) - r0} polish rounds, "
                      f"{time.time() - t:.0f} s", flush=True)
            fds[h] = (vals[0] - vals[1]) / (2 * h)
        for h, fd in fds.items():
            sig = np.abs(fd) > 1e-12 * np.maximum(np.abs(vals[0]), 1e-30)
            err = np.abs(pred - fd) / np.maximum(np.abs(fd), 1e-300)
            worst = np.argsort(np.where(sig, err, -1))[::-1][:4]
            print(f"[gcheck] dir {k} h {h:.0e}: objective error {err[0]:.2e} (fd {fd[0]:+.4e} pred {pred[0]:+.4e}); "
                  f"rows median error {np.median(err[sig]):.2e}; worst rows " +
                  ", ".join(f"{i}: {err[i]:.2e} (fd {fd[i]:+.3e} pred {pred[i]:+.3e})" for i in worst), flush=True)
        if len(STEPS) == 2 and abs(STEPS[1] / STEPS[0] - 2) < 1e-9:
            rich = (4 * fds[STEPS[0]] - fds[STEPS[1]]) / 3
            sig = np.abs(rich) > 1e-12 * np.maximum(np.abs(vals[0]), 1e-30)
            err = np.abs(pred - rich) / np.maximum(np.abs(rich), 1e-300)
            print(f"[gcheck] dir {k} Richardson: objective error {err[0]:.2e}; rows median {np.median(err[sig]):.2e}, "
                  f"90th percentile {np.percentile(err[sig], 90):.2e}, max {err[sig].max():.2e}", flush=True)
    print(f"[gcheck] done {time.time() - t0:.0f} s", flush=True)
    sys.exit(0)


copt.minimize = check
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
