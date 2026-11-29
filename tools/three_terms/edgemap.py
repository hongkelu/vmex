"""Where the method's linear model stops holding, from a run's log (no GPU).

Every trial logged by ``trial_log.py`` prints its scaled step and how far the constraint rows and the objective landed from
their linear (first-order) prediction:

    [ls] |dx| 1.396e-03 box 4.79e-03 objective actual -2.370e-05 predicted -2.501e-05 | rows: |actual - predicted| /
         |predicted| 0.04, worst row 11 of 12: actual +4.977e-04 predicted +5.250e-04 (value +1.520e-01)
    [ls] |dx| 1.652e-03 box 6.31e-03 REJECTED

This bins the trials by step size (box units, the trust box's scaled max norm) and prints, per bin: the trial count,
how many were rejected before or after solving, the median and 90th percentile of the rows' relative model error, the
median objective ratio actual / predicted, and which row was worst most often. A model that holds has row error well
below 1 and objective ratio near 1. Where they leave that range is the step-size edge of the method at that point of
the run; rejections rising with step size mark the solve's edge.

    python tools/three_terms/edgemap.py LOG [LOG ...] [--from STEP] [--to STEP]

``--from``/``--to`` restrict to trials made between those accepted steps (``[step N]`` lines), to separate the shaping
phase from the converging one.
"""
import argparse
import re
from collections import Counter

import numpy as np

LS = re.compile(r"^\[ls\] \|dx\| (\S+) box (\S+) (REJECTED|objective actual (\S+) predicted (\S+) \| rows: "
                r"\|actual - predicted\| / \|predicted\| (\S+), worst row (\d+) of)")
STEP = re.compile(r"^\[step (\d+)\]")
EDGES = [0.0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, np.inf]


def trials(path, first=None, last=None):
    step = 0
    for line in open(path, errors="replace"):
        m = STEP.match(line)
        if m:
            step = int(m.group(1))
            continue
        m = LS.match(line)
        if not m or (first is not None and step < first) or (last is not None and step > last):
            continue
        box = float(m.group(2))
        if m.group(3) == "REJECTED":
            yield dict(box=box, rejected=True)
        else:
            act, pred = float(m.group(4)), float(m.group(5))
            yield dict(box=box, rejected=False, rows=float(m.group(6)), worst=int(m.group(7)),
                       obj=act / pred if pred else np.nan)


def table(rows):
    print(f"{'box units':>17} {'trials':>6} {'rejected':>8} {'row err med':>11} {'p90':>8} {'obj act/pred med':>16} "
          f"{'worst row (most often)':>22}")
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        b = [r for r in rows if lo <= r["box"] < hi]
        if not b:
            continue
        ok = [r for r in b if not r["rejected"]]
        err = np.array([r["rows"] for r in ok]) if ok else np.array([np.nan])
        obj = np.array([r["obj"] for r in ok]) if ok else np.array([np.nan])
        worst = Counter(r["worst"] for r in ok).most_common(1)
        print(f"{lo:>8.0e}-{hi:<8.0e} {len(b):>6} {len(b) - len(ok):>8} {np.nanmedian(err):>11.2f} "
              f"{np.nanpercentile(err, 90):>8.2f} {np.nanmedian(obj):>16.2f} "
              f"{(f'row {worst[0][0]} ({worst[0][1]}x)' if worst else '-'):>22}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--from", dest="first", type=int)
    ap.add_argument("--to", dest="last", type=int)
    a = ap.parse_args()
    for path in a.logs:
        rows = list(trials(path, a.first, a.last))
        print(f"== {path}: {len(rows)} trials")
        table(rows)


if __name__ == "__main__":
    main()
