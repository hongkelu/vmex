"""Step control of the three-term single stage: a trust region on the design step and a test of the constraint model.

SLSQP's own line search judges a step by its merit function alone, and its quasi-Newton step can be far longer than
the region where the free boundary's values follow their linearization (on a strongly shaped trial the boundary has
no equilibrium at all, and every such trial is an expensive failure).  :class:`TrustRegion` adds two tests to every
fresh trial of :class:`~vmex.core.freeboundary_three_terms_problem.ThreeTermsFreeBoundaryProblem`, both in the
problem's scaled coordinates (``(x - x_accepted) / scales``, max norm):

The box
    A trial farther than the box from the accepted point is rejected unsolved: SLSQP's line search shortens the
    step and keeps its Hessian.  The box doubles after an accepted step whose objective decrease was within 25 % of
    the linear prediction, halves after one outside a factor 2 (from the larger of the box and that step), never
    falls below ``trust_min`` (1e-2) and never exceeds ``trust_max`` (0.25, the tokamak-start runs' cap; 0.04 held
    a tokamak start's shaping back).  (QH from its seed reached 0.09 in 173 min against
    241 min with a fixed box.)

The shaping phase (``shaping = (V, MAX)``)
    While the accepted point's constraint violation (the sum over the constraint rows of how far each is outside its
    bounds, in row scales) is at least ``V`` the box is ``MAX``, and the constraint-model test is off: the far
    shaping steps of a start far from feasibility (a tokamak seed's vacuum iota 0.0002 against its floor 0.31) may
    overshoot their rows.  Below ``V`` the box's cap falls linearly with the violation to ``trust_max`` at
    feasibility, where the trust region and the test judge the steps as before.  The default ``(0.1, 3.0)`` is
    data-driven: across four far-start runs from a tokamak seed no trial above about 3 box units was ever accepted
    (the largest accepted 3.07).  With a cap of 1000, SLSQP's backtracking from proposals of ~2000 box units solved
    trials at 196 and 19.6 units that then failed, each a full fit; with the cap 3 they are rejected unsolved, at no
    cost, and the accepted path is the same.

The constraint-model test (``merit``)
    A trial where some constraint row ends more violated than both its linear prediction and its value at the
    accepted point, by more than ``merit`` of the row's scale, is rejected, and the box halved to inside it.  (One
    run accepted a step whose Mercier row moved -2.18 against -0.015 predicted, and took 20 steps back to
    feasibility.)  With ``merit_relative`` the allowance is ``merit`` of the larger of the row's scale and its valley
    noise: a row whose noise is far above its scale (vacuum iota rows of scale 1e-3, noise 2e-3 to 1.5e-2) is not
    tested below a tenth of its noise, which otherwise cut 19 of a run's first 42 steps.  The test needs the
    constraint rows' bounds, recorded by the problem's ``nonlinear_constraint``.
"""

from __future__ import annotations

import numpy as np


class TrustRegion:
    """The trust box, the shaping phase and the constraint-model test (module docstring) of one problem."""

    def __init__(self, method):
        self.minimum, self.maximum = float(method.trust_min), float(method.trust_max)
        self.shaping = None if method.shaping is None else tuple(float(v) for v in method.shaping)
        self.merit, self.merit_relative = float(method.merit), bool(method.merit_relative)
        self.radius = self.minimum  # the trust region's own box, before its cap and floor
        self.last_step = None  # the last accepted step (scaled, max norm)
        self.last_value = None  # the objective at the accepted point the next step starts from
        self.bounds = None  # (lower, upper, scales) of the constraint rows, once known
        self.phase = None

    def record_bounds(self, lower, upper, scales):
        """The constraint rows' bounds and scales (``nonlinear_constraint`` of the problem)."""
        lower = np.asarray(lower, dtype=float)
        self.bounds = (lower, np.asarray(upper, dtype=float),
                       np.broadcast_to(np.asarray(scales, dtype=float), lower.shape).copy())

    def violation(self, values):
        """The total constraint violation of the rows ``values`` (all but the objective), in row scales; ``None``
        while the bounds are unknown."""
        if self.bounds is None or values is None:
            return None
        lower, upper, scales = self.bounds
        v = np.asarray(values, dtype=float)[1:]
        if v.size != lower.size:
            return None
        out = np.maximum(lower - v, 0.0) + np.maximum(v - upper, 0.0)
        return float(np.sum(out / np.maximum(np.abs(scales), 1e-300)))

    def shaping_now(self, linear):
        """Whether the accepted point (its last linearization ``linear``) is in the shaping phase."""
        if self.shaping is None or linear is None:
            return False
        violation = self.violation(linear["values"])
        return violation is not None and violation >= self.shaping[0]

    def box(self, linear, log=None):
        """The box in effect at the accepted point (``linear``: its last linearization, or ``None``)."""
        if self.shaping is not None:
            violation = None if linear is None else self.violation(linear["values"])
            if violation is not None:
                threshold, top = self.shaping
                cap = self.maximum + (top - self.maximum) * min(1.0, violation / threshold)
                phase = "shaping" if violation >= threshold else "converging"
                if phase != self.phase and log is not None:
                    log(f"[trust] {phase}: violation {violation:.3e} (threshold {threshold:g}); box cap {cap:.3e}")
                self.phase = phase
                if violation >= threshold:
                    self.radius = cap  # the trust region resumes from here when the shaping ends
                    return cap
                return min(cap, max(self.minimum, self.radius))
        return min(self.maximum, max(self.minimum, self.radius))

    def outside(self, x, accepted, scales, linear, log=None):
        """A rejection reason when the trial ``x`` lies outside the box around ``accepted``, else ``None``."""
        u = np.abs(np.asarray(x, dtype=float) - accepted) / scales
        far, box = float(np.max(u)), self.box(linear, log)
        if far <= box:
            return None
        if log is not None:
            top = np.argsort(u)[::-1][:4]
            log(f"[trust] trial at {far:.3e} outside the box {box:.3e}: rejected unsolved; largest scaled "
                f"coordinates " + ", ".join(f"#{i} {u[i]:.2e}" for i in top))
        return f"outside the trust box ({far:.3e} > {box:.3e})"

    def model_violated(self, x, values, accepted, scales, linear, log=None):
        """A rejection reason when a constraint row of the solved trial ``x`` (its ``values``) ends beyond its
        linear model (module docstring), else ``None``.  ``linear`` must be the accepted point's linearization."""
        if (not self.merit or self.bounds is None or linear is None or self.shaping_now(linear)
                or not np.array_equal(linear["x"], accepted)):
            return None
        lower, upper, row_scales = self.bounds
        v0, noise = np.asarray(linear["values"], dtype=float), linear.get("noise")
        if lower.size != v0.size - 1:
            return None
        dx = (np.asarray(x, dtype=float) - accepted) / scales

        def violation(v):
            return np.maximum(lower - v, 0.0) + np.maximum(v - upper, 0.0)

        before, predicted = v0[1:], v0[1:] + (linear["jacobian"] @ dx)[1:]
        actual = np.asarray(values, dtype=float)[1:]
        excess = violation(actual) - np.maximum(violation(predicted), violation(before))
        reference = np.abs(row_scales)
        if self.merit_relative and noise is not None:
            reference = np.maximum(reference, np.asarray(noise, dtype=float)[1:])
        allowed = self.merit * reference
        bad = excess > allowed
        if not np.any(bad):
            return None
        k = int(np.argmax(np.where(bad, excess / allowed, -np.inf)))
        far = float(np.max(np.abs(dx)))
        self.radius = min(self.radius, 0.5 * far)
        if log is not None:
            log(f"[trust] trial at {far:.3e}: row {k} at {actual[k]:+.3e}, its linear model {predicted[k]:+.3e} "
                f"(from {before[k]:+.3e}), violated {excess[k]:.2e} beyond it, {excess[k] / allowed[k]:.1f} x what "
                f"is allowed: rejected")
        return "a constraint row beyond its linear model"

    def accepted_step(self, before, after, value_before, value_after, scales, linear, log=None):
        """Update the box after the step ``before -> after`` (scaled with ``scales``) was accepted.  ``linear`` is
        the linearization at ``before`` (its scaled objective gradient predicts the decrease)."""
        step = np.asarray(after, dtype=float) - before
        self.last_step = float(np.max(np.abs(step) / scales))
        start = self.last_value if self.last_value is not None else value_before
        gain = np.nan if start is None else start - value_after
        if start is not None and linear is not None and np.array_equal(linear["x"], before):
            predicted = -float(linear["jacobian"][0] @ (step / scales))
            ratio = gain / predicted if predicted else np.nan
            box = self.box(linear)
            if 0.75 <= ratio <= 1.25:
                self.radius = 2.0 * max(box, self.last_step)
            elif not 0.5 <= ratio <= 2.0:
                self.radius = 0.5 * max(box, self.last_step)
            if log is not None:
                log(f"[trust] accepted step {self.last_step:.3e}, objective decrease {gain:.3e}, actual/predicted "
                    f"{ratio:.2f}; next box {min(self.maximum, max(self.minimum, self.radius)):.3e}")
        self.last_value = float(value_after)
