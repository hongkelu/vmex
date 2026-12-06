"""Normal-subspace gauge for the three-term free boundary (``labelling="normal_subspace"``).

The interface rows of :class:`~vmex.core.freeboundary_three_terms.ThreeTermsModel` leave the boundary's poloidal
parametrization nearly free: about half of the Fourier boundary coordinates ``b`` (RBC, ZBS) slide points tangentially
along the same surface.  Tangential arc-length regularization (``labelling="flat_arc"``) holds those directions with
soft penalty rows.  The normal-subspace gauge removes them by subspace restriction instead: using the surface
displacement metric (:func:`~vmex.core.freeboundary_three_terms._displacement_metrics`), the full boundary space is
split into the representable tangential reparametrization subspace and its exact 3D-normal complement ``T``
(``b = b_ref + T d``, linear in ``d``), with no artificial label rows, weights, or thresholds.  The model's
``with_boundary`` becomes the composite map, so every Jacobian, pullback, and implicit gradient flows through the
subspace parametrization by the chain rule.

:class:`~vmex.core.freeboundary_three_terms_problem.ThreeTermsFreeBoundaryProblem` freezes the reference surface at the
seed's own free fit (or at a restart's saved boundary), and at every accepted optimization step moves it to the
accepted fit (:func:`rebase`, where ``d = 0``) so the normal subspace tracks the evolving surface.  Because ``rebase``
leaves the boundary unchanged, no values change and the next gradient only re-linearizes in the new basis without a
redundant polish.  When an optimization deforms the surface far enough that the interface residual or poloidal speed
ratio drifts, :func:`maybe_reset_gauge` briefly unlocks all Fourier boundary modes (zero label rows) to un-bunch the
poloidal angle and then re-projects onto the normal subspace at the clean boundary.
"""

from __future__ import annotations

import time

import numpy as np

import jax
import jax.numpy as jnp

#: ``True`` restores the earlier fixed count of kept directions (``nb - n_tang``) instead of the normal-share cut
#: (the model's ``label_normal_share``); for comparisons only.
FIXED_COUNT = False


def _cut_message(ns):
    cut = ns["state"].get("cut") or {}
    if not cut:
        return ""
    last = cut.get("last_dropped")
    return (f"{cut['kept']} kept, {cut['dropped']} dropped (normal share: last dropped "
            f"{'-' if last is None else f'{last:.3f}'}, first kept {cut['first_kept']:.3f})")


def _label_speed_ratio(params, nfp: int) -> float:
    """Largest, over 16 toroidal cuts, of the cut's largest over smallest ``|d(R, Z)/d theta|`` on the LCFS (1 = equal
    arc length on every cut)."""
    rbc, zbs = np.asarray(params.rbc, dtype=float), np.asarray(params.zbs, dtype=float)
    mpol, ntor = rbc.shape[1], (rbc.shape[0] - 1) // 2
    theta = 2.0 * np.pi * np.arange(64) / 64.0
    phi = 2.0 * np.pi * np.arange(16) / (16.0 * max(int(nfp), 1))
    m = np.arange(mpol)
    n = np.arange(-ntor, ntor + 1) * int(nfp)
    ang = m * theta[:, None, None] - n[:, None] * phi[:, None, None, None]
    r_t = np.sum(-m * rbc * np.sin(ang), axis=(-2, -1))
    z_t = np.sum(m * zbs * np.cos(ang), axis=(-2, -1))
    spd = np.hypot(r_t, z_t)  # (phi, theta)
    per_cut = np.max(spd, axis=1) / np.maximum(np.min(spd, axis=1), 1e-30)
    return float(np.max(per_cut))  # on each toroidal cut: cuts of different perimeter are not compared


def normal_basis(inp, b_ref, max_mode, share=None, info=None):
    """``(T, scale)``: the boundary-coordinate basis of the normal (shape) subspace at ``b_ref``, and its scales.

    Solves the generalized eigenproblem ``A u = lambda B u`` of
    :func:`~vmex.core.freeboundary_three_terms._displacement_metrics`, whose eigenvalue is a direction's squared
    normal share (RMS normal over RMS displacement of the surface).  With ``share`` (the model's
    ``label_normal_share``, default 0.1) it keeps every direction of normal share at least ``share``: only
    relabellings are removed, every shape direction stays, and the count follows the surface.  Without it, the
    earlier fixed count ``nb - n_tang`` (145 of 255 at 8 x 8); on a converged QA state at 8 x 8 that count dropped 21
    directions of normal share 0.1-0.37, real shape changes, and held about twice the boundary error of a fit in every
    mode.  Columns of ``T`` are orthonormalized in the ESS-scaled boundary metric so ``scale`` is all ones.  ``info``
    (a dict), when given, receives the cut: ``kept``, ``dropped``, ``last_dropped`` and ``first_kept`` normal shares.
    """
    from .freeboundary_three_terms import _displacement_metrics
    from .optimize import _dof_modes, _ess_scale

    ess = _ess_scale(inp, max_mode, 1.2, vary_major_radius=True)
    b_arr = np.asarray(b_ref, dtype=float)
    A, B = _displacement_metrics(inp, b_arr, max_mode)
    L = np.linalg.cholesky(B)
    Linv = np.linalg.inv(L)
    lam, V = np.linalg.eigh(Linv @ A @ Linv.T)  # ascending squared normal share
    shares = np.sqrt(np.clip(lam, 0.0, None))
    if share is None:
        m_max = min(int(max_mode), int(inp.mpol) - 1)
        n_max = min(int(max_mode), int(inp.ntor))
        n_tang = max(0, len(_dof_modes(inp, max_mode)) - (2 * n_max + 1)) if m_max >= 1 else 0
        nd = b_arr.size - n_tang
    else:
        nd = int(np.sum(shares >= float(share)))
    nd = max(1, min(nd, b_arr.size))
    if info is not None:
        cut = b_arr.size - nd
        info.update(kept=nd, dropped=cut, last_dropped=float(shares[cut - 1]) if cut else None,
                    first_kept=float(shares[cut]))
    U_top = Linv.T @ V[:, -nd:]
    Q, _ = np.linalg.qr(U_top / ess[:, None])
    return ess[:, None] * Q, np.ones(nd, dtype=float)


def gauge(model, b_ref):
    """Give ``model`` normal-subspace coordinates about the reference boundary ``b_ref`` (full boundary coordinates).

    The model's ``x0`` becomes ``d = 0`` (followed by any bootstrap-current coordinates), its ``x_scale`` the
    subspace scales, and ``n_boundary`` the subspace dimension; ``model._normal_subspace`` holds the gauge state.
    """
    from .optimize import _ess_scale

    if getattr(model, "_normal_subspace", None) is not None:
        return model
    nb = model.n_boundary
    base_with_boundary = model.with_boundary
    base_coordinates = model.coordinates
    ess = _ess_scale(model.fixed, model.max_mode, 1.2, vary_major_radius=True)
    rest0, rest_scale = model.x0[nb:], model.x_scale[nb:]
    state = {}

    def set_reference(b):
        b = np.asarray(b, dtype=float)[:nb]
        cut = {}
        share = None if FIXED_COUNT else getattr(model, "label_normal_share", None)
        T, scale = normal_basis(model.fixed, b, model.max_mode, share=share, info=cut)
        state["cut"] = cut
        Q = T / ess[:, None]
        state.update(b_ref=b, T=T, Q=Q, Tj=jnp.asarray(T), bj=jnp.asarray(b))
        model.n_boundary = nd = T.shape[1]
        model.x_scale = np.r_[scale, rest_scale]
        model.x0 = np.r_[np.zeros(nd), rest0]
        model._last_linearize = model._linearization = model._radius = None  # in the old coordinates
        return nd

    def with_boundary(params, x):
        x = jnp.asarray(x)
        nd = state["T"].shape[1]
        return base_with_boundary(params, jnp.concatenate([state["bj"] + state["Tj"] @ x[:nd], x[nd:]]))

    def to_b(x):
        """Map normal-subspace coordinates ``x`` back to full boundary coordinates."""
        nd = state["T"].shape[1]
        return state["b_ref"] + state["T"] @ np.asarray(x, dtype=float)[:nd]

    def coordinates(inp):
        nd, model.n_boundary = model.n_boundary, nb  # the base method slices the full boundary coordinates
        try:
            full = base_coordinates(inp)
        finally:
            model.n_boundary = nd
        d = np.linalg.lstsq(state["T"] / ess[:, None], (full[:nb] - state["b_ref"]) / ess, rcond=None)[0]
        return np.r_[d, full[nb:]]

    set_reference(b_ref)
    model.with_boundary = with_boundary
    model.coordinates = coordinates
    model._normal_subspace = dict(state=state, set_reference=set_reference, to_b=to_b, nb_full=nb,
                                  base_with_boundary=base_with_boundary)
    return model


def gauge_at_start(model, start):
    """Gauge ``model`` at a restart's saved boundary ``start`` (full coordinates), returning ``d = 0`` plus rest."""
    nb = model.n_boundary
    gauge(model, np.asarray(start, dtype=float)[:nb])
    return np.r_[np.zeros(model.n_boundary), np.asarray(start, dtype=float)[nb:]]


def _reset_solution(problem, key, sol, x_new, *, rebased=False, keep_curvature=False):
    """Store ``sol`` in the new coordinates ``x_new`` and drop coordinate-dependent caches."""
    sol["x"] = x_new
    for k in ("J", "gradients"):  # the radius stays: the new basis is orthonormal in the same ESS-scaled metric
        sol.pop(k, None)
    if rebased:
        sol["_rebased"] = True
    else:
        sol.pop("_rebased", None)
    problem._anchor = {}
    problem._cache = {key: sol}
    problem._last_exact_jacobian = None
    if not keep_curvature:
        problem._curvature_memo = None  # in the old coordinates
    problem._build_coordinates()


def _shaping(problem, values=None):
    """Whether the trust region's shaping phase holds at the last linearized point or at the point of ``values``
    (the accepted point's values, constraint rows after the objective)."""
    trust = getattr(problem, "_trust", None)
    if trust is None or trust.shaping is None:
        return False
    linear = getattr(problem, "_linear", None)
    rows = ([] if linear is None else [linear["values"]]) + ([] if values is None else [values])
    return any((v := trust.violation(r)) is not None and v >= trust.shaping[0] for r in rows)


def _largest_round_change(history, window):
    """The largest per-round relative change of any tracked quantity (one row of ``history`` per round: B.n, p, K
    and the values) over the last ``window`` rounds, and its index; ``(inf, None)`` before ``window + 1`` rounds."""
    if len(history) <= window:
        return np.inf, None
    recent = np.asarray(history[-(window + 1):], dtype=float)
    change = np.max(np.abs(np.diff(recent, axis=0)), axis=0) / np.maximum(np.abs(recent[-1]), 1e-12)
    j = int(np.argmax(change))
    return float(change[j]), j


def _rotate_curvature_memo(problem, Q_old, Q_new, max_leak=0.05, values=None):
    """Rotate cached weak-subspace curvature ``(W, SW, GW)`` from ``Q_old`` into ``Q_new`` when the normal
    subspace moved little (projection leak <= ``max_leak``); otherwise drop it so fresh probes are taken.

    Dropped too while the trust region is shaping, at the last linearized point or at the new point (``values``):
    a far start's shaping steps move the boundary too far for an earlier point's curvature to stand for this one's,
    so the curvature is measured at every shaping step and reused (``curvature_every``) once the run converges."""
    memo = getattr(problem, "_curvature_memo", None)
    if (memo is None or Q_old is None or Q_new is None or Q_old.shape != Q_new.shape
            or _shaping(problem, values)):
        problem._curvature_memo = None
        return False
    W, SW, GW = memo
    nd = Q_new.shape[1]
    W_b = W[:nd]
    R = Q_new.T @ Q_old
    W_b_new = R @ W_b
    norms = np.maximum(np.linalg.norm(W_b, axis=0), 1e-30)
    leak = float(np.max(np.linalg.norm(Q_old @ W_b - Q_new @ W_b_new, axis=0) / norms))
    if not np.isfinite(leak) or leak > max_leak:
        problem._curvature_memo = None
        return False
    W_new = W.copy()
    SW_new = SW.copy()
    W_new[:nd] = W_b_new
    SW_new[:nd] = R @ SW[:nd]
    problem._curvature_memo = (W_new, SW_new, GW)
    return True


def gauge_at_fit(problem, x):
    """Freeze the normal-subspace gauge at the seed fit of design ``x`` (solved and polished without labels)."""
    model = problem.model
    key = np.asarray(x, dtype=float).tobytes()
    sol = problem._cache[key]
    nb = model.n_boundary
    full = np.asarray(sol["x"], dtype=float)
    gauge(model, full[:nb])
    _reset_solution(problem, key, sol, np.r_[np.zeros(model.n_boundary), full[nb:]], rebased=True)
    problem._log(f"[normal_subspace] gauge frozen at the seed's free fit: {model.n_boundary} shape coordinates "
                 f"(of {nb} boundary coordinates); {_cut_message(model._normal_subspace)}")


def rebase(problem, x):
    """Move the reference of ``problem``'s gauged model to the accepted fit at ``x``, where ``d`` becomes 0.

    The boundary itself is unchanged, so ``sol['_rebased'] = True`` lets the next gradient refresh the Jacobian in the
    new basis directly without running a redundant second polish, and rotates the cached weak-subspace curvature into
    the new basis when the subspace tilt is small (preserving ``curvature_every`` without sacrificing accuracy).
    """
    model = problem.model
    ns = model._normal_subspace
    key = np.asarray(x, dtype=float).tobytes()
    sol = problem._cache[key]
    Q_old = ns["state"].get("Q")
    nd_old = ns["state"]["T"].shape[1]
    rest = np.asarray(sol["x"], dtype=float)[nd_old:]
    try:
        ns["set_reference"](ns["to_b"](sol["x"]))
    except (np.linalg.LinAlgError, ValueError, FloatingPointError) as error:
        # set_reference changes nothing before its basis exists, so the old reference and coordinates stand
        problem._log(f"[normal_subspace] rebase skipped, the old reference kept: {error}")
        return
    kept = _rotate_curvature_memo(problem, Q_old, ns["state"].get("Q"), values=sol.get("values"))
    _reset_solution(problem, key, sol, np.r_[np.zeros(model.n_boundary), rest], rebased=True, keep_curvature=kept)
    if model.n_boundary != nd_old:
        problem._log(f"[normal_subspace] rebase: shape coordinates {nd_old} -> {model.n_boundary}; "
                     f"{_cut_message(ns)}")


def maybe_reset_gauge(problem, x) -> bool:
    """When residual or poloidal label speed ratio exceeds the method thresholds, unlock all Fourier boundary modes
    (zero label rows) for one full-mode refit, then re-project onto the normal subspace at the clean boundary.

    Returns ``True`` if the boundary was updated, ``False`` otherwise (reverting cleanly on any failure or lack of
    improvement).  A reset is kept only if the interface error falls by 5 % and B.n does not rise, and the accepted
    point is then polished in the new basis before its gradient.  Off by default (``ThreeTermsMethod``'s
    ``gauge_reset_residual`` and ``gauge_reset_label_ratio`` None): with the normal-share cut no shape direction is
    held, and on a converged QA run (8 x 8, 200 steps) about 40 resets at the earlier thresholds improved nothing.
    """
    from .errors import TrialRejectedError, VmecError
    from .freeboundary_three_terms_polish import cold_fit_in_rounds
    from .optimize import _ess_scale

    method = problem.method
    max_res = method.gauge_reset_residual
    max_lr = method.gauge_reset_label_ratio
    if max_res is None and max_lr is None:
        return False
    model = problem.model
    ns = getattr(model, "_normal_subspace", None)
    if ns is None:
        return False
    last_step = getattr(problem, "_last_gauge_reset_step", -999999)
    if problem.accepted_step <= 0 or (problem.accepted_step - last_step) < method.gauge_reset_cooldown:
        return False

    key = np.asarray(x, dtype=float).tobytes()
    old_sol = problem._cache[key]
    xj = jnp.asarray(x)
    field = problem.field(xj)
    res_old = model.boundary_residual(old_sol["state"], old_sol["params"], field)
    err_old = max(res_old.normal, res_old.pressure, res_old.sheet_current)
    lr_old = _label_speed_ratio(old_sol["params"], int(model.fixed.nfp))
    if not ((max_res is not None and err_old > max_res) or (max_lr is not None and lr_old > max_lr)):
        return False

    t0 = time.time()
    problem._last_gauge_reset_step = problem.accepted_step
    problem._log(f"[normal_subspace] gauge reset at step {problem.accepted_step}: "
                 f"max_err={err_old:.2e}, label_ratio={lr_old:.2f}")

    params = problem._params_at(xj)
    saved = (model.with_boundary, model.coordinates, model.n_boundary,
             model.x_scale.copy(), model.x0.copy(), model._normal_subspace)
    nd_old = ns["state"]["T"].shape[1]
    nb_full = ns["nb_full"]
    b_full = ns["to_b"](old_sol["x"])
    rest = np.asarray(old_sol["x"], dtype=float)[nd_old:]
    x_full = np.r_[b_full, rest]
    ess_full = _ess_scale(model.fixed, model.max_mode, 1.2, vary_major_radius=True)
    rest_scale = saved[3][nd_old:]

    fit = None
    try:
        model.with_boundary = ns["base_with_boundary"]
        model.n_boundary = nb_full
        model.x_scale = np.r_[ess_full, rest_scale]
        model.x0 = x_full.copy()
        model._normal_subspace = None
        model._last_linearize = model._linearization = model._radius = None
        fit = cold_fit_in_rounds(model, params, field, x0=x_full, ftol=1e-4, jacobian_ftol=1e-2,
                                 max_nfev=40, rounds=8, log=problem._log)
    except (VmecError, RuntimeError, np.linalg.LinAlgError, ValueError) as exc:
        problem._log(f"[normal_subspace] full-mode gauge reset failed: {exc}")
        fit = None
    finally:
        (model.with_boundary, model.coordinates, model.n_boundary,
         model.x_scale, model.x0, model._normal_subspace) = saved
        model._last_linearize = model._linearization = model._radius = None

    if fit is None or not problem._fits(fit, field):
        problem._log("[normal_subspace] kept existing fit (gauge reset rejected)")
        return False

    st_new, mk_new, prm_new = fit["aux"]
    res_new = model.boundary_residual(st_new, prm_new, field)
    err_new = max(res_new.normal, res_new.pressure, res_new.sheet_current)
    lr_new = _label_speed_ratio(prm_new, int(model.fixed.nfp))
    if not (err_new < 0.95 * err_old and res_new.normal <= res_old.normal):  # B.n must never get worse
        problem._log(f"[normal_subspace] gauge reset gave no improvement "
                     f"(err {err_old:.2e}->{err_new:.2e}, lr {lr_old:.2f}->{lr_new:.2f}); kept")
        return False

    b_new_full = np.asarray(fit["x"], dtype=float)[:nb_full]
    rest_new = np.asarray(fit["x"], dtype=float)[nb_full:]
    ns["set_reference"](b_new_full)
    x_new = np.r_[np.zeros(model.n_boundary), rest_new]
    new_sol = dict(fit, x=x_new, state=st_new, mask=mk_new, params=prm_new,
                   rows=np.asarray(model._rows(st_new, prm_new, field)),
                   values=np.asarray(problem._rows(st_new, prm_new, xj)))
    # not rebased: the cold fit stops at its own tolerance, so the accepted point is polished (method.polish) in the
    # new basis before its gradient, as every trial is
    _reset_solution(problem, key, new_sol, x_new, rebased=False)
    problem.stats["boundary_evaluations"] += int(fit.get("nfev", 0))

    try:
        problem._fit_jacobian(x, new_sol)
        ok = bool(np.all(np.isfinite(np.asarray(new_sol["values"], dtype=float))))
    except (VmecError, RuntimeError, TrialRejectedError) as exc:
        problem._log(f"[normal_subspace] linearization after gauge reset failed: {exc}")
        ok = False

    if not ok:
        ns["set_reference"](b_full)
        _reset_solution(problem, key, old_sol, np.r_[np.zeros(model.n_boundary), rest], rebased=True)
        problem._log("[normal_subspace] reverted gauge reset cleanly")
        return False

    problem._count("gauge_resets")
    problem._log(f"[normal_subspace] gauge reset step {problem.accepted_step}: "
                 f"B.n/p/K {res_old.normal:.2e}/{res_old.pressure:.2e}/{res_old.sheet_current:.2e} -> "
                 f"{res_new.normal:.2e}/{res_new.pressure:.2e}/{res_new.sheet_current:.2e}, "
                 f"label_ratio {lr_old:.2f}->{lr_new:.2f}, {time.time() - t0:.1f} s")
    return True


class _InterfaceRows:
    """The model seen by a boundary-only re-label fit: its evaluations and Jacobians cut to the interface rows.

    With the current held, the self-consistent bootstrap rows would resist the re-label (moving the boundary moves the
    Redl target while the current cannot follow), and the fit stalled (B.n 1.33e-4 against 7.4e-5 without them).  The
    current is re-fitted with them by the polish that follows."""

    def __init__(self, model, n_rows):
        self._model, self._n = model, int(n_rows)

    @property
    def x0(self):
        return self._model.x0

    @property
    def _radius(self):
        return self._model._radius

    @_radius.setter
    def _radius(self, value):
        self._model._radius = value

    def evaluate(self, x, params, field, seed=None):
        got = self._model.evaluate(x, params, field, seed=seed)
        return None if got is None else (np.asarray(got[0])[:self._n], got[1])

    def linearize(self, x, aux, field, extra=None):
        J, dz, batch, aux = self._model.linearize(x, aux, field, extra=extra)
        return np.asarray(J)[:self._n], dz, batch, aux


#: Columns of the re-label's first Jacobian along the gauge's complement solved and pushed at a time, the last chunk
#: padded with zero directions: one program shape whatever the gauge's size (6 x 6: 85 to 93 kept of 143).
RELABEL_COMPLEMENT_CHUNK = 64


def _seed_relabel_jacobian(model, old_sol, linearization, T, start, params, field):
    """Load ``model``'s linearization memo at the re-label's start from the accepted fit's own Jacobian.

    The re-label's first round takes the Jacobian of every Fourier boundary coordinate at ``start``, the accepted fit's
    boundary, where the accepted trial's polish has just taken its Jacobian in the gauge (``old_sol["J"]``).  The gauge
    is affine (``b = b_ref + T d``), so ``J_full [T, T_perp] = [J_gauge, J_full T_perp]`` with ``T_perp`` the
    ESS-orthogonal complement of ``T``: only the complement's columns need tangent solves and pushes (12 x 12: 229 of
    575, at ~0.13 s a column the push).  The state responses ``dz`` combine the same way, so the round's evaluations are
    seeded as after a full linearization, and the memo hit returns ``J_full`` to the first round unchanged.

    ``model`` is in the re-label's full coordinates (``x0 = start``); ``linearization`` is the model's memo at the
    accepted fit before the re-label dropped it.  Returns the number of complement columns computed, or ``None`` where
    nothing was reused (no Jacobian or memo of the accepted fit, a large system, or the boundary not alone in the fit
    coordinates)."""
    from .freeboundary_three_terms import _external_field, _fingerprint

    J_old = old_sol.get("J")
    start = np.asarray(start, dtype=float)
    nb, nd = T.shape
    if (J_old is None or linearization is None or start.size != nb or np.asarray(J_old).shape[1] < nd
            or np.asarray(J_old).shape[0] != np.size(old_sol.get("rows", ()))
            or not np.array_equal(np.asarray(linearization[0]), np.asarray(old_sol["x"]))):
        return None
    _, state, mask, dz_old = linearization
    if model._im._large_bands(model.cfg.resolution.ns, len(model._im._active_state_fields(model.cfg))
                              * int(mask.R_cos.shape[1]), state.R_cos.dtype):
        return None
    scale = np.asarray(model.x_scale[:nb], dtype=float)
    Q, _ = np.linalg.qr(T / scale[:, None], mode="complete")
    T_perp = scale[:, None] * Q[:, nd:]
    params_x = model.with_boundary(params, jnp.asarray(start))
    directions = jax.tree.map(lambda a: a[:nb], model.boundary_directions(params_x, start))
    bands = model.exact_bands(params_x, state, mask)
    chunk, columns, responses = int(RELABEL_COMPLEMENT_CHUNK), [], []
    for lo in range(0, T_perp.shape[1], chunk):
        V = np.zeros((nb, chunk))
        n = min(chunk, T_perp.shape[1] - lo)
        V[:, :n] = T_perp[:, lo:lo + n]
        batch = jax.tree.map(lambda a: jnp.tensordot(jnp.asarray(V.T), a, axes=1), directions)
        dz = model._tangents(params_x, state, mask, batch, bands)
        columns.append(np.asarray(model._fitting_push(state, mask, params_x, dz, batch, field)).T[:, :n])
        responses.append(jax.tree.map(lambda a, n=n: a[:n], dz))
    del bands
    inv = np.linalg.inv(np.hstack([T, T_perp]))  # coordinates of each Fourier direction in the basis [T, T_perp]
    J_full = np.hstack([np.asarray(J_old)[:, :nd]] + columns) @ inv
    dz_all = jax.tree.map(lambda *a: jnp.concatenate(a), jax.tree.map(lambda a: a[:nd], dz_old), *responses)
    dz_full = jax.tree.map(lambda a: jnp.tensordot(jnp.asarray(inv.T), a, axes=1), dz_all)
    memo = (start.copy(), state, mask, dz_full)
    key = _fingerprint(start, params_x, _external_field(field))
    model._last_linearize = (key, None, (J_full, dz_full, directions, (state, mask, params_x)), memo)
    model._linearization = memo
    return T_perp.shape[1]


def relabel(problem, x) -> bool:
    """Re-label at an accepted point: fit every Fourier boundary mode (no label rows) from the accepted fit to the
    gauge-free root of the design ``x``, and move the gauge's reference there (``d = 0``).

    The gauge keeps a labelling the fit does not re-optimize, and at finite resolution that labelling sets part of
    the interface truncation error: on a converged QA state (8 x 8) the gauged fit held B.n 1.55e-4 where the
    gauge-free root of the same coils had 7.8e-5, with the physics rows within 1 %.  Re-labelling every
    ``ThreeTermsMethod.relabel_every`` accepted steps gives each such point the gauge-free root, while trials stay
    in the fast, smooth gauge.  Started from the accepted fit (the previous re-labelled boundary plus one step's
    shape change), the fit needs far fewer evaluations than from a stale labelling.  It is kept if it lowers the fit
    cost; the point's values then change by the labelling's truncation effect (logged).  A tightly converged fit is
    stationary in every direction, so its Jacobian is taken directly; otherwise the point is polished in the new
    basis first.  The earlier gradient's weak-subspace curvature is rotated into the new basis as :func:`rebase` does
    (dropped where the subspace moved), so ``ThreeTermsMethod.curvature_every`` applies across re-labels.  Returns
    ``True`` if the reference moved (the point is then rebased), else ``False``.
    """
    from .errors import TrialRejectedError, VmecError
    from .freeboundary_three_terms_polish import cold_fit_in_rounds
    from .optimize import _ess_scale

    method, model = problem.method, problem.model
    ns = getattr(model, "_normal_subspace", None)
    if ns is None:
        return False
    t0 = time.time()
    key = np.asarray(x, dtype=float).tobytes()
    old_sol = problem._cache[key]
    xj = jnp.asarray(x)
    field, params = problem.field(xj), problem._params_at(xj)
    res_old = model.boundary_residual(old_sol["state"], old_sol["params"], field)
    cost_old = 0.5 * float(np.asarray(old_sol["rows"]) @ np.asarray(old_sol["rows"]))
    saved = (model.with_boundary, model.coordinates, model.n_boundary,
             model.x_scale.copy(), model.x0.copy(), model._normal_subspace)
    nd_old, nb_full = ns["state"]["T"].shape[1], ns["nb_full"]
    b_full = ns["to_b"](old_sol["x"])
    rest = np.asarray(old_sol["x"], dtype=float)[nd_old:]
    x_full = np.r_[b_full, rest]
    ess_full = _ess_scale(model.fixed, model.max_mode, 1.2, vary_major_radius=True)
    # With a self-consistent current in the fit, the full fit's Levenberg-Marquardt steps stalled far from the
    # gauge-free root (B.n 1.34e-4 against 7.4e-5): the boundary alone is re-labelled on the interface rows alone, the
    # current held at its accepted values, and the accepted point is then polished in the gauge (boundary and current,
    # every row) as a trial is.
    boundary_only = bool(method.relabel_boundary_only) and rest.size > 0
    linearization = model._linearization  # the accepted fit's (its polish's Jacobian), before it is dropped below
    fit = None
    try:
        model.n_boundary = nb_full
        model._normal_subspace = None
        model._last_linearize = model._linearization = model._radius = None
        if boundary_only:
            base, held = ns["base_with_boundary"], jnp.asarray(rest)
            model.with_boundary = lambda p, z: base(p, jnp.concatenate([jnp.asarray(z)[:nb_full], held]))
            model.x_scale, model.x0, start = ess_full, b_full.copy(), b_full.copy()
        else:
            model.with_boundary = ns["base_with_boundary"]
            model.x_scale = np.r_[ess_full, saved[3][nd_old:]]
            model.x0, start = x_full.copy(), x_full.copy()
        n_int = int(model._n_interface)
        fitted = _InterfaceRows(model, n_int) if boundary_only else model
        if method.relabel_reuse_jacobian:
            try:
                reused = _seed_relabel_jacobian(model, old_sol, linearization, np.asarray(ns["state"]["T"]), start,
                                                params, field)
            except (RuntimeError, ValueError, np.linalg.LinAlgError, jax.errors.JaxRuntimeError) as exc:
                model._last_linearize = model._linearization = None
                reused = None
                problem._log(f"[normal_subspace] re-label: the accepted fit's Jacobian not reused ({str(exc)[:120]})")
            if reused is not None:
                problem._count("relabel_jacobian_reuses")
                problem._log(f"[normal_subspace] re-label: first Jacobian from the accepted fit's {nd_old} columns and "
                             f"{reused} complement columns")
        history, values_rtol = [], method.relabel_values_rtol

        def values_converged(z, rows_z, aux_z):
            """B.n, p, K and every value changed by at most ``relabel_values_rtol`` a round (class docs)."""
            try:
                st, _, prm = aux_z
                res = model.boundary_residual(st, prm, field)
                vals = np.asarray(problem._rows(st, prm, xj), dtype=float)
            except (VmecError, RuntimeError, jax.errors.JaxRuntimeError, FloatingPointError,
                    ValueError):
                return False  # no values here: the fit goes on
            history.append(np.r_[res.normal, res.pressure, res.sheet_current, vals])
            change, j = _largest_round_change(history, int(method.relabel_values_rounds))
            which = ("-" if j is None else ("B.n", "p", "K", "objective")[j] if j < 4 else f"row {j - 3}")
            problem._log(f"[normal_subspace] re-label round {len(history)}: B.n/p/K {res.normal:.4e}/"
                         f"{res.pressure:.4e}/{res.sheet_current:.4e}, objective {vals[0]:.6e}; largest change a "
                         f"round {change:.1e} ({which})")
            return f"values converged at {values_rtol:.0e}" if change <= values_rtol else False

        fit = cold_fit_in_rounds(fitted, params, field, x0=start, ftol=method.relabel_ftol,
                                 jacobian_ftol=method.relabel_ftol, max_nfev=method.relabel_max_nfev,
                                 rounds=method.relabel_rounds, slow_cost=1.0 - method.relabel_ftol, log=problem._log,
                                 values_converged=values_converged if values_rtol else None)
    except (VmecError, RuntimeError, np.linalg.LinAlgError, ValueError) as exc:
        problem._log(f"[normal_subspace] re-label failed: {exc}")
    finally:
        (model.with_boundary, model.coordinates, model.n_boundary,
         model.x_scale, model.x0, model._normal_subspace) = saved
        model._last_linearize = model._linearization = model._radius = None
    if fit is None:
        return False
    problem.stats["boundary_evaluations"] += int(fit.get("nfev", 0))
    problem.stats["linearizations"] += int(fit.get("njev", 0))
    cost_new = 0.5 * float(np.asarray(fit["rows"]) @ np.asarray(fit["rows"]))
    if boundary_only:  # the fit's own cost: the interface rows'
        r_old = np.asarray(old_sol["rows"], dtype=float)[:n_int]
        cost_old = 0.5 * float(r_old @ r_old)
    if not (cost_new < cost_old and problem._fits(fit, field)):
        problem._log(f"[normal_subspace] re-label kept the gauged fit (cost {cost_old:.4e} -> {cost_new:.4e})")
        return False
    st_new, mk_new, prm_new = fit["aux"]
    # The re-labelled point's rows and values before the reference moves: a fit that ended far from a root (a tokamak
    # start's 2.6-box step, cost 3.5e-5) can leave a state whose values' own equilibrium solve fails, which must keep
    # the gauged fit rather than end the run.
    try:
        res_new = model.boundary_residual(st_new, prm_new, field)
        rows_new = np.asarray(model._rows(st_new, prm_new, field))
        values_new = np.asarray(problem._rows(st_new, prm_new, xj))
    except (VmecError, RuntimeError, jax.errors.JaxRuntimeError, FloatingPointError) as error:
        problem._log(f"[normal_subspace] re-label: the re-labelled point has no values, kept the gauged fit: "
                     f"{str(error)[:200]}")
        return False
    # The weak-subspace curvature of an earlier gradient, in the basis before the reference moves.  Without it every
    # re-labelled point (relabel_every 1: every accepted step) re-measured the curvature, its 128 probes 470 s of a
    # 12 x 12 step's 690-885 s, and curvature_every never applied.  Rotated into the new basis as rebase() does: a
    # warm re-label moves the boundary little, and the memo is dropped where the subspace moved (projection leak).
    memo_old, Q_old = problem._curvature_memo, ns["state"].get("Q")
    try:
        ns["set_reference"](np.asarray(fit["x"], dtype=float)[:nb_full])
    except (np.linalg.LinAlgError, ValueError, FloatingPointError) as error:
        problem._log(f"[normal_subspace] re-label: no basis at the re-labelled boundary, kept the gauged fit: {error}")
        return False
    rest_new = rest if boundary_only else np.asarray(fit["x"], dtype=float)[nb_full:]
    x_new = np.r_[np.zeros(model.n_boundary), rest_new]
    values_old = np.asarray(old_sol["values"], dtype=float)
    new_sol = dict(fit, x=x_new, state=st_new, mask=mk_new, params=prm_new, rows=rows_new, values=values_new)
    # a converged fit in every coordinate is stationary in the gauge's too: its Jacobian is taken directly
    converged = fit.get("reason") == "ftol" and not boundary_only
    kept = _rotate_curvature_memo(problem, Q_old, ns["state"].get("Q"), values=values_new)
    _reset_solution(problem, key, new_sol, x_new, rebased=converged, keep_curvature=kept)
    try:
        problem._fit_jacobian(x, new_sol)
        ok = bool(np.all(np.isfinite(np.asarray(new_sol["values"], dtype=float))))
    except (VmecError, RuntimeError, TrialRejectedError) as exc:
        problem._log(f"[normal_subspace] linearization after the re-label failed: {exc}")
        ok = False
    if not ok:
        ns["set_reference"](b_full)
        problem._curvature_memo = memo_old  # the memo of the old basis, rotated to the restored point's as rebase does
        kept = _rotate_curvature_memo(problem, Q_old, ns["state"].get("Q"), values=old_sol.get("values"))
        _reset_solution(problem, key, old_sol, np.r_[np.zeros(model.n_boundary), rest], rebased=True,
                        keep_curvature=kept)
        problem._log("[normal_subspace] re-label reverted")
        return False
    problem._count("relabels")
    dv = np.asarray(new_sol["values"], dtype=float) - values_old
    # The optimizer holds the point's earlier values: a change it would read as a step's (above relabel_restart)
    # makes it restart from the point (vmex.core.optimize.minimize), so its line search compares against these.
    scale_v = np.maximum(np.abs(values_old), 1e-30)
    if float(np.max(np.abs(dv) / scale_v)) > method.relabel_restart:
        problem._restart_optimizer = True
    problem._log(f"[normal_subspace] re-label step {problem.accepted_step}: B.n/p/K "
                 f"{res_old.normal:.3e}/{res_old.pressure:.3e}/{res_old.sheet_current:.3e} -> "
                 f"{res_new.normal:.3e}/{res_new.pressure:.3e}/{res_new.sheet_current:.3e}; objective "
                 f"{values_old[0]:.6e} -> {new_sol['values'][0]:.6e}; largest row change "
                 f"{float(np.max(np.abs(dv[1:]))) if dv.size > 1 else 0.0:.2e}; {fit.get('reason')}, "
                 f"{fit.get('nfev')} evaluations, {fit.get('njev')} Jacobians, {time.time() - t0:.0f} s; "
                 f"{_cut_message(ns)}; curvature "
                 f"{'kept' if kept else 'not kept (shaping)' if _shaping(problem, values_new) else 'not kept'}")
    return True
