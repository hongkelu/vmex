"""The hard labelling of the three-term free boundary: normal-displacement unknowns only (``labelling="hard"``).

The interface rows of :class:`~vmex.core.freeboundary_three_terms.ThreeTermsModel` leave the boundary's poloidal
labelling nearly free: about half of the boundary coordinates ``b`` (RBC, ZBS) move the surface along itself.  The
tangential hold (``labelling="flat_arc"``) keeps the fit's own labelling with soft rows along those directions.  The
hard labelling removes them instead: the boundary is a reference surface displaced along its in-cut normal,

    (R, Z)(theta, phi) = (R, Z)_ref + delta(theta, phi) * (Z_theta, -R_theta)_ref,
    delta = sum_k d_k cos(m_k theta - n_k nfp phi),

projected (least squares on an oversampled grid) onto the truncated boundary series: ``b = b_ref + T d``, linear.
The labelling is the reference's, exactly: no label rows, no weight, no threshold.  ``d`` has one coordinate per R
mode (the boundary's (m, n) modes and (0, 0)), about half of ``b``.  The model's ``with_boundary`` becomes the
composite, so every Jacobian, pullback and gradient is taken through the parametrization by the chain rule.

:class:`~vmex.core.freeboundary_three_terms_problem.ThreeTermsFreeBoundaryProblem` freezes the reference at the
seed's own fit without labels (or at a restart's saved boundary), and at every accepted point moves it to the
accepted fit (:func:`rebase`, ``d = 0`` there), so the normal stays the surface's own as it deforms.  The rebase
itself is exact: the boundary does not move and no value changes.

What is known (a small QA case and an 8 x 8 X-point restart): the trials are smooth and fast (one polish round), but
a labelling that the fit does not re-optimize is not a gauge at finite resolution.  B.n and iota change with it, and
along an optimization the interface residual crept (B.n +28 % over 9 steps of the X-point restart, as with the
reference frozen).  It is kept as the exact alternative to the hold, to be compared on the same cases.
"""

from __future__ import annotations

import numpy as np

import jax.numpy as jnp


def _surface_grid(inp, max_mode):
    from .optimize import _dof_modes

    mpol, ntor, nfp = int(inp.mpol), int(inp.ntor), int(inp.nfp)
    theta = 2.0 * np.pi * np.arange(4 * mpol + 4) / (4 * mpol + 4)
    phi = 2.0 * np.pi * np.arange(4 * ntor + 4) / ((4 * ntor + 4) * nfp)
    modes = [(0, 0)] + list(_dof_modes(inp, max_mode))
    return theta, phi, modes, nfp


def normal_basis(inp, b_ref, max_mode):
    """``(T, scale)``: the boundary coordinates' change per normal-displacement coordinate at ``b_ref``, and the
    displacement coordinates' scales (each one's change of ``b``, in ``b``'s own ESS scales, has unit norm)."""
    import jax

    from .optimize import _ess_scale, boundary_arrays_from_x

    theta, phi, modes, nfp = _surface_grid(inp, max_mode)
    mpol, ntor = int(inp.mpol), int(inp.ntor)
    m, n = np.arange(mpol), np.arange(-ntor, ntor + 1) * nfp
    angle = m * theta[:, None, None] - n[:, None] * phi[:, None, None, None]  # (phi, theta, n, m)
    cos, sin = np.cos(angle), np.sin(angle)

    def surface(z):
        rc, zs = boundary_arrays_from_x(inp, z, max_mode, vary_major_radius=True)[:2]
        R, Z = jnp.sum(rc * cos, axis=(-2, -1)), jnp.sum(zs * sin, axis=(-2, -1))
        R_t, Z_t = jnp.sum(-m * rc * sin, axis=(-2, -1)), jnp.sum(m * zs * cos, axis=(-2, -1))
        return R, Z, R_t, Z_t

    b_ref = jnp.asarray(b_ref, dtype=float)
    _, _, R_t, Z_t = (np.asarray(a) for a in surface(b_ref))
    D = np.vstack([np.asarray(a).reshape(-1, b_ref.size)
                   for a in jax.jacfwd(lambda z: surface(z)[:2])(b_ref)])  # (2 grid, nb), linear in b
    th, ph = np.meshgrid(theta, phi)  # (phi, theta)
    basis = np.stack([np.cos(mm * th - nn * nfp * ph).ravel() for mm, nn in modes], axis=1)  # (grid, nd)
    N = np.vstack([Z_t.ravel()[:, None] * basis, -R_t.ravel()[:, None] * basis])
    T = np.linalg.lstsq(D, N, rcond=None)[0]
    ess = _ess_scale(inp, max_mode, 1.2, vary_major_radius=True)
    scale = 1.0 / np.linalg.norm(T / ess[:, None], axis=0)
    return T, scale


def gauge(model, b_ref):
    """Give ``model`` normal-displacement coordinates about the boundary ``b_ref`` (full boundary coordinates).

    The model's ``x0`` becomes ``d = 0`` (then any bootstrap-current values), its ``x_scale`` the displacements'
    scales and ``n_boundary`` their number; ``model._hard`` keeps the reference."""
    from .optimize import _ess_scale

    if getattr(model, "_hard", None) is not None:
        return model
    nb = model.n_boundary
    base_with_boundary = model.with_boundary
    base_coordinates = model.coordinates
    ess = _ess_scale(model.fixed, model.max_mode, 1.2, vary_major_radius=True)
    rest0, rest_scale = model.x0[nb:], model.x_scale[nb:]
    state = {}

    def set_reference(b):
        b = np.asarray(b, dtype=float)[:nb]
        T, scale = normal_basis(model.fixed, b, model.max_mode)
        state.update(b_ref=b, T=T, Tj=jnp.asarray(T), bj=jnp.asarray(b))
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
        """The full boundary coordinates of displacement coordinates ``x``."""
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
    model._hard = dict(state=state, set_reference=set_reference, to_b=to_b, nb_full=nb)
    return model


def gauge_at_start(model, start):
    """Gauge ``model`` at a restart's saved boundary ``start`` (full coordinates): returns its coordinates in the
    gauged model, ``d = 0`` and the rest unchanged."""
    nb = model.n_boundary
    gauge(model, np.asarray(start, dtype=float)[:nb])
    return np.r_[np.zeros(model.n_boundary), np.asarray(start, dtype=float)[nb:]]


def _reset_solution(problem, key, sol, x_new):
    """``sol`` in the new coordinates ``x_new``: its Jacobian, gradient, radius and the anchor dropped, the
    problem's compiled coordinate map rebuilt."""
    sol["x"] = x_new
    for k in ("J", "gradients", "radius"):
        sol.pop(k, None)
    problem._anchor = {}
    problem._cache = {key: sol}
    problem._last_exact_jacobian = None
    problem._curvature_memo = None  # in the old coordinates
    problem._build_coordinates()


def gauge_at_fit(problem, x):
    """Freeze the hard labelling at the fit of design ``x`` (the seed's, solved and polished without labels)."""
    model = problem.model
    key = np.asarray(x, dtype=float).tobytes()
    sol = problem._cache[key]
    nb = model.n_boundary
    full = np.asarray(sol["x"], dtype=float)
    gauge(model, full[:nb])
    _reset_solution(problem, key, sol, np.r_[np.zeros(model.n_boundary), full[nb:]])
    problem._log(f"[hard] labelling frozen at the seed's free fit: {model.n_boundary} shape coordinates "
                 f"(of {nb} boundary coordinates)")


def rebase(problem, x):
    """Move the reference of ``problem``'s gauged model to the fit of the accepted design ``x``, where ``d`` becomes
    0.  The fit's boundary is unchanged; the next gradient request re-linearizes the point in the new coordinates."""
    model = problem.model
    hard = model._hard
    key = np.asarray(x, dtype=float).tobytes()
    sol = problem._cache[key]
    nd_old = hard["state"]["T"].shape[1]
    rest = np.asarray(sol["x"], dtype=float)[nd_old:]
    hard["set_reference"](hard["to_b"](sol["x"]))
    _reset_solution(problem, key, sol, np.r_[np.zeros(model.n_boundary), rest])
