#!/usr/bin/env python
r"""Free-boundary single-stage coil optimization on sheet-current-free equilibria: the campaign driver.

This is the command-line driver of the full three-term single-stage cases (a case table, flags, restarts, saved
steps and a run record), not one of the flat, tested examples: the example of the same problem is
``single_stage_free_boundary_optimization_three_terms.py``, and ``tools/three_terms/`` holds the driver's analysis
tools (they take ``DRIVER ARGS...``).

Every trial is the free boundary that satisfies all three plasma-vacuum
interface conditions (B.n = 0, pressure balance and no sheet current), not a
VMEC + NESTOR solve, which balances only |B| and leaves the tangential field
jump free.  ``COIL_CASE`` selects the case, and the case and its settings are
parameters at the top of this file (the table below: seed, coils, limits,
targets and run settings); the design variables are the coil shapes and currents,
PHIEDGE and, with ``BOOTSTRAP``, the current spline values and CURTOR.
With ``BOOTSTRAP_IN_SOLVE`` (Redl) the current is instead solved with the
boundary, Redl's on every half-grid surface, and neither its values nor the
bootstrap-mismatch row enter the optimization.  A row holds the axis |B| at
``B0``, and where the case sets ``VACUUM_IOTA_FLOOR`` a row floors the vacuum
|iota| of the plasma boundary (``opt.vacuum_iota``).

The problem is :class:`vmex.ThreeTermsFreeBoundaryProblem`
(``from_loss(..., config=vj.ThreeTermsConfig(...))``): warm-started trial
boundaries and design gradients by the implicit function theorem of the
boundary fit, without recompiling when the coils or plasma parameters change.

    COIL_CASE=qa4-beta-merc python single_stage_free_boundary_optimization_three_term.py --modes 8 8 --ns 51 \
        --output runs/three-term-qa4

The flags are what differs from one launch to the next: ``--output``, ``--steps``, ``--modes``, ``--ns``,
``--labelling``, ``--restart`` and ``--seed-run``, and the method's step control (``--trust-max``, ``--shaping``).

The single-stage method is :class:`vmex.ThreeTermsMethod` at its defaults (hybrid polish, exact gradient with the
fit's curvature on its weak subspace, exact first-order trial starts, a trust region with the constraint-model test);
``--method gauss_newton`` runs the earlier Gauss-Newton method.  While the constraint violation is at least 0.1 the
box is 3 (``--shaping 0.1:3``, the method's default; ``--shaping none`` turns the shaping phase off), and the trust
box's cap is 0.25 (``--trust-max``).  The trials' equilibria are solved to ``SOLVE_FTOL`` (the certification sets their accuracy).

The boundary's labelling is ``flat_arc`` by default: the tangential hold, its label rows at weight 3e-2 on the fit's
flat directions of normal share below 0.1, set again at every accepted point (``--label-weight``,
``--label-normal-share``; weight 0: no rows).  ``--labelling hard`` fits normal displacements only, the reference
moved to the fit at every accepted point; ``--labelling equal_arc`` is the control and ``--labelling
equal_arc_follow`` the control's rows held at the last accepted point.  The Mercier, clearance and mirror rows are
smooth for all (``MERCIER_SMOOTH``, ``CLEARANCE_SMOOTH``, ``MIRROR_SMOOTH``).

``--fixed-boundary`` runs the fixed-boundary arm of the same case: the boundary modes are design variables, every
trial is the fixed-boundary equilibrium, and the coils hold the boundary through the total-field B.n
(``FIXED_NORMAL_FIELD_WEIGHT``, ``FIXED_NORMAL_FIELD_LIMIT``); seed, coils, target, rows and limits are the free arm's,
and ``metrics.jsonl`` logs the three interface conditions of its coils as diagnostics.  ``--save-every N`` saves the
coils, WOUT and deck every N accepted steps.

``--seed-run <run>`` starts from another run's calibrated deck and fitted
coils; ``--restart <run>`` continues a saved run, on another ``--ns`` too.
``run.json`` records the parameters of the run; ``metrics.jsonl`` holds the three interface residuals (``bn``,
``pressure_balance``, ``sheet_current``), each step's trial and boundary-fit
counts and the peak GPU memory.
"""

import argparse
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import time

import numpy as np

# JAX, ESSOS and VMEX are imported inside the functions, so that main() can set JAX_ENABLE_X64 and
# JAX_PLATFORMS before the first JAX import.

# ---- cases -----------------------------------------------------------------------------------------------------------
# COIL_CASE selects the case. The values are ellipse5's; the blocks after them override them per case.
# The settings are decided in this order, a later stage overriding an earlier one:
#   1. the defaults (ellipse5's);
#   2. the case (the CASE blocks);
#   3. "-tok": the near-axisymmetric seed and its Ohmic current;
#   4. the variant, "-merc" or "-jbs";
#   5. the aspect, "-A<aspect>": seed and aspect band;
#   6. COIL_LIMIT_FACTORS: the coil limits that follow the aspect band and the clearance;
#   7. the recipe case (the full COIL_CASE): beta, bootstrap, the current's treatment and run settings.
# The current's treatment, from its four flags. CURRENT_CONSTRAINT or FIXED_CURRENT switch BOOTSTRAP_IN_SOLVE off.
#   BOOTSTRAP off                         the deck's current is an input: no design variable, no mismatch row
#   BOOTSTRAP, BOOTSTRAP_IN_SOLVE (Redl)  solved with every boundary fit: no design variable, no mismatch row
#   BOOTSTRAP, CURRENT_CONSTRAINT         design variables (knot values and CURTOR), held by the mismatch row
#   BOOTSTRAP, FIXED_CURRENT              held at the seed's or the restart's: no design variable, no mismatch row
# BOOTSTRAP with none of the other three, or BOOTSTRAP_IN_SOLVE with the DKX model, runs as CURRENT_CONSTRAINT.
DATA = Path(__file__).resolve().parents[1] / "data"


def parse_case(name):
    """Split a case name ``<base>[-tok][-A<aspect>][-merc|-jbs]`` into ``(base, aspect, variant)``.

    The suffixes are read from the end of the name:

    - the variant, "-merc" or "-jbs" ("" without one), runs the case with a Mercier floor or a bootstrap-current
      term (``MERCIER_FLOOR``, ``CURRENT_IOTA_WEIGHT``), e.g. qa4-beta-merc;
    - the aspect, the number after the last "-A" (None without one), moves a seeded case to that aspect ratio:
      seed, aspect band +-0.1 and the coil limits that follow it, e.g. qi6-beta-A8;
    - "-tok" is not split off.  It stays at the end of the base, where the case blocks read it.

    An aspect of 0 is returned but its "-A0" stays in the base.
    """
    variant = next((v for v in ("-merc", "-jbs") if name.endswith(v)), "")
    name = name.removesuffix(variant)
    aspect = float(name.rsplit("-A", 1)[1]) if "-A" in name else None
    return (name.rsplit("-A", 1)[0] if aspect else name), aspect, variant


COIL_CASE = os.environ.get("COIL_CASE", "ellipse5")  # the full name
CASE, ASPECT, VARIANT = parse_case(COIL_CASE)        # CASE: the name without its aspect and variant suffixes
MU0 = 4e-7 * np.pi                 # T m / A
RESOLUTION = (8, 8, 51)            # MPOL, NTOR, NS of the optimization solves
GRID = (64, 64)                    # NTHETA, NZETA
EQUILIBRIUM_FTOL = 1e-15
# Force tolerance of every equilibrium of the optimization (the model's trials, the vacuum-iota rows): the Newton
# certification of each solve sets its accuracy, so the forward iteration need not reach 1e-15; 1e-13 gave the same
# results as 1e-10 in the tokamak-start runs.
SOLVE_FTOL = 1e-10
QA_SURFACES = tuple(i / 10 for i in range(1, 11))
INPUT_FILE = DATA / "input.rotating_ellipse_nfp2"
COILS_FILE = DATA / "ESSOS_coils_ellipse5.json"
BETA_DEFINITION = "volume"         # BETA is <beta>; "axis": WOUT betaxis
B0 = 1.0                           # T: |B| on the magnetic axis (opt.axis_field_strength), the seed's and a row
FREE_PHIEDGE = True                # free arm: PHIEDGE is a design variable (False: fixed PHIEDGE)
FREE_COIL_CURRENTS = True          # every base-coil current is a design variable, with no bounds
COIL_CURRENT_STEP = 0.06           # coordinate scale of the relative coil-current change

# Run settings; the recipe cases set theirs after the case table.
BETA = 0.0                         # plasma beta (BETA_DEFINITION), a fraction
PRESSURE_SHAPE = (1.0, -1.0)       # pressure ~ this power series in s (AM), scaled to BETA
BOOTSTRAP = False                  # kinetic profiles and a self-consistent bootstrap current (needs BETA > 0)
# The current is an input, as in VMEC (CURRENT_KNOTS values and CURTOR are design variables), held self-consistent
# by a constraint row, instead of solved with every equilibrium (BOOTSTRAP_IN_SOLVE).
CURRENT_CONSTRAINT = False
FIXED_CURRENT = False              # hold the current (the restart's) fixed: no design variable, no bootstrap row
COIL_FIT = True                    # refit the coils to the finite-beta seed (False: COILS_FILE as given)
COIL_POINT_ROWS = False            # a coil-limit row per sample point instead of each coil's extreme
SAVE_EVERY = 1                     # accepted steps between saved coils, WOUT and deck
MAX_ITERATIONS = None              # VMEC iteration cap of every solve (None: the deck's)
# Virtual-casing grid points per field period, each angle. Its singular quadrature (NT, NP) is
# (4 nfp VC_GRID, 2 VC_GRID), 384 x 96 for nfp 2 (grid x grid leaves a ~3e-4 tangential plasma-field error; see
# ThreeTermsModel).
VC_GRID = int(os.environ.get("VC_GRID", 48))
CHUNK = 4                          # Jacobian columns per batch (memory)
BOUNDARY_FTOL = 1e-3               # relative cost change at which a trial's boundary steps stop
# A trial is accepted when its free boundary converges (ThreeTermsMethod.reject_unconverged rejects a fit its polish
# could not converge). BOUNDARY_MAX_RESIDUAL (environment, e.g. 1e-3) adds an optional cap on any interface RMS
# (B.n, pressure balance or K, over |B|) of a trial's warm fit; off by default: at 6 x 6 modes a converged boundary
# keeps K ~ 1e-3 from truncation, and a 1e-3 cap rejected most trials there (steps shrank to 1e-6 .. 1e-9).
BOUNDARY_MAX_RESIDUAL = float(os.environ["BOUNDARY_MAX_RESIDUAL"]) if os.environ.get("BOUNDARY_MAX_RESIDUAL") else None
START_MAX_RESIDUAL = 0.05          # the same for a restart's saved boundary, polished rather than re-fitted (on a finer
#                                    grid it starts above the trials' cap; a 20 x 20 cold fit does not fit a 32 GB GPU)
OPTIMIZER_FTOL = 1e-10
KKT_ACTIVE = 1e-3                  # step log: a scaled constraint row this close to its bound counts as active
PHIEDGE_STEP = 0.05                # coordinate scale of the relative PHIEDGE change
REGRID_MIN_ITERATIONS = 60000      # least VMEC iteration cap of a restart on another radial grid (radial_regrid)

# BOOTSTRAP: Landreman-Buller-Drevlak kinetic profiles ne ~ 1 - s^5, Te = Ti ~ 1 - s, at the
# beta and collisionality of a Helios-like reactor (n T ~ B^2 and nu* ~ n R / T^2 held), and a
# self-consistent bootstrap current: CURRENT_KNOTS spline values (the last one fixed) and CURTOR
# are design variables, and the mismatch sum_j R_j^2 against the BOOTSTRAP_MODEL current (Redl
# or DKX, in Redl's normalized form) is held under REDL_TOLERANCE. The seed's Picard loop is Redl's.
# DKX: the current is a line segment through a value on every half-mesh surface (those values,
# the axis one and CURTOR are design variables), its seed DKX's on the same surfaces. With
# FIXED_CURRENT it is no design variable and no row: the restart's current is held fixed.
REACTOR_R0, REACTOR_B0, REACTOR_N0, REACTOR_T0 = 8.0, 6.0, 1.5e20, 15.0e3   # m, T, 1/m^3, eV
PRESSURE_SHAPE = (1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 1.0)   # (1 - s)(1 - s^5), the power series in s of ne Te
REDL_N_LAMBDA, REDL_TOLERANCE = 32, 1e-3  # the Redl rows are every VMEC half-grid surface (redl_surfaces)
REDL_RMS = False  # constrain sqrt(redl) <= sqrt(REDL_TOLERANCE) for a non-vanishing gradient near 0
PICARD_ITERATIONS, PICARD_TOLERANCE, PICARD_RELAX = 10, 1e-3, 1.0
BOOTSTRAP_BETA_STEP = 0.01        # a larger BETA is ramped in with its bootstrap current, in steps of at most this
OHMIC_CURRENT = None              # set (A): the seed ramp's prescribed current, blended into the bootstrap one
CURRENT_KNOTS, CURRENT_STEP = 8, 0.05   # step relative to the largest knot value and to |CURTOR|
# Redl cases: the current is no design variable but solved with every equilibrium (ThreeTermsModel
# bootstrap=, both arms), Redl-self-consistent on every half-grid surface, with I'(0) = 0 (a quasisymmetric bootstrap
# current density vanishes on the axis with the trapped fraction, f_t ~ eps^(1/2)).
BOOTSTRAP_IN_SOLVE = False
SEED = None                        # (nfp, aspect, b / a_eff): rotating ellipse replacing the deck's boundary
HELICITY = (1, 0)                  # quasisymmetry (M, N); None minimizes the constructed QI residual
TARGET_NAME = "QA"
QI_SURFACES = tuple(i / 5 for i in range(1, 6))
QI_OPTIONS = dict(mboz=12, nboz=12, nphi=61, nalpha=18, n_bounce=21)  # examples/optimization/QI_optimization.py
MIRROR_LIMIT, MIRROR_MARGIN = None, 0.001  # upper limit on the edge mirror ratio (Bmax - Bmin) / (Bmax + Bmin)
BOOTSTRAP_MODEL = "redl"          # "dkx": the DKX kinetic <j.B> replaces Redl in the self-consistency row
DKX_COLLISION_OPERATOR = 0        # momentum-conserving Fokker-Planck; DKX's rows are every half-mesh surface

# Physical targets, imposed as hard inequalities.
IOTA_FLOOR, IOTA_MARGIN = 0.41, 0.0005
IOTA_CEILING = None                # upper limit on max |iota|
IOTA_EDGE = False                  # True: floor and ceiling also bound the edge iotaf
VACUUM_IOTA_FLOOR = None           # set: floor on the vacuum |iota| (no pressure or current) of the plasma boundary
MERCIER_FLOOR = None               # set: floor on min DMerc of the surfaces s >= MERCIER_S_MIN (edge excluded)
# DMerc is inaccurate near the magnetic axis; Landreman et al. (2026, arXiv:2606.19523) take its minimum over s > 0.2.
MERCIER_S_MIN = 0.2
# Margin of the Mercier floor. SLSQP holds a row only to its tolerance: DMerc stays strictly positive (and its
# value near the floor changes with resolution, so a design held closer can lose it there).
MERCIER_MARGIN = 0.02
# Smooth rows.  A hard extreme (the smallest DMerc, the nearest coil-plasma pair, the largest |B|) switches the
# surface or point it reads within a short step while its gradient sees only the one it reads now, and at a bound
# several of them tie: the gradient is then wrong at every step size.  So the Mercier floor is held on MERCIER_BANDS
# radial bands, in each DMerc averaged with weights exp(-DMerc / MERCIER_SMOOTH) (smooth_d_merc), the coil-plasma
# clearance is the distances' mean weighted by exp(-d / CLEARANCE_SMOOTH), and the mirror ratio's Bmax, Bmin are
# |B| averaged with weights exp(+-|B| / MIRROR_SMOOTH).
MERCIER_SMOOTH, MERCIER_BANDS = 0.01, 4
CLEARANCE_SMOOTH = 5e-4             # m
MIRROR_SMOOTH = 5e-4                # T
CURRENT_IOTA_WEIGHT = 0.0          # > 0: the loss adds w/2 iota_I^2 (current_iota), shrinking the bootstrap current
ASPECT_RANGE = (4.9, 5.1)
RADIUS_TARGET, RADIUS_TOLERANCE, RADIUS_MARGIN = 1.0, 0.01, 0.001
B_AXIS_TOLERANCE, B_AXIS_MARGIN = 1e-3, 1e-4  # T, the band of the axis |B| row about B0

# Coils and their hard engineering limits.
COIL_ORDER, N_SEGMENTS = 16, 256
COIL_STEP = 0.05                   # coordinate scale of the coil Fourier modes
LENGTH_LIMIT = 5.0                 # m, each independent coil
# Set: the limits follow the widest plasma allowed, a = R / aspect_min, and the clearance d:
# LENGTH_LIMIT = c_L 2 pi (a + d), CURVATURE_LIMIT = c_k / (a + d), MSC_LIMIT = c_m / (a + d)^2.
COIL_LIMIT_FACTORS = None          # (c_L, c_k, c_m)
COIL_FIT_MAXITER = 200             # L-BFGS-B iterations of the free arm's finite-beta coil refit
# Finite-beta seed coil refit: B.n/|B| unit and penalty weight of the scaled coil rows.
COIL_FIT_NORMAL_SCALE, COIL_FIT_WEIGHT = 1.0e-3, 1.0e3
# The refit repeats with ten times the weight until no scaled coil row is below -COIL_FIT_SLACK (at most
# COIL_FIT_ROUNDS fits): the optimizer starts with the coil limits met to 2%.
COIL_FIT_SLACK, COIL_FIT_ROUNDS = 0.02, 5
COIL_FIT_GRID = (37, 32)           # NPHI, NTHETA of the seed's plasma-vacuum interface in the coil refit
COIL_FIT_BOX = 5.0                 # coil refit: largest change of a coil Fourier mode, in units of COIL_STEP
SURFACE_GRID = (61, 64)            # NPHI, NTHETA of the plasma boundary in the coil-plasma clearance
CURVATURE_LIMIT = 5.0              # 1/m, everywhere along each coil
MSC_LIMIT = 5.0                    # 1/m^2, each coil
COIL_DISTANCE_LIMIT = 0.15         # m, including symmetry copies
COIL_SURFACE_DISTANCE_LIMIT = 0.20 # m, to the current plasma boundary
# Interior margins of the sampled constraints; endpoint checks use the limits.
CURVATURE_MARGIN, MSC_MARGIN, LENGTH_MARGIN, DISTANCE_MARGIN = 0.10, 0.02, 1e-5, 0.001

if CASE == "ellipse5-beta7":
    # Helios-like: a low iota floor, BETA on axis, the bootstrap current supplying the rest of the transform.
    BETA_DEFINITION = "axis"
    IOTA_FLOOR = 0.16
    # damped: the current dominates iota (bootstrap.self_consistent_bootstrap)
    PICARD_ITERATIONS, PICARD_RELAX = 30, 0.5
elif CASE in ("qa3", "qh", "qi"):
    COILS_FILE = DATA / f"ESSOS_coils_{CASE.replace('-', '_')}.json"
    COIL_ORDER = 8
    LENGTH_LIMIT, CURVATURE_LIMIT, MSC_LIMIT = 3.5, 8.0, 10.0
    COIL_DISTANCE_LIMIT, COIL_SURFACE_DISTANCE_LIMIT = 0.08, 0.15
    if CASE == "qa3":
        SEED, IOTA_FLOOR, ASPECT_RANGE = (3, 6.0, 0.5), 0.41, (5.9, 6.1)
    elif CASE == "qh":
        SEED, HELICITY, TARGET_NAME, ASPECT_RANGE = (4, 6.0, 0.9), (1, -1), "QH", (5.9, 6.1)
        IOTA_FLOOR = 1.1           # between the iota = 1 and 8/7 resonances
    else:
        SEED, HELICITY, TARGET_NAME, ASPECT_RANGE, MIRROR_LIMIT = (4, 8.0, 0.5), None, "QI", (7.9, 8.1), 0.21
        IOTA_FLOOR = 0.51          # above the iota = 1/2 resonance
elif CASE.removesuffix("-tok") in ("qa4-beta", "qi6-beta", "qh4-beta"):
    # Finite-beta, self-consistent bootstrap cases (Redl for the QA and QH, DKX for the QI), 4 order-12 coils per
    # half period (qh4-beta: the 3 QH coils).
    COILS_FILE = DATA / f"ESSOS_coils_{CASE.replace('-', '_') if CASE != 'qh4-beta' else 'qh'}.json"
    # (1.8, 2.5, 1.2): mid-range of Wechsung et al. (2022), Jorge et al. (2023) and Wiedman et al. (2024)
    COIL_ORDER, COIL_LIMIT_FACTORS = 12, (1.8, 2.5, 1.2)
    COIL_FIT_MAXITER = 3000  # at 200 the qa4-beta refit left B.n/|B| ~3e-3 and the first free solve could fail
    PICARD_ITERATIONS, PICARD_RELAX, BOOTSTRAP_BETA_STEP = 30, 0.5, 0.005
    # The total iota floor bounds the half-mesh surfaces and the edge; R0 is held to 1 mm.
    IOTA_EDGE, RADIUS_TOLERANCE, RADIUS_MARGIN = True, 1e-3, 1e-4
    if CASE.startswith("qa4-beta"):
        SEED, IOTA_FLOOR, ASPECT_RANGE = (2, 4.0, 0.5), 0.27, (3.5, 4.5)
        # The bootstrap current can carry the whole transform of an axisymmetric boundary, so its vacuum iota is
        # floored too, at LBD22's optimized QA (0.23): the boundary keeps its stellarator shaping.
        VACUUM_IOTA_FLOOR = 0.23
        COIL_DISTANCE_LIMIT, COIL_SURFACE_DISTANCE_LIMIT = 0.10, 0.20
        BOOTSTRAP_IN_SOLVE = True
    elif CASE.startswith("qh4-beta"):
        SEED, HELICITY, TARGET_NAME, ASPECT_RANGE = (4, 6.0, 0.9), (1, -1), "QH", (5.9, 6.1)
        IOTA_FLOOR = 1.1           # between the iota = 1 and 8/7 resonances, as qh
        COIL_DISTANCE_LIMIT, COIL_SURFACE_DISTANCE_LIMIT = 0.08, 0.15
        BOOTSTRAP_IN_SOLVE = True
    else:
        SEED, HELICITY, TARGET_NAME, ASPECT_RANGE, MIRROR_LIMIT = (4, 6.0, 0.7), None, "QI", (5.9, 6.1), 0.21
        # Stellaris (Lion et al. 2025): iota 0.86 on axis to 0.98 at the edge, below the 4/4 islands
        IOTA_FLOOR, IOTA_CEILING, BOOTSTRAP_MODEL = 0.86, 0.98, "dkx"
        COIL_DISTANCE_LIMIT, COIL_SURFACE_DISTANCE_LIMIT = 0.08, 0.15
elif CASE == "qiw7x-beta":
    # QI from W7-X: the standard configuration's boundary scaled to R0 = 1 m (examples/data/input.qiw7x_beta2p5, the
    # pressure shape of simsopt's finite-beta W7-X deck, zero net current), and our own stage-two coils for it at
    # 2.5 % beta: 5 per half period, order 12, fitted by a stage-two coil optimization (not in this repository)
    # under Gil et al. (2026) Stellaris No.1 limits scaled with the minor radius, length and curvature 1.5x, mean
    # squared curvature 2x, no force limit (B.n/|B| 0.28 % mean on the seed).
    INPUT_FILE, COILS_FILE, PRESSURE_SHAPE = DATA / "input.qiw7x_beta2p5", DATA / "ESSOS_coils_qiw7x_beta.json", (
        1.0, -79317.3617 / 50000, 29317.3617 / 50000)
    COIL_ORDER, HELICITY, TARGET_NAME, ASPECT_RANGE = 12, None, "QI", (10.65, 10.85)
    # W7-X's iota 0.87 on axis to 0.95 at the edge, between the 5/6 and 5/5 islands
    IOTA_FLOOR, IOTA_CEILING = 0.84, 0.99
    # Working limits, not tight ones: those coils as the driver samples them (768 points per coil; the fit's 120
    # missed peaks), with room: largest curvature 38.6 /m, coil-coil 0.047 m; the coil-plasma distance 25 % below
    # the fit's 0.099 m, the hardest coil limit to hold.
    LENGTH_LIMIT, CURVATURE_LIMIT, MSC_LIMIT = 2.79, 40.0, 120.0
    COIL_DISTANCE_LIMIT, COIL_SURFACE_DISTANCE_LIMIT = 0.045, 0.075
elif CASE != "ellipse5":
    raise ValueError(f"unknown COIL_CASE {CASE!r}")
if CASE.endswith("-tok"):
    # A circular tokamak with a 1% helical ripple b / a (TOK_RIPPLE), as vmex examples/data/input.minimal_seed_nfp*.
    # It has no vacuum transform: an Ohmic current of about the final bootstrap current carries the beta ramp.
    SEED = (SEED[0], SEED[1], float(os.environ.get("TOK_RIPPLE", "0.01")))
    # Same sign as the bootstrap current it hands over to (negative for the (1, -1) QH), so the blend
    # never passes through zero current, where the seed has no transform.
    OHMIC_CURRENT = 1.0e5 if CASE.startswith("qa4-beta") else -6.0e4 if CASE.startswith("qh4-beta") else 6.0e4
if VARIANT == "-merc":
    MERCIER_FLOOR = 0.0
elif VARIANT == "-jbs":
    CURRENT_IOTA_WEIGHT = 1e-2     # w/2 iota_I^2 ~ 5e-4 at the seed's iota_I ~ 0.3, the size of the QA term late on
REDL_HELICITY = 0 if HELICITY is None else HELICITY[1]  # Redl's quasisymmetry N (simsopt convention)
# SLSQP's first step has an identity Hessian, so it grows with the target residual, which starts near 1 for
# a QH or QI seed (|q| ~ 1.6) against ~0.3 for a QA one; their design coordinates are scaled down, as the
# fixed arm scales its seeded boundary steps (0.1 -> 0.02).
DESIGN_STEP_SCALE = 1.0 if TARGET_NAME == "QA" else 0.2
if ASPECT:
    SEED, ASPECT_RANGE = (SEED[0], ASPECT, SEED[2]), (ASPECT - 0.1, ASPECT + 0.1)
if COIL_LIMIT_FACTORS is not None:
    _radius = RADIUS_TARGET / ASPECT_RANGE[0] + COIL_SURFACE_DISTANCE_LIMIT
    LENGTH_LIMIT = COIL_LIMIT_FACTORS[0] * 2 * math.pi * _radius
    CURVATURE_LIMIT, MSC_LIMIT = COIL_LIMIT_FACTORS[1] / _radius, COIL_LIMIT_FACTORS[2] / _radius**2
# The recipe cases: 2.5% beta with the bootstrap current, a coil-limit row per sample point.
if COIL_CASE == "qiw7x-beta-merc":  # zero net current, as W7-X: no bootstrap row
    BETA, COIL_POINT_ROWS, SAVE_EVERY, MAX_ITERATIONS = 0.025, True, 5, 60000
    DESIGN_STEP_SCALE, MERCIER_MARGIN = 1.0, 0.1
# The fixed-boundary arm (--fixed-boundary): the boundary modes join the design variables, the equilibrium is the
# fixed-boundary one, and the coils hold the boundary as a flux surface of the TOTAL field (B_coils + B_plasma, the
# plasma's by virtual casing on every trial), upstream's finite-beta single stage: a loss term
# FIXED_NORMAL_FIELD_WEIGHT / 2 rms(B.n/|B|)^2 and a row rms(B.n/|B|) <= FIXED_NORMAL_FIELD_LIMIT (the values of the
# campaign's fixed arm).  Seed, coils, target, rows, coil limits and SLSQP are the free arm's.
FIXED_NORMAL_FIELD_WEIGHT, FIXED_NORMAL_FIELD_LIMIT = 1.0e3, 8e-3
FIXED_BOUNDARY_STEP = 0.1          # boundary design step, times the ESS scale (alpha 1.2) and DESIGN_STEP_SCALE
RECIPE = COIL_CASE.replace("-tok", "")  # the tokamak-seed variant of a recipe case runs its recipe
if RECIPE in ("qa4-beta", "qa4-beta-merc", "qh4-beta-A8-merc", "qi6-beta-A8", "qi6-beta-A8-merc"):
    BETA, BOOTSTRAP, COIL_POINT_ROWS, SAVE_EVERY = 0.025, True, True, 5
    if RECIPE in ("qa4-beta", "qa4-beta-merc"):
        VACUUM_IOTA_FLOOR, IOTA_CEILING, CURRENT_CONSTRAINT = 0.31, 0.495, True
        COIL_SURFACE_DISTANCE_LIMIT = 0.15  # 25 % below the 0.20 m its coil limits are scaled with
    elif RECIPE == "qh4-beta-A8-merc":
        DESIGN_STEP_SCALE, MAX_ITERATIONS, CURRENT_CONSTRAINT, MERCIER_MARGIN = 1.0, 20000, True, 0.1
        # Gil et al. (2026) Table III scaled to R0 = 1 m, its length per half period over the three coils
        LENGTH_LIMIT, CURVATURE_LIMIT, MSC_LIMIT = 2.81, 10.0, 13.5
        COIL_SURFACE_DISTANCE_LIMIT = 0.11  # 25 % below the case's 0.15 m: the hardest coil limit to hold
    else:
        DESIGN_STEP_SCALE, MAX_ITERATIONS, FIXED_CURRENT = 1.0, 60000, True
        # Gil et al. (2026) Table IV scaled to R0 = 1 m, its length per half period over the four coils
        LENGTH_LIMIT, CURVATURE_LIMIT, MSC_LIMIT = 2.56, 19.9, 48.4
        if VARIANT == "-merc":
            MERCIER_MARGIN = 0.1
if BOOTSTRAP and not BETA > 0:
    raise ValueError("BOOTSTRAP needs BETA > 0")
if FIXED_CURRENT and not BOOTSTRAP:
    raise ValueError("FIXED_CURRENT needs BOOTSTRAP")
if CURRENT_CONSTRAINT or FIXED_CURRENT:
    BOOTSTRAP_IN_SOLVE = False
# Sample points of the coil limits. They follow the case's COIL_ORDER, so they are set after the case blocks.
CURVATURE_POINTS = max(512, 64*COIL_ORDER)
DISTANCE_POINTS = max(128, 16*COIL_ORDER)

RECORDED_PARAMETERS = (  # run.json: the settings of the run (restart_input reads FIXED_CURRENT alone)
    "COIL_CASE", "RESOLUTION", "BETA", "BOOTSTRAP", "CURRENT_CONSTRAINT", "FIXED_CURRENT", "BOOTSTRAP_IN_SOLVE",
    "COIL_FIT", "COIL_POINT_ROWS", "SAVE_EVERY", "MAX_ITERATIONS", "VC_GRID", "CHUNK", "SOLVE_FTOL",
    "BOUNDARY_FTOL", "BOUNDARY_MAX_RESIDUAL", "DESIGN_STEP_SCALE", "IOTA_FLOOR", "IOTA_CEILING",
    "VACUUM_IOTA_FLOOR", "ASPECT_RANGE", "CURRENT_IOTA_WEIGHT", "MERCIER_FLOOR", "MERCIER_MARGIN", "CURRENT_KNOTS",
    "COILS_FILE", "LENGTH_LIMIT", "CURVATURE_LIMIT", "MSC_LIMIT", "REDL_TOLERANCE", "REDL_RMS")


# ---- seeds, targets and restarts -------------------------------------------------------------------------------------
def seed_input():
    """The case's fixed-boundary seed at the optimization resolution.

    With ``SEED = (nfp, aspect, ratio)`` the boundary is the rotating ellipse
    R = R0 + a cos(theta) - b cos(theta + nfp phi), Z = a sin(theta) + b sin(theta + nfp phi)
    with a^2 - b^2 = (R0 / aspect)^2, b = ratio R0 / aspect and PHIEDGE for B0 ~ 1 T;
    otherwise it is ``INPUT_FILE``'s. ``finite_beta_input`` then calibrates PHIEDGE.
    """
    import vmex as vj

    mpol, ntor, ns = RESOLUTION
    inp = vj.VmecInput.from_file(INPUT_FILE)
    if SEED is not None:
        inp = replace(inp, nfp=SEED[0])
    inp = inp.change_resolution(mpol=mpol, ntor=ntor, ntheta=GRID[0], nzeta=GRID[1])
    if SEED is not None:
        _, aspect, ratio = SEED
        minor = RADIUS_TARGET / aspect
        rbc, zbs = np.zeros_like(inp.rbc), np.zeros_like(inp.zbs)
        rbc[ntor, 0] = RADIUS_TARGET
        rbc[ntor, 1] = zbs[ntor, 1] = minor * np.sqrt(1.0 + ratio**2)
        rbc[ntor - 1, 1], zbs[ntor - 1, 1] = -ratio * minor, ratio * minor
        inp = replace(inp, rbc=rbc, zbs=zbs, phiedge=np.pi * minor**2)
    return replace(inp, ns_array=np.array([ns]), ftol_array=np.array([EQUILIBRIUM_FTOL]), lfreeb=False)


def target_residual():
    """Residual vector of the case's target: quasisymmetry of ``HELICITY``, or constructed QI."""
    from vmex import optimize as opt
    from vmex.core.qi import ConstructedQIResidual

    if HELICITY is None:
        return ConstructedQIResidual(np.asarray(QI_SURFACES), **QI_OPTIONS)
    return opt.QuasisymmetryRatioResidual(np.asarray(QA_SURFACES), *HELICITY)


def finite_beta_input(inp, beta, device, am=(1.0, -1.0)):
    """Give ``inp`` a pressure p ~ ``am`` (power series in s, default 1 - s) whose fixed-boundary seed has ``beta``.

    ``BETA_DEFINITION`` "volume": ``beta`` is <beta>; "axis": WOUT ``betaxis``.
    The pressure is ramped in with hot restarts, then three corrections rescale
    PHIEDGE until the axis |B| (``opt.axis_field_strength``) is ``B0``, and the
    pressure to ``beta``. Returns the input and the last fixed-boundary solve.
    """
    from vmex import optimize as opt

    axis = BETA_DEFINITION == "axis"
    b0 = B0
    # The starting pressure scale; 2 MU0 is mu0 times 2, from beta = 2 mu0 p / B^2.  The corrections below set beta.
    pressure = beta * b0**2 / (2 * MU0) if axis else beta / MU0
    shape = np.zeros_like(np.asarray(inp.am, dtype=float))
    shape[: len(am)] = am
    inp = replace(inp, am=shape)
    fixed = None
    ramp = (0.25, 0.5, 0.75, 1.0) if beta > 0 else (1.0,)
    for index in range(len(ramp) + 3):
        if index < len(ramp):
            inp = replace(inp, pres_scale=ramp[index] * pressure)
        else:
            # beta ~ p / PHIEDGE^2 at fixed shape, so a flux rescale carries its pressure along
            measured = float(fixed.wout.betaxis if axis else fixed.wout.betatotal)
            flux = b0 / float(opt.axis_field_strength(fixed.state, fixed.runtime))
            inp = replace(inp, phiedge=float(inp.phiedge) * flux,
                          pres_scale=inp.pres_scale * flux**2 * (beta / measured if beta > 0 else 1.0))
        fixed = opt.solve_equilibrium(inp, initial_state=None if fixed is None else fixed.state, device=device,
                                      raise_on_max_iterations=True, polish_force_balance=False, hot_restart_m0="shift")
    w = fixed.wout
    print(f"PRES_SCALE = {inp.pres_scale:.6e} Pa, PHIEDGE = {float(inp.phiedge):.6f} Wb: betaxis = "
          f"{float(w.betaxis):.4%}, <beta> = {float(w.betatotal):.4%}, axis |B| = "
          f"{float(opt.axis_field_strength(fixed.state, fixed.runtime)):.5f} T")
    return inp, fixed


def redl_surfaces():
    """Surfaces of the Redl self-consistency check: every VMEC half-grid surface s = (j - 1/2) / (ns - 1) at the
    run's ns, as simsopt's ``RedlGeomVmec``."""
    ns = int(RESOLUTION[2])
    return (np.arange(1, ns) - 0.5) / (ns - 1)


def redl_profiles(inp):
    """The kinetic profiles of ``bootstrap_input`` for a deck's calibrated pressure, and their Redl mismatch."""
    from vmex.core.bootstrap import ELEMENTARY_CHARGE, KineticProfiles, RedlBootstrapMismatch

    r0, b0 = float(inp.rbc[inp.ntor, 0]), B0
    t0 = REACTOR_T0 * (b0 / REACTOR_B0) ** (2 / 3) * (r0 / REACTOR_R0) ** (1 / 3)
    n0 = REACTOR_N0 * (b0 / REACTOR_B0) ** (4 / 3) * (REACTOR_R0 / r0) ** (1 / 3)
    scale = float(inp.pres_scale) / (2 * ELEMENTARY_CHARGE * n0 * t0)
    n0, t0 = n0 * scale ** (2 / 3), t0 * scale ** (1 / 3)
    profiles = KineticProfiles(n0 * np.array([1.0, 0, 0, 0, 0, -1.0]), t0 * np.array([1.0, -1.0]),
                               t0 * np.array([1.0, -1.0]))
    return profiles, RedlBootstrapMismatch(profiles, REDL_HELICITY, redl_surfaces(), n_lambda=REDL_N_LAMBDA)


def bootstrap_input(inp, beta, device):
    """``finite_beta_input`` with reactor-like kinetic profiles and their self-consistent Redl current.

    ne = n0 (1 - s^5) and Te = Ti = T0 (1 - s), so p = 2 e ne Te ~ (1 - s)(1 - s^5). n0 and T0
    start at the Helios-like reactor's collisionality nu* ~ n R / T^2 and beta ~ n T / B^2 moved
    to this R0 and B0, and follow the beta calibration as n ~ p^(2/3), T ~ p^(1/3), which keeps
    nu*. A Picard loop then makes the current Redl's, and it is resampled onto
    ``CURRENT_KNOTS`` spline knots (DKX: instead DKX's on every half-mesh
    surface, ``dkx_current``); with ``BOOTSTRAP_IN_SOLVE`` (Redl) it is instead solved
    in the run's own representation, Redl's on every half-mesh surface
    (``bootstrap.HalfMeshCurrent``), so the first step starts self-consistent.
    Above ``BOOTSTRAP_BETA_STEP`` beta is ramped in steps of at most that size, each step's
    pressure ramp carrying the previous step's bootstrap current, so its transform holds the
    equilibrium together as beta rises. With
    ``OHMIC_CURRENT`` (a near-axisymmetric seed) beta is instead ramped at that prescribed
    current and the current then blended into Redl's.
    Returns the input, the equilibrium and the Redl mismatch.
    """
    from vmex import optimize as opt
    from vmex.core.bootstrap import self_consistent_bootstrap
    from vmex.core.freeboundary_three_terms import ThreeTermsModel

    ac = np.zeros_like(np.asarray(inp.ac, dtype=float))
    ac[0] = 1.0
    inp = replace(inp, ncurr=1, pcurr_type="power_series", ac=ac, curtor=0.0)
    steps = max(1, math.ceil(round(beta / BOOTSTRAP_BETA_STEP, 9)))
    betas = [beta * k / steps for k in range(1, steps + 1)]
    stages = len(betas)

    def picard_at(inp, n_iter):
        return self_consistent_bootstrap(inp, redl_profiles(inp)[0], REDL_HELICITY, n_iter=n_iter,
                                         tol=PICARD_TOLERANCE,
                                         relax=PICARD_RELAX, degree=CURRENT_KNOTS - 1,
                                         s_eval=redl_surfaces(), solve_kwargs=dict(device=device))

    if OHMIC_CURRENT:
        # A near-axisymmetric seed has no vacuum transform and, at low beta, little bootstrap current: an
        # Ohmic current I' = 2 I (1 - s) holds it together while beta rises, then is blended into the Redl
        # current at full beta, so the seed ends with the bootstrap current alone.
        ohmic = np.zeros_like(ac)
        ohmic[:2] = 2.0 * OHMIC_CURRENT * np.array([1.0, -1.0])
        inp = replace(inp, ac=ohmic, curtor=OHMIC_CURRENT)
        for stage_beta in betas:
            inp, _ = finite_beta_input(inp, stage_beta, device, am=PRESSURE_SHAPE)
        for weight in (0.25, 0.5, 0.75):
            boot = picard_at(inp, 1).input  # one Picard step: the Redl current of the current equilibrium
            ac_boot = np.zeros(max(boot.ac.size, ohmic.size))
            ac_boot[: boot.ac.size] = boot.ac
            ac_mix = (1 - weight) * np.pad(ohmic, (0, ac_boot.size - ohmic.size)) + weight * ac_boot
            inp = replace(boot, ac=ac_mix, curtor=(1 - weight) * OHMIC_CURRENT + weight * float(boot.curtor))
            print(f"Ohmic-to-bootstrap blend {weight:.2f}: CURTOR = {float(inp.curtor):.1f} A", flush=True)
        betas = []
        picard = picard_at(inp, PICARD_ITERATIONS)
        profiles, redl = redl_profiles(inp)
        inp = picard.input
    for stage, stage_beta in enumerate(betas, 1):
        inp, _ = finite_beta_input(inp, stage_beta, device, am=PRESSURE_SHAPE)
        profiles, redl = redl_profiles(inp)
        picard = picard_at(inp, PICARD_ITERATIONS)
        inp = picard.input
        if stages > 1:
            print(f"bootstrap ramp {stage}/{stages}: beta {stage_beta:.4f}, CURTOR = "
                  f"{float(inp.curtor):.1f} A, Picard {picard.iterations} iterations (converged {picard.converged})",
                  flush=True)
    n0, t0 = float(profiles.ne_coeffs[0]), float(profiles.Te_coeffs[0])
    if BOOTSTRAP_IN_SOLVE and BOOTSTRAP_MODEL == "redl":
        model = ThreeTermsModel(inp, bootstrap=profiles, bootstrap_helicity=REDL_HELICITY, fixed_boundary=True)
        current = model.solve_boundary(model.params0, None, ftol=1e-10, max_nfev=30)
        state, _, params = current["aux"]
        print(f"Redl current on its {current['x'].size} knots: max relative mismatch "
              f"{model.bootstrap_residual(state, params):.1e}", flush=True)
        inp = model.bootstrap.deck_with(model.fixed, current["x"])
    elif BOOTSTRAP_MODEL == "dkx":
        inp = dkx_current(inp, picard.equilibrium, device)
    else:
        inp = opt.resample_current_profile(inp, CURRENT_KNOTS)
    fixed = opt.solve_equilibrium(inp, initial_state=picard.equilibrium.state, device=device,
                                  raise_on_max_iterations=True, polish_force_balance=False, hot_restart_m0="shift")
    w = fixed.wout
    print(f"Redl seed: n0 = {n0:.4e} 1/m^3, T0 = {t0:.1f} eV, Picard {picard.iterations} iterations "
          f"(converged {picard.converged}), CURTOR = {float(inp.curtor):.1f} A, mismatch = "
          f"{float(redl.total(w)):.3e}; <beta> = {float(w.betatotal):.4%}, iota = "
          f"{float(min_abs_iota(fixed.state, fixed.runtime)):.4f}.."
          f"{float(max_abs_iota(fixed.state, fixed.runtime)):.4f}"
          f", edge R B_phi = {abs(float(w.rbtor)):.5f} T m")
    return inp, fixed, redl


def min_abs_iota(state, runtime):
    """|iota| floor row: the half-mesh |iota| (``opt.abs_iota_profile``), with ``IOTA_EDGE`` also the edge iotaf."""
    import jax.numpy as jnp
    from vmex import optimize as opt

    return jnp.min(opt.abs_iota_profile(state, runtime, include_edge=IOTA_EDGE))


def max_abs_iota(state, runtime):
    """|iota| ceiling row, the counterpart of ``min_abs_iota``."""
    import jax.numpy as jnp
    from vmex import optimize as opt

    return jnp.max(opt.abs_iota_profile(state, runtime, include_edge=IOTA_EDGE))


def min_d_merc(state, runtime):
    """Mercier floor row: the smallest ``DMerc`` of VMEC's interior surfaces [2:-1] with ``MERCIER_S_MIN <= s``."""
    import jax.numpy as jnp
    from vmex import optimize as opt

    s = jnp.asarray(runtime.setup.s_full)
    index = jnp.arange(s.size)
    return jnp.min(jnp.where((index >= 2) & (index < s.size - 1) & (s >= MERCIER_S_MIN),
                             opt.d_merc_state(state, runtime), jnp.inf))


def d_merc_rows(state, runtime):
    """``DMerc`` on each surface ``min_d_merc`` takes the smallest of."""
    from vmex import optimize as opt

    d_merc = opt.d_merc_state(state, runtime)
    index = np.arange(d_merc.shape[0])  # VMEC's full mesh: s = index / (ns - 1)
    return d_merc[(index >= 2) & (index < index.size - 1) & (index / (index.size - 1) >= MERCIER_S_MIN)]


def smooth_d_merc(state, runtime, smooth, bands=1):
    """Mercier floor rows (``MERCIER_SMOOTH``): in each of ``bands`` radial bands of ``d_merc_rows``' surfaces, their
    ``DMerc`` averaged with weights ``exp(-DMerc / smooth)``.  It reads at most about ``smooth`` above the band's
    smallest value, and its gradient covers every surface within a few ``smooth`` of it, where the smallest value's
    is one surface's alone.  The step log keeps the true smallest ``DMerc`` (``min_d_merc``)."""
    import jax
    import jax.numpy as jnp

    d_merc = d_merc_rows(state, runtime)
    groups = np.array_split(np.arange(d_merc.shape[0]), bands)
    return jnp.stack([jnp.vdot(jax.nn.softmax(-d_merc[g] / smooth), d_merc[g]) for g in groups])


def current_iota(state, runtime):
    """``mu0 |I| R0 / (2 pi a^2 B_axis)``: the edge iota the net toroidal current ``I`` gives a cylinder of the
    plasma's major radius, minor radius ``R0 / aspect`` and axis field.  This is the current's share of iota."""
    import jax.numpy as jnp
    from vmex import optimize as opt
    from vmex.core.fields import surface_currents
    from vmex.core.statephysics import _field_chain  # private: the covariant fields behind ctor

    fields = _field_chain(state, runtime)[3]
    mu0_current = surface_currents(bsubu=fields.bsubu, bsubv=fields.bsubv, trig=runtime.trig,
                                   s=jnp.asarray(runtime.setup.s_full), signgs=runtime.setup.signgs).ctor
    radius = opt.major_radius(state, runtime)
    minor = radius / opt.aspect_ratio(state, runtime)
    return jnp.abs(mu0_current) * radius / (2 * jnp.pi * minor**2 * opt.axis_field_strength(state, runtime))


def bootstrap_mismatch(inp, redl, device):
    """(state, runtime) -> the bootstrap self-consistency mismatch held under ``REDL_TOLERANCE``.

    Redl's, or with ``BOOTSTRAP_MODEL = "dkx"`` the equilibrium's <j.B> against DKX's
    drift-kinetic one on every half-mesh surface, in Redl's normalized form (Redl assumes quasisymmetry).
    """
    if BOOTSTRAP_MODEL == "redl":
        return redl.total_state
    mismatch = dkx_mismatch(inp)
    # DKX builds its per-surface operators and Boozer plan on the host at the first
    # call and caches them; make that call on a concrete equilibrium, so the
    # optimizer's traced calls only find the cache.
    from vmex import optimize as opt

    seed = opt.solve_equilibrium(replace(inp, lfreeb=False), device=device, raise_on_max_iterations=True,
                                 polish_force_balance=False)
    print(f"DKX bootstrap mismatch of the fixed-boundary seed: {float(mismatch(seed.state, seed.solver_context)):.3e}",
          flush=True)
    return mismatch


def dkx_kinetic(inp):
    """DKX's bootstrap ``<j.B>`` for ``inp``'s kinetic profiles on every half-mesh surface (needs ``dkx``).

    DKX (>= 2.8, vmex's floor) compiles the rows as one batched program with a reverse-mode JVP; E_r = 0.
    """
    from dkx.bootstrap import KineticBootstrapMismatch

    return KineticBootstrapMismatch(redl_profiles(inp)[0], surfaces=redl_surfaces(),
                                    collision_operator=DKX_COLLISION_OPERATOR,
                                    mboz=QI_OPTIONS["mboz"], nboz=QI_OPTIONS["nboz"])


def on_grid(runtime):
    """``runtime`` with a concrete radial grid: DKX reads it on the host, and under jit it is a tracer
    (always linspace(0, 1, ns))."""
    grid = np.linspace(0.0, 1.0, runtime.setup.s_full.shape[0])
    return replace(runtime, setup=replace(runtime.setup, s_full=grid))


def dkx_mismatch(inp):
    """(state, runtime) -> DKX's bootstrap mismatch for ``inp``'s kinetic profiles (needs the ``dkx`` package)."""
    kinetic = dkx_kinetic(inp)
    return lambda state, runtime: kinetic.total(state, on_grid(runtime))


def dkx_current(inp, fixed, device):
    """``inp`` with DKX's self-consistent bootstrap current, a value on every half-mesh surface.

    Picard steps I' <- I'_DKX from the equilibrium ``fixed``: DKX's ``<j.B>`` on its rows,
    interpolated onto every half-mesh surface and inverted for dI/ds there
    (``bootstrap.current_derivative``), under-relaxed by ``PICARD_RELAX``. The profile is
    ``line_segment_ip`` through those values, the axis and edge ones extrapolated linearly,
    and CURTOR its integral: no spline fit.
    """
    import jax
    import jax.numpy as jnp
    from vmex import optimize as opt
    from vmex.core.bootstrap import current_derivative
    from vmex.core.profiles import current

    kinetic, ns = dkx_kinetic(inp), int(np.asarray(inp.ns_array)[-1])
    s = (np.arange(1, ns) - 0.5) / (ns - 1)
    rows = kinetic.rows(ns)[1]
    knots = np.r_[0.0, s, 1.0]
    enclosed = lambda z: current(inp.pcurr_type, inp.ac, inp.ac_aux_s, inp.ac_aux_f, z, bloat=inp.bloat)  # noqa: E731
    v = float(inp.curtor) / float(enclosed(1.0)) * np.asarray(jax.vmap(jax.grad(enclosed))(jnp.asarray(s)))
    kinetic.total(fixed.state, on_grid(fixed.runtime))  # DKX builds its operators on the host at a concrete call
    kinetic_j = jax.jit(lambda state, runtime: kinetic.current_profiles(state, on_grid(runtime))[2])
    derivative = jax.jit(current_derivative)
    for iteration in range(PICARD_ITERATIONS):
        values = np.r_[1.5 * v[0] - 0.5 * v[1], v, 1.5 * v[-1] - 0.5 * v[-2]]
        inp = replace(inp, pcurr_type="line_segment_ip", ac_aux_s=knots, ac_aux_f=values,
                      curtor=float(current("line_segment_ip", inp.ac, knots, values, 1.0)))
        fixed = opt.solve_equilibrium(inp, initial_state=fixed.state, device=device, raise_on_max_iterations=True,
                                      polish_force_balance=False, hot_restart_m0="shift")
        jk = np.interp(s, rows, np.asarray(kinetic_j(fixed.state, fixed.runtime)))
        target = np.asarray(derivative(jnp.asarray(jk), fixed.state, fixed.runtime)[1])
        delta = float(np.max(np.abs(target - v)) / np.max(np.abs(target)))
        print(f"DKX Picard {iteration}: CURTOR = {float(inp.curtor):.1f} A, max|I' - I'_DKX| / max|I'_DKX| = "
              f"{delta:.2e}", flush=True)
        if delta <= PICARD_TOLERANCE:
            break
        v = (1.0 - PICARD_RELAX) * v + PICARD_RELAX * target
    return inp


def restart_input(run):
    """A finished run's ``input.run`` with its final boundary, PHIEDGE and current profile (``--restart``).

    These are the saved deck's (``input.final``, the deck of ``wout.nc``'s solve) where the run wrote one.  Without
    it they are the WOUT's, which stores the computed current, not exactly the deck's.  A run that held its current
    fixed (``FIXED_CURRENT`` in its ``run.json`` parameters, or ``--fixed-current`` in its command) then keeps the
    current of its ``input.run``.
    """
    import vmex as vj

    saved, record = run / "input.final", run / "run.json"
    final = vj.VmecInput.from_file(saved) if saved.exists() else vj.VmecInput.from_wout(run / "wout.nc")
    record = json.loads(record.read_text()) if record.exists() and not saved.exists() else {}
    held = bool(record.get("parameters", {}).get("FIXED_CURRENT")) or "--fixed-current" in record.get("argv", ())
    names = ("rbc", "zbs", "phiedge") + (() if held else ("pcurr_type", "ac", "ac_aux_s", "ac_aux_f", "curtor"))
    return replace(vj.VmecInput.from_file(run / "input.run"), lfreeb=False,
                   **{name: getattr(final, name) for name in names})


def radial_regrid(inp, ns, niter=REGRID_MIN_ITERATIONS):
    """``inp`` on ``ns`` surfaces, reached through its own last grid from a cold interior (a restart with another
    ``--ns``); both grids at the saved tolerance and at least ``niter`` iterations."""
    saved = int(np.asarray(inp.ns_array)[-1])
    return replace(inp, ns_array=np.array([saved, ns]), ftol_array=np.full(2, np.asarray(inp.ftol_array)[-1]),
                   niter_array=np.full(2, max(int(np.asarray(inp.niter_array)[-1]), niter)))


# ---- coils and their field -------------------------------------------------------------------------------------------
def resize_coils(coils, order, n_segments):
    """Zero-pad higher Fourier modes (ESSOS ``Curves.order``) without changing the curves or currents."""
    from essos.coils import Coils

    if order < coils.order:
        raise ValueError(f"cannot truncate order-{coils.order} coils to order {order}")
    curves = coils.curves.copy()
    curves.order, curves.n_segments = order, n_segments
    return Coils(curves, coils.dofs_currents_raw, currents_scale=coils.currents_scale)


def scale_coil_currents(coils, rbtor):
    """Coils with every current scaled so the linked mu0 I / 2 pi is ``rbtor``.

    mu0 I / 2 pi is the mean of R B_phi on the loop R = R0, Z = 0, with R0 the
    case's ``RADIUS_TARGET`` (the seed's RBC(0,0)).
    """
    import jax
    import jax.numpy as jnp
    from essos.coils import Coils
    from essos.fields import BiotSavart

    r0, phi = RADIUS_TARGET, np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False)
    points = jnp.asarray(r0 * np.stack([np.cos(phi), np.sin(phi), np.zeros_like(phi)], axis=-1))
    field = np.asarray(jax.vmap(BiotSavart(coils).B)(points))
    linked = abs(r0 * float(np.mean(-np.sin(phi) * field[:, 0] + np.cos(phi) * field[:, 1])))
    return Coils(coils.curves, coils.dofs_currents_raw * (rbtor / linked), currents_scale=coils.currents_scale)


def coil_field(coils):
    """points (..., 3) -> the coils' Biot-Savart field B (..., 3)."""
    import jax
    from essos.fields import BiotSavart

    biot_savart = BiotSavart(coils)
    return lambda points: jax.vmap(biot_savart.B)(points.reshape(-1, 3)).reshape(points.shape)


def weighted_rms(weights, values):
    """sqrt(sum weights values^2): the RMS for area weights that sum to one."""
    import jax.numpy as jnp

    return jnp.sqrt(jnp.sum(weights * values**2))


def total_normal_field(interface, field):
    """(B_coils + B_plasma).n/|B| on a ``vmex.PlasmaVacuumInterface``, B_coils = ``field``."""
    import jax.numpy as jnp

    return interface.bnormal_residual(field) / jnp.linalg.norm(interface.total_B_out(field), axis=0)


# ---- coil limits ----------------------------------------------------------------------------------------------------
def coil_limits():
    """The case's coil limits and margins as ``vj.CoilLimits`` (self clearance 1e-6 m, minimum speed 1e-4)."""
    import vmex as vj

    return vj.CoilLimits(length=LENGTH_LIMIT, curvature=CURVATURE_LIMIT, mean_squared_curvature=MSC_LIMIT,
                         coil_distance=COIL_DISTANCE_LIMIT, length_margin=LENGTH_MARGIN,
                         curvature_margin=CURVATURE_MARGIN, mean_squared_curvature_margin=MSC_MARGIN,
                         distance_margin=DISTANCE_MARGIN, curvature_points=CURVATURE_POINTS,
                         distance_points=DISTANCE_POINTS)


# ---- the optimization ------------------------------------------------------------------------------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="new run directory")
    parser.add_argument("--steps", type=int, default=100, help="accepted SLSQP steps")
    parser.add_argument("--ns", type=int, help="radial resolution (default: RESOLUTION)")
    parser.add_argument("--modes", type=int, nargs=2, metavar=("MPOL", "NTOR"), help="default: RESOLUTION")
    parser.add_argument("--restart", type=Path, help="continue a run from its input.run, coils.json, wout.nc (the "
                        "boundary and state it resumes at) and input.final")
    parser.add_argument("--seed-run", type=Path, help="start from another run's input.run and coils.initial.json "
                        "(its calibrated deck and fitted coils), skipping the bootstrap ramp and the coil fit")
    parser.add_argument("--labelling", choices=("flat_arc", "normal_subspace", "hard", "equal_arc", "equal_arc_follow"),
                        default="flat_arc",
                        help="the boundary's poloidal gauge: the tangential hold (flat_arc), normal-subspace gauge "
                        "(normal_subspace, alias hard), equal arc length of the current surface (equal_arc), or "
                        "equal_arc_follow; see vmex.ThreeTermsConfig")
    parser.add_argument("--redl-tol", type=float, help="override REDL_TOLERANCE for bootstrap self-consistency")
    parser.add_argument("--redl-rms", action="store_true",
                        help="constrain sqrt(redl + 1e-16) <= sqrt(REDL_TOLERANCE) for non-vanishing gradient near 0")
    parser.add_argument("--current-knots", type=int, help="override CURRENT_KNOTS for spline current DOFs")
    parser.add_argument("--bootstrap-in-solve", action="store_true",
                        help="solve Redl bootstrap current inside every free-boundary fit (all half-mesh knots)")
    parser.add_argument("--bootstrap-weight", type=float, default=100.0,
                        help="row weight of bootstrap equations inside ThreeTermsModel (default 100.0)")
    parser.add_argument("--boundary-ftol", type=float, help="override BOUNDARY_FTOL (default 1e-3)")
    parser.add_argument("--trial-gate", type=float, help="override ThreeTermsMethod.trial_gate (default 1e-2)")
    parser.add_argument("--relabel-every", type=int, default=0,
                        help="normal_subspace: fit every Fourier mode to the gauge-free root and move the gauge there "
                        "every this many accepted steps (0: never; ThreeTermsMethod.relabel_every)")
    parser.add_argument("--label-weight", type=float, help="the label rows' weight (default: the labelling's, 3e-2 "
                        "for flat_arc; 0: no rows)")
    parser.add_argument("--label-normal-share", type=float, help="flat_arc: the normal-share cutoff of the held "
                        "directions (default 0.1)")
    parser.add_argument("--method", choices=("default", "gauss_newton"), default="default",
                        help="vmex.ThreeTermsMethod() or ThreeTermsMethod.gauss_newton()")
    parser.add_argument("--trust-max", type=float, default=0.25, help="the trust box's cap (scaled design step)")
    parser.add_argument("--shaping", default="0.1:3", help="V:MAX, the shaping box MAX while the constraint "
                        "violation is at least V (default 0.1:3), or none")
    parser.add_argument("--fixed-boundary", action="store_true", help="the fixed-boundary arm: the boundary is a "
                        "design variable and the coils hold it by the total-field B.n (FIXED_NORMAL_FIELD_*)")
    parser.add_argument("--save-every", type=int, help="accepted steps between saved coils, WOUT and deck "
                        "(default: the case's SAVE_EVERY)")
    args = parser.parse_args(argv)
    if args.save_every is not None:
        global SAVE_EVERY
        SAVE_EVERY = args.save_every
    if args.redl_tol is not None:
        global REDL_TOLERANCE
        REDL_TOLERANCE = args.redl_tol
    if args.redl_rms:
        global REDL_RMS
        REDL_RMS = True
    if args.current_knots is not None:
        if args.restart is not None or args.seed_run is not None:  # the saved deck's knots are used, not these
            parser.error("--current-knots sets a fresh seed's current; a --restart or --seed-run keeps its deck's")
        global CURRENT_KNOTS
        CURRENT_KNOTS = args.current_knots
    if args.bootstrap_in_solve:
        if FIXED_CURRENT or not BOOTSTRAP:  # the module-level guard ran before the arguments were parsed
            parser.error(f"--bootstrap-in-solve needs a bootstrap case without FIXED_CURRENT ({COIL_CASE})")
        global BOOTSTRAP_IN_SOLVE, CURRENT_CONSTRAINT
        BOOTSTRAP_IN_SOLVE, CURRENT_CONSTRAINT = True, False
    if args.boundary_ftol is not None:
        global BOUNDARY_FTOL
        BOUNDARY_FTOL = args.boundary_ftol
    args.coils = COILS_FILE if args.restart is None else args.restart / "coils.json"
    return args


def fit_coils_to_plasma(coils, wout, inp):
    """Coils whose field with the plasma's own is tangent to a fixed-boundary finite-beta seed."""
    import jax
    import jax.numpy as jnp
    from essos.surfaces import surfacerzfourier_from_boundary
    from scipy.optimize import minimize
    import vmex as vj

    interface = vj.PlasmaVacuumInterface.from_wout(wout, nphi=COIL_FIT_GRID[0], ntheta=COIL_FIT_GRID[1])
    surface = surfacerzfourier_from_boundary(jnp.asarray(inp.rbc), jnp.asarray(inp.zbs), inp.nfp,
                                             nphi=SURFACE_GRID[0], ntheta=SURFACE_GRID[1])
    x0 = jnp.asarray(coils.curves.dofs).ravel()
    limits = coil_limits()

    def coils_from_u(u):
        return coils.with_dofs(jnp.concatenate((x0 + COIL_STEP * u, coils.dofs_currents)))

    def normal_field_rms(new):
        return weighted_rms(interface.weights, total_normal_field(interface, coil_field(new)))

    def limit_rows(new):
        return jnp.concatenate([limits.rows(new), jnp.atleast_1d(
            (limits.surface_clearance(new, surface) - COIL_SURFACE_DISTANCE_LIMIT - DISTANCE_MARGIN)
            / COIL_SURFACE_DISTANCE_LIMIT)])

    def objective(u, weight):
        new = coils_from_u(u)
        return (0.5 * (normal_field_rms(new) / COIL_FIT_NORMAL_SCALE)**2
                + 0.5 * weight * jnp.sum(jnp.minimum(limit_rows(new), 0.0)**2))

    value_and_grad = jax.jit(jax.value_and_grad(objective))
    before, u, weight = float(normal_field_rms(coils)), np.zeros(x0.size), COIL_FIT_WEIGHT
    for _ in range(COIL_FIT_ROUNDS):
        fit = minimize(lambda v: tuple(map(np.asarray, value_and_grad(jnp.asarray(v), weight))), u, jac=True,
                       method="L-BFGS-B", bounds=[(-COIL_FIT_BOX, COIL_FIT_BOX)] * x0.size,
                       options=dict(maxiter=COIL_FIT_MAXITER, maxcor=20, ftol=1e-15, gtol=1e-12))
        u, fitted = fit.x, coils_from_u(jnp.asarray(fit.x))
        slack = float(jnp.min(limit_rows(fitted)))
        print(f"[coil fit] {fit.nit} L-BFGS-B iterations ({fit.message}): (B_coils + B_plasma).n/|B| RMS "
              f"{before:.3e} -> {float(normal_field_rms(fitted)):.3e} on the fixed-boundary seed, "
              f"smallest scaled coil row {slack:.4f}", flush=True)
        if slack >= -COIL_FIT_SLACK:
            break
        weight *= 10.0
    return fitted


def write_run_record(out, args):
    """``run.json``: what reproduces this run (command, environment, code, packages, device and input hashes)."""
    import hashlib
    import importlib.metadata
    import platform
    import shutil
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[2]

    def digest(paths):
        h = hashlib.sha256()
        for path in sorted(paths):
            h.update(str(path.relative_to(root) if path.is_relative_to(root) else path).encode())
            h.update(path.read_bytes())
        return h.hexdigest()

    def git(*command):
        try:
            return subprocess.run(["git", "-C", str(root), *command], capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    def version(name):
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    def gpus():  # from nvidia-smi: importing JAX here would fix its config before main sets JAX_ENABLE_X64
        listing = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"],
                                 capture_output=True, text=True).stdout if shutil.which("nvidia-smi") else ""
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        rows = [dict(zip(("uuid", "name", "driver"), line.split(", "))) for line in listing.strip().splitlines()]
        return [r for r in rows if visible is None or r["uuid"] in visible.split(",")]

    inputs = {}
    for name in ("seed_run", "restart", "coils"):
        path = getattr(args, name, None)
        if path is not None and Path(path).exists():
            files = [p for p in Path(path).rglob("*") if p.is_file()] if Path(path).is_dir() else [Path(path)]
            inputs[name] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    record = dict(
        argv=sys.argv, cwd=os.getcwd(), driver=str(Path(__file__).resolve()),
        environment={k: v for k, v in os.environ.items() if k.startswith(("COIL_CASE", "CUDA", "XLA", "JAX"))},
        git_commit=git("rev-parse", "HEAD"), git_dirty=bool(git("status", "--porcelain", "--untracked-files=no")),
        code_sha256=digest([Path(__file__).resolve(), *(root / "vmex").rglob("*.py")]),
        python=platform.python_version(), gpus=gpus(),
        packages={n: version(n) for n in ("jax", "jaxlib", "jax-cuda12-plugin", "numpy", "scipy", "essos", "dkx",
                                          "solvax", "booz_xform_jax", "virtual-casing-jax", "neo-jax")},
        parameters={name: str(value) if isinstance(value, Path) else value for name, value in globals().items()
                    if name in RECORDED_PARAMETERS},
        inputs=inputs)
    (out / "run.json").write_text(json.dumps(record, indent=1) + "\n")


def current_in_solve():
    """Whether the Redl current is solved with every boundary fit (``BOOTSTRAP`` with ``BOOTSTRAP_IN_SOLVE``, Redl)."""
    return BOOTSTRAP and BOOTSTRAP_IN_SOLVE and BOOTSTRAP_MODEL == "redl"


def build_seed(args, out):
    """The run's deck, written to ``input.run``: a fresh seed, a ``--seed-run`` deck or a ``--restart`` deck.

    Returns ``(inp, fixed, redl, profiles, regrid)``:

    - ``fixed`` is the fresh seed's fixed-boundary solve (None for a restart or a seed run);
    - ``redl`` is the bootstrap mismatch of the constraint row (None where the case has no such row);
    - ``profiles`` are the kinetic profiles of a current solved with the boundary (None otherwise);
    - ``regrid`` tells that a restart continues on another radial grid.

    A seed run also sets ``args.coils`` to its fitted coils.
    """
    import vmex as vj

    inp, fixed, redl = seed_input(), None, None
    if MAX_ITERATIONS:  # before the seed is built: its beta ramp and current blend solve with the same cap
        inp = replace(inp, niter_array=np.full(np.size(inp.niter_array), MAX_ITERATIONS))
    if args.restart is not None:
        inp = restart_input(args.restart)
        redl = redl_profiles(inp)[1] if BOOTSTRAP else None
    elif args.seed_run is not None:
        inp = replace(vj.VmecInput.from_file(str(args.seed_run / "input.run")), lfreeb=False)
        redl = redl_profiles(inp)[1] if BOOTSTRAP else None
        args.coils = args.seed_run / "coils.initial.json"
    elif BOOTSTRAP:
        inp, fixed, redl = bootstrap_input(inp, BETA, "gpu")
    else:
        inp, fixed = finite_beta_input(inp, BETA, "gpu", am=PRESSURE_SHAPE)
    if args.modes and (args.restart is not None or args.seed_run is not None):  # a saved run at another resolution
        inp = inp.change_resolution(mpol=args.modes[0], ntor=args.modes[1])
    saved_ns = int(np.asarray(inp.ns_array)[-1])
    regrid = args.restart is not None and args.ns is not None and args.ns != saved_ns
    if regrid:
        inp = radial_regrid(inp, args.ns)
        print(f"[restart] radial grids {saved_ns} -> {args.ns}", flush=True)
    fold = current_in_solve()
    profiles = redl_profiles(inp)[0] if fold else None
    redl = None if fold or FIXED_CURRENT else redl
    if MAX_ITERATIONS:
        inp = replace(inp, niter_array=np.full(np.size(inp.niter_array), MAX_ITERATIONS))
    inp.to_indata(out / "input.run")
    return inp, fixed, redl, profiles, regrid


def build_design(args, out, inp, fixed):
    """The coils, written to ``coils.initial.json``, and the chart of the design variables (``vj.CoilDesign``).

    A fresh seed's coils are scaled to the seed's edge R B_phi and, at finite beta, refitted to it (``COIL_FIT``).
    The design variables, in order: PHIEDGE, the plasma current (knot values and CURTOR, where it is a design
    variable), the base-coil currents and the coil Fourier modes.
    """
    from essos.coils import Coils
    import vmex as vj
    from vmex import optimize as opt

    coils = resize_coils(Coils.from_json(str(args.coils)), COIL_ORDER, N_SEGMENTS)
    if args.restart is None and args.seed_run is None:
        coils = scale_coil_currents(coils, abs(float(fixed.wout.rbtor)))
        if BETA > 0 and COIL_FIT:
            coils = fit_coils_to_plasma(coils, fixed.wout, inp)
    elif args.seed_run is not None and float(np.min(coil_limits().rows(coils))) < -COIL_FIT_SLACK:
        # the seed run's coils were fitted under other limits: fit them to its fixed-boundary plasma under these
        fixed = opt.solve_equilibrium(replace(inp, lfreeb=False), device="gpu", raise_on_max_iterations=True,
                                      polish_force_balance=False)
        coils = fit_coils_to_plasma(coils, fixed.wout, inp)
    coils.to_json(str(out / "coils.initial.json"))
    coils0 = Coils.from_json(str(out / "coils.initial.json"))
    current_is_design = BOOTSTRAP and not current_in_solve() and not FIXED_CURRENT
    current = np.r_[np.asarray(inp.ac_aux_f)[:-1], inp.curtor] if current_is_design else None
    current_dofs = tuple(np.flatnonzero(np.asarray(coils0.dofs_currents_raw))) if FREE_COIL_CURRENTS else ()
    scales = DESIGN_STEP_SCALE * np.r_[
        [PHIEDGE_STEP] * FREE_PHIEDGE, [CURRENT_STEP] * (0 if current is None else current.size),
        [COIL_CURRENT_STEP] * len(current_dofs),
        COIL_STEP / np.broadcast_to(np.asarray(coils0.curves.scaling), coils0.dofs_curves.shape).ravel()]
    return vj.CoilDesign(coils0, current_dofs=current_dofs, scales=scales,
                         phiedge=float(inp.phiedge) if FREE_PHIEDGE else None,
                         plasma_current=current, plasma_current_spline=True)


class FixedBoundaryChart:
    """The fixed arm's design chart: the free arm's (``vj.CoilDesign``) followed by the boundary modes of ``inp``
    (``pack_boundary``, all modes, RBC(0,0) included as the free fit's coordinates)."""

    def __init__(self, chart, inp):
        from vmex.core.optimize import _ess_scale, pack_boundary

        self.chart, self.inp, self.nc = chart, inp, chart.size
        self.max_mode = int(max(inp.mpol - 1, inp.ntor))
        xb = pack_boundary(inp, self.max_mode, vary_major_radius=True)
        self.x0 = np.r_[chart.x0, xb]
        self.scales = np.r_[chart.scales, DESIGN_STEP_SCALE * FIXED_BOUNDARY_STEP
                            * _ess_scale(inp, self.max_mode, 1.2, vary_major_radius=True)]
        self.dof_names = list(chart.dof_names) + [f"boundary_{i}" for i in range(xb.size)]
        self.size, self.phiedge = self.x0.size, chart.phiedge

    def __call__(self, x):
        return self.chart(x[:self.nc])

    def coils_from_x(self, x):
        return self.chart.coils_from_x(x[:self.nc])

    def base_currents_at(self, x):
        return self.chart.base_currents_at(x[:self.nc])

    def phiedge_at(self, x):
        return self.chart.phiedge_at(x[:self.nc])

    def plasma_params_at(self, params, x):
        from vmex.core.optimize import boundary_arrays_from_x

        rbc, zbs = boundary_arrays_from_x(self.inp, x[self.nc:], self.max_mode, vary_major_radius=True)
        return replace(self.chart.plasma_params_at(params, x[:self.nc]), rbc=rbc, zbs=zbs)


def fixed_normal_field(inp, chart, wout):
    """``(state, runtime, x) -> rms((B_coils + B_plasma).n/|B|)`` on the fixed boundary, B_plasma by virtual casing
    (quadrature planned on ``wout``'s boundary, as the free arm's ``(4 nfp VC_GRID, 2 VC_GRID)``)."""
    from vmex.core import virtual_casing as vc
    from vmex.core.wout import read_wout

    wout = read_wout(str(wout)) if isinstance(wout, (str, Path)) else wout
    plan = vc.plan_vc_precision(vc.surface_field_data_from_wout(wout, nphi=VC_GRID, ntheta=VC_GRID), digits=4,
                                quad_nt=4 * int(inp.nfp) * VC_GRID, quad_np=2 * VC_GRID)

    def normal(state, runtime, x):
        data = vc.surface_field_data_from_state(inp, state, runtime=runtime, nphi=VC_GRID, ntheta=VC_GRID)
        interface = vc.PlasmaVacuumInterface.from_surface_data(data, p_edge=0.0, digits=4, precision=plan)
        return weighted_rms(interface.weights, total_normal_field(interface, coil_field(chart.coils_from_x(x))))
    return normal


# ---- constraint rows -------------------------------------------------------------------------------------------------
ROW_GROUPS = ("state", "parameter", "boundary")


@dataclass(frozen=True)
class ConstraintRow:
    """A named constraint: ``count`` rows of ``function``, each bounded by ``lower`` and ``upper`` in its units.

    ``group`` names the ``from_loss`` argument that takes the function: "state" for ``quantities(state, runtime)``,
    "parameter" for ``parameter_quantities(state, runtime, x)`` and "boundary" for
    ``boundary_quantities(rbc, zbs, x)``.  ``scale`` is the unit the optimizer sees the rows in.
    """
    name: str
    group: str
    function: object
    lower: float
    upper: float
    scale: float
    count: int = 1


def constraint_rows(inp, chart, redl, normal_field=None):
    """The case's constraints, as the one ordered list of ``ConstraintRow`` that everything else reads.

    The functions handed to ``from_loss`` (``row_functions``), the bounds and scales (``row_bounds``) and the step
    log's reads of the row vector (``row_slice``) all follow this list.  Returns ``(rows, vacuum, limits)``:
    ``vacuum`` is the vacuum iota profile of a boundary (``opt.vacuum_iota``) and ``limits`` the coil limits.
    """
    import jax.numpy as jnp
    from essos.surfaces import surfacerzfourier_from_boundary
    from vmex import optimize as opt

    mercier_row = lambda state, runtime: smooth_d_merc(state, runtime, MERCIER_SMOOTH, MERCIER_BANDS)  # noqa: E731
    # rows of the trial's fitted boundary (rbc, zbs), differentiated through the boundary fit
    vacuum = opt.vacuum_iota(inp)
    limits = coil_limits()

    def clearance(rbc, zbs, x):
        surface = surfacerzfourier_from_boundary(rbc, zbs, inp.nfp, nphi=SURFACE_GRID[0], ntheta=SURFACE_GRID[1])
        return limits.surface_clearance(chart.coils_from_x(x), surface, smooth=CLEARANCE_SMOOTH)

    def aspect(state, runtime, x):
        return opt.aspect_ratio(state, runtime)

    aspect_lower, aspect_upper = ASPECT_RANGE
    width, b_width = RADIUS_TOLERANCE - RADIUS_MARGIN, B_AXIS_TOLERANCE - B_AXIS_MARGIN
    Row = ConstraintRow
    # The order of the list is the order of the rows.  It must be: the state rows, then the parameter rows, then
    # the boundary rows, because from_loss stacks its three groups of quantities in that order.
    rows = [Row("min_abs_iota", "state", min_abs_iota, IOTA_FLOOR + IOTA_MARGIN, np.inf, IOTA_FLOOR),
            Row("major_radius", "state", opt.major_radius, RADIUS_TARGET - width, RADIUS_TARGET + width,
                RADIUS_TOLERANCE),
            Row("b_axis", "state", opt.axis_field_strength, B0 - b_width, B0 + b_width, B_AXIS_TOLERANCE)]
    if MIRROR_LIMIT:
        rows.append(Row("mirror_ratio", "state",
                        lambda state, runtime: opt.mirror_ratio(state, runtime, smooth=MIRROR_SMOOTH),
                        -np.inf, MIRROR_LIMIT - MIRROR_MARGIN, MIRROR_LIMIT))
    if IOTA_CEILING:  # scaled by the floor, as the floor row
        rows.append(Row("max_abs_iota", "state", max_abs_iota, -np.inf, IOTA_CEILING - IOTA_MARGIN, IOTA_FLOOR))
    if redl is not None:
        bm = bootstrap_mismatch(inp, redl, "gpu")
        if REDL_RMS:
            tol_rms = math.sqrt(REDL_TOLERANCE)
            rows.append(Row("bootstrap_mismatch", "state", lambda s, r, _bm=bm: jnp.sqrt(_bm(s, r) + 1e-16),
                            -np.inf, tol_rms, tol_rms))
        else:
            rows.append(Row("bootstrap_mismatch", "state", bm, -np.inf, REDL_TOLERANCE, REDL_TOLERANCE))
    if MERCIER_FLOOR is not None:
        rows.append(Row("mercier", "state", mercier_row, MERCIER_FLOOR + MERCIER_MARGIN, np.inf, 1.0,
                        count=MERCIER_BANDS))
    if CURRENT_IOTA_WEIGHT:  # logged; the loss carries it
        rows.append(Row("current_iota", "state", current_iota, -np.inf, np.inf, 1.0))
    if normal_field is not None:  # the fixed arm's total-field B.n
        rows.append(Row("normal_field", "parameter", normal_field, -np.inf, FIXED_NORMAL_FIELD_LIMIT,
                        FIXED_NORMAL_FIELD_LIMIT))
    rows.append(Row("aspect", "parameter", aspect, aspect_lower, aspect_upper, 0.5 * (aspect_upper - aspect_lower)))
    if VACUUM_IOTA_FLOOR:
        rows.append(Row("vacuum_iota", "boundary", lambda rbc, zbs, x: jnp.min(vacuum(rbc, zbs)),
                        VACUUM_IOTA_FLOOR + IOTA_MARGIN, np.inf, VACUUM_IOTA_FLOOR))
    rows.append(Row("coil_surface_distance", "boundary", clearance,
                    COIL_SURFACE_DISTANCE_LIMIT + DISTANCE_MARGIN, np.inf, COIL_SURFACE_DISTANCE_LIMIT))
    groups = [ROW_GROUPS.index(row.group) for row in rows]
    assert groups == sorted(groups), "constraint rows out of the from_loss order"
    return rows, vacuum, limits


def row_functions(rows, group):
    """The functions of the rows of one ``group``, in the rows' order: one ``from_loss`` argument."""
    return tuple(row.function for row in rows if row.group == group)


def row_bounds(rows):
    """``(lower, upper, scales)`` of the constraint vector, an entry per row, in the rows' order."""
    lower, upper, scales = zip(*((row.lower, row.upper, row.scale) for row in rows for _ in range(row.count)))
    return list(lower), list(upper), list(scales)


def row_slice(rows, name):
    """The slice of the constraint vector that holds the rows named ``name``; empty where the case has none."""
    start = 0
    for row in rows:
        if row.name == name:
            return slice(start, start + row.count)
        start += row.count
    return slice(0, 0)


# ---- the problem and its step log ------------------------------------------------------------------------------------
def method_from_args(args):
    """The :class:`vmex.ThreeTermsMethod` of the flags (logged: ``verbose``)."""
    import vmex as vj

    shaping = None if args.shaping in (None, "", "none") else tuple(float(v) for v in args.shaping.split(":"))
    if args.method == "gauss_newton":
        return vj.ThreeTermsMethod.gauss_newton(verbose=True)
    extra = {} if args.trial_gate is None else dict(trial_gate=args.trial_gate, seed_gate=min(1e-3, args.trial_gate))
    if args.relabel_every:
        extra["relabel_every"] = int(args.relabel_every)
    return vj.ThreeTermsMethod(verbose=True, trust_max=args.trust_max, shaping=shaping, **extra)


def build_problem(args, inp, chart, target, rows, profiles, regrid, normal_field=None):
    """The free-boundary problem of the case at the seed design: the loss of ``target`` and the ``rows``."""
    import jax.numpy as jnp
    import vmex as vj

    def loss(state, runtime, x):
        residuals = target.residuals_state(state, runtime)
        current = 0.5 * CURRENT_IOTA_WEIGHT * current_iota(state, runtime) ** 2 if CURRENT_IOTA_WEIGHT else 0.0
        normal = 0.0 if normal_field is None else 0.5 * FIXED_NORMAL_FIELD_WEIGHT * normal_field(state, runtime, x)**2
        return 0.5 * jnp.vdot(residuals, residuals) + current + normal

    return vj.ThreeTermsFreeBoundaryProblem.from_loss(
        inp, loss, chart.x0, field_from_parameters=chart, plasma_from_parameters=chart.plasma_params_at,
        scales=chart.scales, names=chart.dof_names,
        quantities=row_functions(rows, "state"), parameter_quantities=row_functions(rows, "parameter"),
        boundary_quantities=row_functions(rows, "boundary"),
        config=vj.ThreeTermsConfig(labelling=args.labelling, label_weight=args.label_weight,
                                   **({} if args.label_normal_share is None
                                      else dict(label_normal_share=args.label_normal_share)),
                                   nphi=VC_GRID, ntheta=VC_GRID, chunk=CHUNK,
                                   quadrature=(4 * int(inp.nfp) * VC_GRID, 2 * VC_GRID),
                                   bootstrap=profiles,
                                   bootstrap_helicity=REDL_HELICITY, bootstrap_weight=args.bootstrap_weight,
                                   fixed_boundary=args.fixed_boundary),
        method=method_from_args(args),
        boundary_ftol=BOUNDARY_FTOL, boundary_max_residual=None if args.fixed_boundary else BOUNDARY_MAX_RESIDUAL,
        boundary_start_max_residual=None if args.fixed_boundary else START_MAX_RESIDUAL,
        # a restart resumes at its saved state, or on another radial grid at its saved deck
        boundary_start=(None if args.restart is None else restart_input(args.restart) if regrid
                        else args.restart / "wout.nc"))


def build_constraints(problem, chart, rows, limits):
    """SLSQP's constraints: the problem's rows within their bounds, then the coil limits."""
    import vmex as vj

    lower, upper, row_scales = row_bounds(rows)
    # thousands of point rows: their Jacobian in forward mode, 32 directions at a time
    coil_rows = vj.coil_constraint(lambda x: limits.rows(chart.coils_from_x(x), per_point=COIL_POINT_ROWS),
                                   forward_chunk=32 if COIL_POINT_ROWS else None)
    constraints = [problem.nonlinear_constraint(lower, upper, scales=row_scales), coil_rows]

    def remembered(jac):  # the step log's and SLSQP's coil Jacobian at an accepted point are one evaluation
        memo = {}

        def at(x):
            key = np.asarray(x, dtype=float).tobytes()
            if memo.get("key") != key:
                memo.update(key=key, jac=jac(x))
            return memo["jac"]
        return at

    coil_rows.jac = remembered(coil_rows.jac)
    return constraints


def stationarity(problem, constraints, x):
    """``(residual, rows)`` of the first-order condition at ``x``, in the optimizer's scaled variables.

    ``residual = |g - A^T lambda| / |g|`` with ``g`` the loss gradient, ``A`` the unit gradients of the constraint
    rows within ``KKT_ACTIVE`` of a bound (signed into the feasible side) and ``lambda >= 0`` their least-squares
    multipliers; ``rows`` counts the nonzero ones.  0 at a constrained minimum, 1 where no active row opposes
    the gradient: a stalled run with a large residual is not at a minimum.
    """
    from scipy.optimize import nnls

    g, active = problem.value_and_grad(x)[1] * problem.scales, []
    for c in constraints:
        value, lower, upper = np.broadcast_arrays(np.asarray(c.fun(x), dtype=float), c.lb, c.ub)
        for bound, sign in ((lower, 1.0), (upper, -1.0)):
            near = np.flatnonzero(np.isfinite(bound) & (sign * (value - bound) <= KKT_ACTIVE))
            if near.size:
                active.append(sign * np.atleast_2d(c.jac(x))[near] * problem.scales)
    if not active:
        return 1.0, 0
    A = np.concatenate(active)
    norms = np.linalg.norm(A, axis=1)
    lam, residual = nnls((A[norms > 0] / norms[norms > 0, None]).T, g)
    return float(residual / np.linalg.norm(g)), int(np.count_nonzero(lam))


def label_speed_ratio(params, nfp):
    """Largest over smallest |d(R, Z)/d theta| on the LCFS, worst of 9 toroidal cuts (1: equal arc length)."""
    rbc, zbs = np.asarray(params.rbc), np.asarray(params.zbs)
    ntor = (rbc.shape[0] - 1) // 2
    m = np.arange(rbc.shape[1])[None, :]
    n = (np.arange(rbc.shape[0]) - ntor)[:, None] * nfp
    theta, worst = np.linspace(0, 2 * np.pi, 361, endpoint=False), 1.0
    for phi in np.linspace(0, 2 * np.pi / nfp, 9, endpoint=False):
        angle = m[None] * theta[:, None, None] - n[None] * phi
        dR = -np.sum(rbc[None] * m[None] * np.sin(angle), axis=(1, 2))
        dZ = np.sum(zbs[None] * m[None] * np.cos(angle), axis=(1, 2))
        speed = np.hypot(dR, dZ)
        worst = max(worst, float(speed.max() / speed.min()))
    return worst


def boundary_jacobian_condition(problem):
    """Condition number of the last boundary Jacobian (columns scaled to unit norm), None before one."""
    J_b = problem._anchor.get("J_b")
    if J_b is None:
        return None
    J_b = np.asarray(J_b)
    if J_b.size == 0:  # the fixed arm: no boundary fit
        return None
    sv = np.linalg.svd(J_b / np.maximum(np.linalg.norm(J_b, axis=0), 1e-300), compute_uv=False)
    return float(sv[0] / sv[-1])


def save_point(out, problem, chart, tag):
    """Write the accepted point's coils, WOUT and deck: ``coils<tag>.json``, ``wout<tag>.nc``, ``input.final<tag>``."""
    import jax.numpy as jnp
    import vmex as vj
    from vmex.core import implicit as im
    from vmex.core.wout import wout_from_state

    x = problem.accepted.parameters
    chart.coils_from_x(jnp.asarray(x)).to_json(str(out / f"coils{tag}.json"))
    state_x, params_x = problem.state(x)  # the optimizer's own state: a re-solve can end elsewhere
    deck = im.input_with_params(problem.model.fixed, params_x)
    vj.write_wout(str(out / f"wout{tag}.nc"), wout_from_state(inp=deck, state=state_x, fsqr=0.0, fsqz=0.0, fsql=0.0))
    deck.to_indata(out / f"input.final{tag}")


def step_logger(args, out, inp, chart, problem, rows, vacuum, constraints, started):
    """The callback of an accepted step: it appends the step's row to ``metrics.jsonl``, prints the ``[step N]``
    line and, every ``SAVE_EVERY`` steps, saves the point (``save_point``)."""
    import jax
    import jax.numpy as jnp
    from vmex import optimize as opt
    from vmex.core import implicit as im
    from vmex.core.errors import VmecError
    from vmex.core.wout import wout_from_state

    model, coil_rows, fold = problem.model, constraints[1], current_in_solve()
    index = {row.name: row_slice(rows, row.name).start for row in rows}  # first entry of each named row
    redl_rows = row_slice(rows, "bootstrap_mismatch")
    nredl = redl_rows.stop - redl_rows.start
    last = dict(time=time.monotonic(), x=None)
    diagnostics = jax.jit(lambda state, params: (current_iota(state, im.runtime_from_params(params, model.cfg)),
                                                 min_d_merc(state, im.runtime_from_params(params, model.cfg))))

    def log_step():
        x = problem.accepted.parameters
        h = problem.constraint_values(x)
        redl_h = np.asarray(h[redl_rows])
        res = problem.boundary_residual(x)
        now = time.monotonic()
        state_x, params_x = problem.state(x)
        runtime_x = im.runtime_from_params(params_x, model.cfg)
        try:  # a diagnostic: its own fixed-boundary solve may fail where the accepted point is fine
            vac = np.asarray(vacuum(params_x.rbc, params_x.zbs))
        except (RuntimeError, VmecError) as error:
            vac = np.full(3, np.nan)
            print(f"[step {problem.accepted_step}] vacuum iota not available: {str(error).splitlines()[0][:200]}",
                  flush=True)
        iota_i, d_merc = map(float, diagnostics(state_x, params_x))
        # The equilibrium's own accuracy: the radial force balance error of each surface (WOUT's equif), over the
        # core 0.1 < s < 0.9 (the end surfaces carry the one-sided differences of the measure itself).
        equif = np.asarray(wout_from_state(inp=im.input_with_params(model.fixed, params_x), state=state_x,
                                           fsqr=0.0, fsqz=0.0, fsql=0.0).equif)
        s_full = np.linspace(0.0, 1.0, equif.size)
        core = np.abs(equif[(s_full > 0.1) & (s_full < 0.9)])
        # "qa" holds the case's target (QA, QH or QI residual, squared): twice the loss, less its current_iota term
        fixed_bn = float(h[index["normal_field"]]) if "normal_field" in index else None  # the fixed arm's
        row = dict(step=problem.accepted_step,
                   qa=2 * problem.fun(x) - CURRENT_IOTA_WEIGHT * iota_i**2
                   - (FIXED_NORMAL_FIELD_WEIGHT * fixed_bn**2 if fixed_bn is not None else 0.0),
                   **({"normal_field_total": fixed_bn} if fixed_bn is not None else {}),
                   current_iota=iota_i, min_d_merc=d_merc, min_abs_iota=float(h[index["min_abs_iota"]]),
                   geometric_axis_iota=float(abs(opt.axis_iota(state_x, runtime_x))),
                   vacuum_iota_axis=float(vac[0]), vacuum_iota_min=float(vac.min()), vacuum_iota_edge=float(vac[-1]),
                   major_radius_m=float(h[index["major_radius"]]), b_axis_t=float(h[index["b_axis"]]),
                   beta=float(opt.volume_average_beta(state_x, runtime_x)),
                   coil_currents_a=np.asarray(chart.base_currents_at(jnp.asarray(x))).tolist(),
                   **({"redl_mismatch": float(redl_h[0])**2 if REDL_RMS else float(redl_h[0]),
                       "redl_max_row": float(np.max(np.abs(redl_h)))} if nredl else {}),
                   **({"redl_max_relative": model.bootstrap_residual(state_x, params_x)} if fold else {}),
                   coil_surface_distance_m=float(h[index["coil_surface_distance"]]),
                   aspect=float(h[index["aspect"]]),
                   coil_minimum_scaled_slack=float(np.min(coil_rows.fun(x))),
                   phiedge_factor=float(chart.phiedge_at(jnp.asarray(x)) / chart.phiedge) if FREE_PHIEDGE else 1.0,
                   bn=res.normal, bn_max=res.normal_max, pressure_balance=res.pressure, sheet_current=res.sheet_current,
                   force_balance_rms=float(np.sqrt(np.mean(core**2))), force_balance_max=float(core.max()),
                   force_balance=equif.tolist(),
                   label_speed_ratio=label_speed_ratio(params_x, int(inp.nfp)),
                   boundary_jacobian_cond=boundary_jacobian_condition(problem),
                   step_box=None if last["x"] is None else float(np.max(np.abs(x - last["x"]) / problem.scales)),
                   step_seconds=now - last["time"], elapsed_seconds=now - started, **problem.stats,
                   peak_gpu_gib=(jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 2**30)
        optimizing = args.steps > 0 or problem.accepted_step > 0  # not a re-solve alone
        if optimizing:
            try:  # a diagnostic
                row["kkt_residual"], row["kkt_rows"] = stationarity(problem, constraints, x)
            except Exception as error:
                print(f"[step {problem.accepted_step}] stationarity not available: {str(error)[:200]}", flush=True)
        last.update(time=now, x=np.array(x, dtype=float))
        with open(out / "metrics.jsonl", "a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(f"[step {row['step']}] {TARGET_NAME}={row['qa']:.6e} iota={row['min_abs_iota']:.5f} "
              f"vacuum iota={row['vacuum_iota_min']:.4f} (axis {row['vacuum_iota_axis']:.4f}) "
              f"B_axis={row['b_axis_t']:.5f} iota_I={row['current_iota']:.4f} DMerc_min={row['min_d_merc']:.3f} "
              f"R={row['major_radius_m']:.5f} aspect={row['aspect']:.4f} "
              f"clearance={row['coil_surface_distance_m']:.4f} "
              f"coil_slack={row['coil_minimum_scaled_slack']:.4f} "
              + (f"redl={row['redl_mismatch']:.2e} " if nredl else "")
              + (f"redl(max rel)={row['redl_max_relative']:.1e} " if fold else "")
              + (f"B.n(total)={fixed_bn:.2e} " if fixed_bn is not None else "")
              + f"B.n={res.normal:.1e} (max {res.normal_max:.1e}) pressure={res.pressure:.1e} "
              f"K={res.sheet_current:.1e} "
              f"force={row['force_balance_rms']:.1e}/{row['force_balance_max']:.1e} "
              + f"label_ratio={row['label_speed_ratio']:.2f} "
              + (f"cond={row['boundary_jacobian_cond']:.0f} " if row["boundary_jacobian_cond"] else "")
              + (f"labels={row['label_directions']} " if model._labels is not None else "")
              + (f"step={row['step_box']:.2f} " if row["step_box"] is not None else "")
              + (f"kkt={row['kkt_residual']:.2f}/{row['kkt_rows']} " if "kkt_residual" in row else "")
              + f"{row['step_seconds']:.1f}s "
              f"(trials {row['trials']}, boundary evaluations {row['boundary_evaluations']}, "
              f"peak {row['peak_gpu_gib']:.1f} GiB)", flush=True)
        if row["step"] % SAVE_EVERY == 0:
            save_point(out, problem, chart, f".step{row['step']}")

    return log_step


def main(argv=None):
    # 1. Read the flags, make the run directory, write run.json and set the JAX environment before its import.
    # 2. build_seed: the deck (input.run), its fixed-boundary solve and the current's treatment.
    # 3. build_design: the coils (coils.initial.json) and the chart of the design variables.
    # 4. constraint_rows and build_problem: the named rows, then the free-boundary problem at the seed design.
    # 5. build_constraints and step_logger, then SLSQP with a logged row for every accepted step.
    # 6. Save the final coils, WOUT and deck, and write summary.json.
    global RESOLUTION
    args = parse_args(argv)
    RESOLUTION = (*(args.modes or RESOLUTION[:2]), args.ns or RESOLUTION[2])
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_run_record(out, args)
    os.environ["JAX_ENABLE_X64"] = "1"
    # The vacuum-iota solve runs inside a jax.pure_callback; a GPU program XLA compiles there (its Krylov
    # certification fallback) deadlocks in the autotuner, which waits on the device the callback holds.
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_autotune_level=0").strip()
    os.environ.setdefault("JAX_PLATFORMS", "cuda,cpu")

    # Every heavy import happens here, in this order, before the clock starts.
    import jax  # noqa: F401
    import jax.numpy  # noqa: F401
    import essos.coils  # noqa: F401
    import essos.surfaces  # noqa: F401
    import vmex  # noqa: F401
    from vmex import optimize as opt
    import vmex.core.implicit  # noqa: F401
    import vmex.core.wout  # noqa: F401

    started = time.monotonic()
    inp, fixed, redl, profiles, regrid = build_seed(args, out)
    ftol = np.array(inp.ftol_array, dtype=float).ravel()
    ftol[-1] = SOLVE_FTOL
    inp = replace(inp, ftol_array=ftol)
    chart = build_design(args, out, inp, fixed)
    normal_field = None
    if args.fixed_boundary:
        chart = FixedBoundaryChart(chart, inp)
        normal_field = fixed_normal_field(inp, chart, fixed.wout if fixed is not None else str(
            (args.restart or args.seed_run) / "wout.nc"))

    target = target_residual()
    held = args.labelling in ("flat_arc", "equal_arc_follow")
    rows, vacuum, limits = constraint_rows(inp, chart, redl, normal_field)
    problem = build_problem(args, inp, chart, target, rows, profiles, regrid, normal_field)
    model = problem.model
    print(f"[model] {model.n_boundary} boundary and {model.x0.size - model.n_boundary} bootstrap-current coordinates, "
          f"{chart.size} design coordinates; built in {time.monotonic() - started:.0f} s"
          + (f"; label rows on {problem.stats['label_directions']} directions" if held else ""), flush=True)

    constraints = build_constraints(problem, chart, rows, limits)
    log_step = step_logger(args, out, inp, chart, problem, rows, vacuum, constraints, started)
    log_step()
    result = opt.minimize(problem, x0=problem.accepted.parameters, method="SLSQP", constraints=constraints,
                          callback=lambda x: log_step(),
                          options=dict(maxiter=args.steps - problem.accepted_step, ftol=OPTIMIZER_FTOL))
    save_point(out, problem, chart, "")
    summary = dict(accepted_steps=problem.accepted_step, success=bool(result.success), message=str(result.message),
                   stop_reason=getattr(result, "stop_reason", None),
                   failed_trials=problem.metadata["holder"]["failed_trials"],
                   rejection_reasons=problem.stats["rejection_reasons"],
                   boundary_residual={k: float(v) for k, v in
                                      vars(problem.boundary_residual(problem.accepted.parameters)).items()},
                   elapsed_seconds=time.monotonic() - started)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
