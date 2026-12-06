# The three-term single-stage method: what this branch holds

This branch (`three-term-hard`) is a clean port of the free-boundary single-stage
method developed on the experiment branch `hard-labelling`, frozen at its
checkpoint `checkpoint-hold-method-2026-11-29` (`8f880506`). Every setting that
was an environment switch of the experiment harness (`tools/hard_labelling/hlrun.py`)
is a documented configuration field here: `vmex.ThreeTermsConfig` for the free
boundary, `vmex.ThreeTermsMethod` for the single stage. The defaults are the
settings of the coordinated runs from a tokamak start (`tok8-shL-w217`), with the
hold at its target setting.

Branch commits, in order:

- **A** Core support for free-boundary single stage: adjoint refinement, hot restart, optimizer rows
- **B** Three-term free boundary: the boundary from all three interface conditions, with the tangential hold
- **C** Three-term single stage: ThreeTermsFreeBoundaryProblem and its method (ThreeTermsMethod)
- **D** Three-term single stage: the campaign driver and its case data
- **E** tools/three_terms: gradient check, evaluation benchmark, trial log and step-size map
- **F** docs: what the three-term-hard branch holds (this page)

## Core pieces

| # | Piece | Where, and its setting (default) | Commit | From `hard-labelling` |
|---|---|---|---|---|
| 1 | Three-term model: interface rows, Levenberg-Marquardt fit, label rows (`flat_arc`, `equal_arc`, `anchored`, `equal_arc_follow`), `exact_bands` | `freeboundary_three_terms.ThreeTermsModel` | B | ae1009f2, a2f02c64, 13ecdfbe, e47976f6, f07ca37c, e978a660, dcef9f50, 53999f75, c318c038, 8ba01093, 673916bd, c11941cd |
| 2 | Trial start: the anchor's exact first-order prediction (`response @ dr` + `mixed @ dx`; the mixed term moves the start only, never the anchor's boundary), then the anchor's boundary | `ThreeTermsMethod.exact_starts` (on) | C | af6ff2df, 1bf933cd |
| 2b | Trial equilibria seeded from the anchor's certified state | `ThreeTermsMethod.trial_near_seed` (on) | C | 039e61a7 |
| 3 | Hybrid polish: LSQR rounds on exact Jacobian products, the last exact Jacobian as preconditioner, Krylov stop 1e-2, 150 rounds, finishing fits on the trials' rule, rows under the polish's own field | `ThreeTermsMethod.polish="hybrid"`, `hybrid_*` | C | 18fa3b9b..192069ce (mf_polish / mf_loop: MFL_EXACT_J, MFL_PREC=exact, MFL_KSTOP, MFL_FINISH), a48f050a, 3e6bf263, 6a11f25e |
| 3b | Boundary-error gate: 1e-3 for the seed, 1e-2 for the trials, 2 rounds | `ThreeTermsMethod.seed_gate`, `trial_gate`, `gate_rounds` | C | 58a9453f, 966290f2, 84d49f1b, 9cd964bd |
| 3c | Cold fit in Levenberg-Marquardt rounds, one fresh Jacobian each | `ThreeTermsMethod.cold_fit="lm_rounds"` | C | aa288b19 |
| 4 | Exact implicit gradient: curvature on the weak subspace (tau 0.3, at most 128 directions, ESS-relative probe step 1e-4), predicted-state probes, reused every 5 points; a non-finite gradient never reaches SLSQP | `freeboundary_three_terms_gradient`; `ThreeTermsMethod.gradient="exact"`, `curvature_*`, `predicted_probes` | C | 8b0a9e9a, bc9c079c, 3b1f6895, ab1a7255, af6ff2df, 3d0d6f15, 1821747d, fb6848a6, f579f96f |
| 5 | Valley noise on `\|H\|`, from the fit's measured distance to its root | `ThreeTermsMethod.noise_from_fit` (on) | C | dca65e91, b1fe13de, 987e8c76, 8f880506 |
| 6 | Tangential hold: `flat_arc` label rows at weight 3e-2 on the fit's flat directions of normal share below 0.1, set at the seed and again at every accepted point | `ThreeTermsConfig.labelling="flat_arc"`, `label_weight` (3e-2), `label_normal_share` (0.1) | B, C | 0c9b07bf (FLAT_W, LABEL_SHARE), 6a11f25e |
| 7 | Hard labelling: normal-displacement unknowns about the seed's own fit, the reference moved to the fit at every accepted point | `ThreeTermsConfig.labelling="normal_subspace"` (alias `"hard"`); `freeboundary_normal_subspace` (was `freeboundary_hard_label`) | B, C | 15f4f5fa, 7e93e2ef, 59205ea0, 047ed0d1, eac2311a (`HARD=1 REBASE=1`) |
| 8 | Step control: trust box (doubles within 25 % of the prediction, halves outside a factor 2, floor 1e-2, cap 0.25), shaping phase (violation 0.1, box 3), constraint-model test at 0.1 of max(row scale, row noise) | `freeboundary_three_terms_steps.TrustRegion`; `ThreeTermsMethod.trust_*`, `shaping`, `merit`, `merit_relative` | C | d76b421e, 7db3d442, 876f0d81, c28445c7, 10f44d39, 835847a1, 6d54e23b, d2bca5e4, e708c78b, a172a524, 89147b1c |
| 8b | A rejected candidate SLSQP accepts ends that SLSQP run as a rejected trial (restarted from the accepted point) | `ThreeTermsFreeBoundaryProblem.accept_x` | C | fcf6e427 |
| 9 | Trial solves: force tolerance 1e-10 | driver `SOLVE_FTOL` | D | 1f9f9343 (SOLVE_FTOL) |
| 9b | Certification reuses the same boundary's factorization within 1e-2 | `ThreeTermsMethod.refine_reuse` (1e-2) → `implicit.REFINEMENT_BANDS_REUSE_TOL` | A, C | edcebb70, c11941cd |
| 9c | Hot restart: the boundary's m = 0 change moves every surface and the axis | `solver.HOT_RESTART_M0="shift"` | A | 0036db3a |
| 9d | Implicit fixes: block-adjoint refinement to the certificate, large block systems for memory, chunked right-hand sides, row cotangents a few at a time | `implicit`, the problem's coordinate map | A, C | 847790e7, 009e7e59, 168044e4 |
| 10 | The campaign driver (sha256 `802491c8…` of the run trees' `single_stage_free_boundary_optimization_three_term.py`), its coil files and decks, its Mercier rows (s >= 0.2), with the run-time settings as flags (`--labelling`, `--label-weight`, `--label-normal-share`, `--method`, `--trust-max`, `--shaping`) | `examples/optimization/single_stage_free_boundary_optimization_three_term.py`, `examples/data/ESSOS_coils_*.json`, `input.qiw7x_beta2p5`, `input.rotating_ellipse_nfp2` | D | the run trees' driver (code-hold) |
| 11 | Tools: gradient check against trials, evaluation benchmark, trial log against the linear model, step-size map of the model error | `tools/three_terms/gradient_check.py`, `eval_bench.py`, `trial_log.py`, `edgemap.py` | E | 103100bd (gcheck), 00b23344 / 4d4aeb74 (eval_bench), 8e2ae6cb (lswrap), aa920859 (edgemap) |

`ThreeTermsMethod.gauss_newton()` keeps the earlier method (Gauss-Newton polish and
gradient, SciPy's cold fit, no step control); the problem tests written for it run it.

## Pending port

From branch `three-term-speed`, to be ported once the speed session confirms the
memory bound (at most ~20 GiB at 8 x 8 to 12 x 12 modes, so a run fits a 32 GB GPU):

- `a23a03a8` curvature probes: predicted probes' pullbacks and mixed-term VJPs vmapped in batches;
- `bf0ac85f` hybrid polish: LSQR on the exact Jacobian's columns where the round's point has one (`MFL_DENSE`);
- `5ce4749f` speed tools (per-piece timing and XLA compiles, push / probe batch bench, log diff).

## Not on the branch (experiments)

Each was tried on `hard-labelling` and is off in the method; the commits stay there.

- Other polishes: Newton and trust-region polishes with the measured curvature, Anderson acceleration, L-BFGS,
  value-gated, adaptive (inexact Newton), ladder, partial and split (frozen virtual casing) Jacobians, Broyden
  updates of the polish Jacobian (`LM_BROYDEN`, `POLISH_BROYDEN`), the lazy polish (`LAZY_POLISH`), the Gauss-Newton
  rounds on batched exact Jacobians (`MFL_GN`), the boundary-error-gated Gauss-Newton polish (`BEGATE`, replaced
  by the hybrid polish).
- The matrix-free gradient (block-preconditioned CG / GMRES, recycled GMRES, low-rank Jacobian updates).
- Pinning the flattest Hessian directions (`PIN_FLAT`), escaping saddles of the fit cost (`ESCAPE`), the adaptive
  trial gate (`ADAPT_GATE`), following the free boundary in sub-steps (`TRIAL_FOLLOW_STEP`: slower, most sub-steps
  failed), re-anchoring (`REANCHOR`), the box noise floor and stopping rule (`BOX_NOISE`, `NOISE_STOP`), SLSQP
  restarts on overshooting proposals (`BOX_RESTART`), move-limited SLSQP (`BOX_QP`), the trust-region SQP
  (`OPTIMIZER=trsqp` / trust-constr), the vacuum-iota floor ramp (`VAC_RAMP`).
- The equal-arc relabelling map of the hard labelling (not representable at these resolutions) and the subspace
  choices `tangent` / `full` of the curvature.
- Diagnostics and probes: `seedprobe`, `roots`, `valley_probe`, `res_prof`, `mf_test`, `mf_grad`, `fixpt`,
  `gt2`-`gt8`, `fbsolve`, `profile_polish`, `BAND_COMPARE`, `MEMDIAG`, `GRAD_DUMP`, `NOISE_SPLIT`, `SLSQP_TRACE`,
  `XLA_DET`, `check_sync.sh`, `patch_block_adjoint.py`, `export_coils_desc.py`, and the harness `hlrun.py` itself.

## Open

- Hold or hard labelling: which becomes the method is open; both are selectable (`labelling="flat_arc"` /
  `"hard"`) and the hold is the default.
- The speed-ups above (pending the memory bound).
- `ThreeTermsMethod`'s defaults are the tokamak-start runs' settings; other cases (QA, QH, QI-W7X, X-point, pwO)
  ran with the V2 cap 0.04 and no shaping phase, which `--trust-max 0.04 --shaping none` restores.
- Tests: the branch's tests run on a GPU or CPU server (never on a laptop). The first run (before the last fixes) is being
  read and its failures fixed; until that note is gone from this list, treat the branch as not yet test-clean.
- The GPU validation of this branch against the frozen checkpoint (same case, same start, step by step) is to be
  done.
