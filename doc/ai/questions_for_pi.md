# Open questions for the PI

Only **unanswered** questions live here. When the PI answers, move the decision
to `DECISIONS.md` (with its consequence) and delete the entry from this file.
Do not guess answers. Format of a new entry:

```
## Qn. Short title  [affects: contract section / code / analysis]
Context (2–5 lines). Options with trade-offs. Recommendation. What is blocked.
```

Answered so far: Q1–Q14, Q21, Q22, Q28–Q30 and the posang/`q_ap` correction → see `DECISIONS.md`.

---

## Q15. Porting the Upsilon Brent speed-ups into production  [affects: CONTRACT §Upsilon]

Profiling (`incl=90`, 6 evaluations): `solveOpt` costs 3.6–5.1 s per probe, and a
full Brent search takes 10–13 probes (~44–52 s per model). The optimum is very
stable across the halo parameter space (`Upsilon* ≈ 0.617 ± 0.011`), while the
fixed golden-section probes at `Upsilon ≈ 1.03` and `0.45` are always useless
and the last 2–4 probes refine the 3rd–4th digit at `Δpenalty < 1e-3`.

Already implemented in `..._yaVM_timed.py` and inherited by `orblib_exp.py`:
adaptive bracket around the median of recent `Upsilon*` (`UPS_BRACKET_DELTA=0.1`,
`UPS_BRACKET_NMED=8`, with fallback to the full range if the minimum hits the
narrow edge); `UPS_XATOL=5e-3` (max penalty error ~0.015, < 2 % of the KDE
`pen_sigma`); orbit sub-sampling `UPS_SUBSAMPLE_FRAC=0.25` for the inner search
plus one full-library solve at the found point (the recorded penalty stays exact,
but the final solve bypasses the logger and is absent from the Upsilon history).

**Question:** may these be ported into `Fornax_P21_symm_PCA_w3Sersic_yaVM.py`?
Validation plan before porting: N control points with and without the options,
comparing `Upsilon*` (must agree within `xatol`), `penalty` and the final
J-factor.

## Q16. J-factor weighting: account for the optimizer's sampling density?  [affects: CONTRACT §J-factor]

Current weights use quality only: `w = exp(-(penalty − pen_min)/pen_sigma)`.
But the sample was produced by BoTorch/TuRBO, so the search density `q(θ)`
itself concentrates near the optimum; points there dominate both by quality and
by count, biasing J towards the best fit and shrinking its spread. J-factor
tables contain exactly duplicated parameter rows. (This concerns *statistical
processing*, not storage — the "never dedup" rule in `CONTRACT.md` is about
keeping files intact; please confirm there is no conflict.)

Candidates: (A) profile over penalty — centre at `min penalty`, interval over
`{θ: penalty ≤ pen_min + Δ}`, independent of sampling density but needing a
calibration of Δ (hard, since `penalty` is not a χ²); (B) importance weights
`ω_i ∝ L(θ_i)/q̂(θ_i)` with `q̂` estimated by kNN in `(Q, gh, rh, rho0)`;
(C) full posterior (MCMC/nested) over a penalty surrogate — rigorous, expensive.

Only the diagnostic `py/diagnose_J_weighting.py` exists; it compares the current
method with A and B and changes nothing in production. **Blocked:** the final
J-factor number and its uncertainty for the article.

## Q17. Consolidation policy for legacy orbit-library tar shards

Each old `launch_orblib_exp.sh` run uploaded its own
`orblib_{KEY}__{host}_{timestamp}.tar`. With streaming storage in place, when and
by whom should the remaining shards be merged or retired (threshold by
count/size? manual offline step? delete sources after verification)?

## Q18. Keep `ic` and `inttime` inside the `.npz` libraries?

They are only consumed by `agama.orbit`, which reuse skips; nothing in
solve/penalty/Upsilon reads them afterwards. Cost ≈ 4.8 MB (float64, 100k
orbits) plus `inttime`, i.e. < 1 % of a ~500 MB library. The only argument for
keeping them: orbit ICs are stochastic, so they are the only way to reproduce
identical orbits for reintegration at a different `trajsize` or for
phase-space diagnostics. **Question:** is any such analysis planned?

## Q19. Shard file-name format

Currently `{HOSTNAME_ENV}_{TIMESTAMP}` = `$(hostname)_YYYYmmdd_HHMMSS`, as in
`launch_docker_parallel.sh`. Confirm the hostname must equal `HOSTNAME_ENV` and
that the timestamp format is acceptable.

## Q20. Same `pipefail` bug in the production launcher

`DONE_COUNT=$(ls .../.done_* 2>/dev/null | wc -l)` under `set -euo pipefail`:
if no container produced a marker (all crashed), the failed glob aborts the
whole launcher, skipping merging, the final upload, log sync and notifications.
Reproduced with mocked docker/rclone/curl. Fixed in `launch_orblib_exp.sh`
(count derived from the tracked `FAILED`, per-container notifications, master
log uploaded right after step 3, `curl -f` checked). The identical construct is
still in `py/launch_docker_parallel.sh`. **Question:** approve a separate task
to fix production?

## Q23. Orbit integration runs on one thread (torch shares AGAMA's libgomp)  [affects: production speed, `_yaVM.py`]

Live check 2026-10-03: during `agama.orbit` one thread at ~100 %, no OpenMP team,
although `OMP_NUM_THREADS=8`. The process maps only
`torch/lib/libgomp.so.1` (same SONAME as the system libgomp ⇒ AGAMA binds to it),
so `torch.set_num_threads(1)` at import calls `omp_set_num_threads(1)` for the
main thread and AGAMA's parallel loops get a team of 1 — confirmed in `agama:latest`:
`omp_get_max_threads()` = 8 without torch, 1 after `torch.set_num_threads(1)`,
8 inside `agama.setNumThreads(8)`. Production has the same
lines (`_yaVM.py:21–22`, before `import agama`). Import order does not help.
Proposed minimal fix (harness first, production only with approval):
`with agama.setNumThreads(N): matrices = agama.orbit(...)` with explicit
`N = args.n_threads or len(os.sched_getaffinity(0))` (`setNumThreads(0)` would
restore 1, the value seen at its first call). IC sampling left outside, so the
libraries stay bit-identical (each orbit row is computed independently).
Validation: rerun the single-model point ⇒ same MD5 and penalty, ~N× faster
integration. The harness fix was applied on 2026-10-03 (user request, see
`DECISIONS.md`) and verified on the VM: bit-identical library (same MD5),
penalty equal to round-off, orbit integration ≈20× faster on 32 vCPU.
**Question:** port the same wrap to `_yaVM.py`?

## Q32. Radial support for J and outer tracers  [affects: CONTRACT / apertures / J]

Q31's beta/rh diagnostic preparation was selected by the user on 2026-11-08
(see DECISIONS); its other proposed steps remain open. The literature and
read-only catalogue audit are private:
`results/logs/BETA_RH_J_LITERATURE_20261108.md`.
An inner Zhao profile mainly constrains `(beta-gh)/rh**alpha`; a cored J
can depend on unobserved halo extent and the assumed 55 kpc cutoff.

Options: (A) separately decompose J by radius using actual alpha/beta, preserving
the full J convention and showing an inner contribution plus outer extrapolation;
(B) prepare an experiment using outer tracers currently excluded by max_r,
with membership/bootstrap validation and new apertures/constraints; old/new
raw penalties would not be directly comparable; (C) introduce an explicitly
justified tidal/cosmological prior, or report a separately defined restricted J.
The last option adds assumptions or changes the quantity being reported.

Recommendation: inspect the prepared beta/rh profiles, then A and B before
tightening outer-halo priors. **Question:** which of these follow-ups should be
implemented? Apertures, outer cutoff, J definitions and production remain frozen.

## Q33. Shared orbit basis across inclinations (incl fan)  [affects: CONTRACT §Stellar component / paper numbers]

A stored `.npz` cannot be reused at another inclination: `TargetLOSVD::addPoint`
applies the `(alpha,beta,gamma)` rotation during integration, so the projection is
baked into `matrix_kinem` and no trajectories are kept. What can be shared is the
part before the projection — potential, orbit ICs and the integration itself,
~97 % of a model (`orbit_s ≈ 400 s` vs `solveOpt ≈ 11 s`). `py/run_incl_fan.py`
(diagnostic, production untouched) integrates once and passes one LOSVD target per
inclination. Every member gets the constraints the harness itself would use at its
inclination — the observed GH data (which do depend on `incl`, see Q34), aperture
masses and `DensityDataset` constraints from the **exact** `axRZst(i)` — so only two
approximations remain:
E1 the stellar quadrupole in `Multipole(rho_star+rho_halo)` is that of the reference
inclination (stars ≈ 10 % of the enclosed mass, only their flattening changes);
E2 the ICs are sampled from the reference stellar density — a basis choice, not a
constraint, since the weights are free. The reference member stays exact.
For 70–90° with reference 80° the frozen shape mis-projects the isophotes by
≤ 4.8 % in `q` (axRZst 0.638…0.690). Stage-0 diagnostics ran 2026-11-11 on
fornax-dwarf (no orbits; private `results/logs/inclfan/NOTES.md`): the E1 force error
is sub-percent near the reference and grows towards 70°, so a two-reference fan is
preferable for the full range; `--benchmark` and the pilot have not been run.

Options: (A) fan only as a screening accelerator for `penalty(incl)` / the shift of
the DM optimum, with the final published numbers recomputed exactly per inclination;
(B) fan numbers published directly, with E1+E2 measured once (paired exact-vs-fan
pilot, ≥ 10 IC seeds against the measured IC scatter) and quoted as a
systematic; (C) no fan at all — every inclination keeps its own full integration.
Q34 comes first: off edge-on, the fan inherits whatever data definition is chosen there.

Recommendation: A, and run the stage-0 diagnostics (`--diagnose`, minutes of CPU,
no orbits) plus the `--benchmark` before committing to anything; B only if the
pilot shows the systematic to be below the IC scatter. **Question:** is a shared
orbit basis acceptable for the article at all, and under which of A/B? Blocked
until answered: any fan run intended to produce numbers for the paper.

## Q34. Observed GH constraints depend on the inclination (z-flip of the data)  [affects: CONTRACT §Observables / incl comparisons / production]

Found 2026-11-11 by the fan diagnostics (no orbits; private `results/logs/inclfan/NOTES.md`).
The observed datacube is binned with the model's own `TargetLOSVD` (`symmetry='t'`, bisymmetric),
and `addPoint` adds every point together with its z-flipped copy `(x, y, -z, vx, vy, -vz)`,
half weight each — including the observed stars, which are placed at
`(x, y_ cos i, y_ sin i, 0, -vl sin i, vl cos i)`. The original copy does project back to
`(y_, vl)` for any `i` (doc 07 §2 checked only this), but the flipped copy lands at
`(x, y_ cos 2i)` with velocity `-vl cos 2i`: the plain mirror about the major axis at `i = 90`,
while below 90 the mirrored half is pulled towards the major axis and its velocities are scaled
by `|cos 2i|` (0.94 at 80°, 0.77 at 70°). The "observed" dispersion therefore falls with `incl`
(measured shift agrees with `sigma_90 sqrt((1+cos² 2i)/2)`). In penalty units the data change
dwarfs the finalist penalty gaps at 70–80°, is comparable with the best penalty itself at 85°,
and becomes negligible only within ~1–2° of edge-on. Production builds the data identically
(`_yaVM.py:246–250, 513, 581, 593–594`). Consequences: the CONTRACT sentence "penalties are
comparable across `incl` (the observational side is independent of `incl`)" is false for the
current code; existing `incl < 90` rows were scored against different data than `incl = 90`;
**all `incl = 90` results are unaffected** (bit-identical under every option below except C).

Options:
(A) Bin the observations always in the edge-on placement — stars at `(x, 0, y_, 0, -vl, 0)` and
an observational Target with `beta = pi/2`; model targets keep `beta = incl`. The flip then is
the standard axisymmetric bi-symmetrisation (mirror about the major axis, same velocity; point
symmetry comes from the doubling), the data become `incl`-independent, `incl = 90` is unchanged,
every `incl ≠ 90` row must be recomputed. Caveat: with `symmetry='t'` the model's own projected
cube at `i ≠ 90` is only point-symmetric, so the data carry a symmetry the model is not forced
to have — common practice for axisymmetric models, but a choice.
(B) Keep the current definition and state that `penalty(incl)` compares different data sets; no
inclination preference can then be read from penalties.
(C) Bin the observations with a Target that adds no points: `symmetry='n'` (`ST_NONE`, the
star as is) or `'r'` (point symmetry only). The parser accepts these values although
reference.tex lists only `t`/`a`/`s` for LOSVD; `schwarzlib` needs no change, since the data
Target is built separately from the model one. Checked 2026-11-11: the data become bitwise
`incl`-independent, but losing the major-axis mirror changes the `incl = 90` data and enlarges
the GH errors substantially, so all finalists would have to be recomputed.
Side issue found by this check: the bootstrap of the doubled sample, now Q35.
Cost of every option: the stored `.npz` hold only the model side (`matrix_dens`, raw LOSVD
`matrix_kinem` of the model Target, `ic`, `inttime`); the observed `ghm_val/ghm_err` enter only at
solve time (`KinemDatasetGH.ghbasis` in `getOrbitMatrix`, `getPenalty`). Changing the data
definition (A, C, Q35) therefore keeps every saved library valid at its own `incl`; re-scoring a
row is load + `solveOpt`/Upsilon search, no integration, and with the same IC realisation. The
model Targets (`kinemParams2` in `KinemDatasetGH`) must keep `symmetry='t'`; only the
observational Target changes. The library key does not encode the data definition, so re-scored
rows need their own history id (the reserved `gh_id` is the natural slot).

Proposed production diff for A (not applied):
```
-    xv_P21[i,1] = xy_a2vleP_P21[i]['y_'] * cosbeta
-    xv_P21[i,2] = xy_a2vleP_P21[i]['y_'] * sinbeta
-    xv_P21[i,4] = - xy_a2vleP_P21[i]['vl']*sinbeta
-    xv_P21[i,5] =   xy_a2vleP_P21[i]['vl']*cosbeta
+    xv_P21[i,1] = 0.0                                  # edge-on placement of the data
+    xv_P21[i,2] = xy_a2vleP_P21[i]['y_']
+    xv_P21[i,4] = - xy_a2vleP_P21[i]['vl']
+    xv_P21[i,5] = 0.0
-target = agama.Target(apertures=sectAPP, gridx=gridx, gridy=gridy, **kinemParams2)
+target = agama.Target(apertures=sectAPP, gridx=gridx, gridy=gridy,
+                      **dict(kinemParams2, beta=numpy.pi/2))   # observational binning only
-bootxv_P21[:,4] += -diffbootVZ*sinbeta
-bootxv_P21[:,5] += diffbootVZ*cosbeta
+bootxv_P21[:,4] += -diffbootVZ
```
and in CONTRACT §Observables: "The observed GH constraints are binned in the edge-on placement
and do not depend on `incl`; penalties are comparable across `incl`."

Recommendation: A. **Question:** which definition holds for inclinations ≠ 90, and may the
harness adopt it first (production after approval)? Blocked: any interpretation of existing
`penalty(incl)` rows, any new `incl ≠ 90` run or fan run for the paper; Q33 depends on this.

## Q35. Bootstrap noise of the doubled copy is drawn independently  [affects: CONTRACT §Observables (GH errors) / production / all penalties]

Found 2026-11-12 (Target-only check, no orbits; private `results/logs/inclfan/NOTES.md` §6).
The observation-error bootstrap (`orblib_exp.py:1049–1058`, production `_yaVM.py:585–594`) draws
one deviate per row of `xv_P21`; the doubled copy `(−X,−Y,−vl)` is its own row, so its noise is
independent of the original's, whereas the copy of a perturbed star must be perturbed by the exact
negative. With the current `symmetry='t'` (and with `'r'`) this matters: the Target already
averages the cube with its point reflection, so the explicit copy lands in the same cell as the
reflected original and every star is counted twice with independent noise. The GH values are
untouched (the doubling is redundant for them under `'t'`), but all GH errors come out too small
by a large, nearly uniform factor (at fixed residuals the penalty would be inflated by roughly
its square — measured 2026-11-13 it is not, see "Measured" below). Under
`symmetry='n'` (Q34-C) the copy goes to the opposite aperture and the independence is harmless.
Pairing the noise and binning the originals only give bit-identical results under `'t'`.

Proposed diff (harness first, production after approval; not applied):
```
-    dtype=[..., ('err_v','float64'), ('prob','float64')])
+    dtype=[..., ('err_v','float64'), ('prob','float64'), ('src','int64'), ('sgn','float64')])
+    xy_a2vleP_P21[k0]['src'], xy_a2vleP_P21[k0]['sgn'] = i, 1.0
+        xy_a2vleP_P21[k1]['src'], xy_a2vleP_P21[k1]['sgn'] = i, -1.0
-diffbootVZ  = numpy.hstack([err_P21] * n_boot) * numpy.random.normal(size=len(bootxv_P21))
+_noise      = numpy.random.normal(size=(n_boot, len(P21)))      # one deviate per measured star
+diffbootVZ  = (err_P21 * xy_a2vleP_P21['sgn'] * _noise[:, xy_a2vleP_P21['src']]).reshape(-1)
```
Expected effect (2026-11-12, refuted): penalties shrink nearly uniformly by the squared factor.
Measured (2026-11-13, `--gh-id 3` on the stored libraries of the near-spherical and compact
finalists, private `results/logs/ghcheck/NOTES.md`): both penalties barely change, the
near-spherical one less than the compact one; the family gap shrinks slightly; ranking and
Upsilon essentially unchanged. The re-solved weights follow the looser constraints (residuals
grow with the errors), i.e. the fit is regularisation-limited (`regul=1`), and the penalty
level is set mainly by that balance, not by the error scale. Rows must be re-solved, not
rescaled. Data-only change: all stored libraries stay valid (see Q34 note), re-scoring needs
no integration.

Implemented as a diagnostic in the harness only (2026-11-12): `--gh-id 1` (data `'n'` + paired
noise, model `'t'`, gh_id=0 libraries reused) and `--gh-id 2` (model `'n'` too, fresh libraries),
with the drivers `run_ghid1_reuse.py` / `run_ghid2_rebuild.py` (orblib_exp.md §3n); gh_id=0 is
unchanged and production untouched. `--gh-id 3` (2026-11-13) is this question's fix alone: data
`'t'` as now, paired noise (`run_ghid3_reuse.py`).
Recommendation: fix together with Q34 (one new data definition, one re-scoring pass, own history id).
**Question:** adopt paired noise (or originals-only under `'t'`)? It is the correct error model and,
by the measurement, does not move the finalists' ranking. Blocked: re-scoring the finalists and
any Δpenalty threshold or penalty weighting used for the paper (small but nonzero shift).

## Q36. The penalty depends on the orbit integration time  [affects: production `intTime=100` / all penalties / family ranking]

Found 2026-11-13 (gh_id checks, private `results/logs/ghcheck/NOTES.md`). On identical seed-42 ICs
of the near-spherical finalist, re-integrating with `intTime` = 100, 300, 1000 Tcirc raises the
penalty substantially — not only for the unsymmetrised model (gh_id=2, expected: its orbits are
not z-symmetric before they phase-mix) but also for the standard symmetrised `'t'` library
(gh_id=1 data). Neither has converged at 1000 Tcirc; Upsilon barely moves. Reading: at 100 Tcirc
the orbit library is not phase-mixed, and its graininess gives `solveOpt` extra freedom to fit
the data; the penalty level therefore reflects intTime, not only the halo.
Risk: near-spherical halos (slow precession, nearly planar orbits) may profit from incomplete
mixing more than flattened ones, so part of the near-spherical-vs-compact gap could be an
intTime artefact. Not yet measured for the production data (gh_id=0) or for the compact point.

Options: (A) measure first — gh_id=0 (and 3) for both finalists at 100/300/1000 on fresh seed-42
integrations (~1 h, diagnostic, nothing stored); (B) then, if the gap moves, raise intTime in
the harness for finalist re-scoring (cost ∝ intTime, new library keys needed: intTime is not
in the key) and consider it for production; (C) keep 100 and report the dependence as a
systematic. (D, 2026-11-15 code review) The potential is axisymmetric (`Multipole mmax=0`, halo `axisratioz`
only, Sersic `axisRatioZ` only, `alpha=0`), but the model Targets use `symmetry='t'` (z-flip +
point reflection, no azimuthal averaging), which `reference.tex` asks to match the potential.
`'a'` randomises the azimuth of every recorded point, i.e. averages each orbit over rotations
about z — including the slow nodal precession of nearly planar orbits in a near-spherical halo —
and adds the bi-symmetric images. It should remove most of the finite-time graininess (and the
m=2 freedom that `DensitySphHarm` with default `mmax=0` leaves unconstrained). Test: model
Targets `'a'` (data unchanged; new matrices, rebuild only) at intTime 100 vs 1000.
(D run, 2026-11-15, gh_id=4: data = gh_id=3, model `'a'`, intTime 100/300/600/1000, both finalists,
done.) With `'a'` the penalty converges ≈ 1/intTime (small change beyond 300 Tcirc) — hypothesis D
confirmed. Both points fit much worse than with `'t'`, the near-spherical one far more; the ranking
of the two finalists **reverses** (compact better) at every intTime, and the near-spherical Upsilon
rises noticeably. Reading: the `'t'` fit uses orbits whose orbital plane has not precessed through
all azimuths (slow nodal precession of low-Lz orbits; nearly none in a near-spherical halo) as
non-axisymmetric building blocks, unconstrained by the m=0 density target. See Q37.
Recommendation: A now; B/C depending on the result. **Question:** may intTime become
a diagnostic parameter of the harness (and later a re-scoring choice), given it is frozen in
production? Blocked: any statement on how strongly the families differ, J weighting by Δpenalty.

## Q37. Model Targets `symmetry='t'` vs `'a'` for the axisymmetric potential  [affects: CONTRACT (model Target symmetry) / production / all penalties / family ranking / J]

Found 2026-11-15 (Q36-D, run `rebuild_gh4_20261115_203332`, numbers in private
`results/logs/ghcheck/NOTES.md`). Potential and stars are axisymmetric (`Multipole mmax=0`, one
flattening each, `alpha=0`); `reference.tex` asks the Target symmetry to match the potential, i.e.
`'a'`. The model Targets use `'t'` (no azimuthal averaging). On the same data (gh_id=3) and ICs,
`'a'` raises the penalty of both finalists by several to many units, converges quickly with
intTime, and reverses their ranking: the near-spherical preference of all `'t'` searches is, for
these two points, an artefact of orbits not mixed in azimuth (a non-equilibrium, non-axisymmetric
model in an axisymmetric potential), and the near-spherical Upsilon shifts.
Options: (A) adopt `'a'` for model Targets (data Target stays `'t'` — randomising the azimuth of
observed stars would be wrong); all `'t'` libraries become unusable for scoring (new keys exist:
`_msym-v1_a`), new searches in both families are needed at intTime 100 (bias ≈ 1/T, small next to
the gap) or 300; an `'a'` integration costs ≈1.8× `'t'`. (B) keep `'t'` and raise intTime until it
converges — much more expensive (the near-spherical `'t'` penalty still rises at 1000 Tcirc). (C)
keep `'t'` at 100 — not defensible as an equilibrium model.
Recommendation: A, together with Q35 (paired noise) = gh_id=4 as the candidate definition; first a
local PCA search in both families with gh_id=4 (needs `--save/--reuse` support for `'a'`
libraries: metadata must record the model symmetry), then J. **Question:** approve gh_id=4 (or
`'a'` with gh_id=0 data) as the scoring definition for new searches? Blocked: family ranking,
best model, Δpenalty thresholds, J weighting (Q16), article conclusions on the halo shape.

## Q38. LOSVD Target `gamma` rotates the apertures 47.7° off the galaxy axes  [affects: CONTRACT §Apertures / production / all penalties]

Found 2026-11-15 (no-orbit check, private `results/logs/ghcheck/NOTES.md`). The stars are rotated
by posang into the major-axis frame (x, y_), the apertures are built there from star counts, but
the data and model Targets get `gamma = posang - 90°`, which maps the frame back to east/north.
The elliptical apertures and sectors are therefore applied 47.7° off the galaxy axes and hold very
uneven numbers of stars (designed ≈ n_bin each). Data and model are rotated alike, so penalties
are self-consistent, but the aperture definition is not the intended one, and axis-based data
symmetrisation is impossible in that frame.
Options: (A) `gamma=0` for both Targets (posang only in the data rotation) — new matrices and
libraries; (B) keep gamma2 and build apertures in the east/north frame; (C) keep as is and document.
Recommendation: A (user already chose it for the new experimental data modes). **Question:** adopt
A for the scoring definition (CONTRACT §Apertures)? Blocked: comparison of new results with
production at the level of absolute penalties.
(Q37/Q38 follow-up, 2026-11-16: `run_datasym_compare.py` on both finalists — bi-folded data
(`--data-sym bi`, gamma 0) + model `'a'` ranks the compact point first at incl 70 and 90 and at
intTime 100 and 1000, like every other data definition with `'a'`; only the legacy `'t'` model on
misaligned apertures at intTime 100 prefers the near-spherical one. The legacy observed data at
incl < 90 have an artificially low dispersion (Q34). Recommended candidate definition:
`--data-sym bi --model-sym a` (gamma 0, 25 apertures, each star once); next step after approval:
local searches in both families with it. Numbers private, `results/logs/ghcheck/NOTES.md`.)

## Q39. Velocity measurement errors are not in the model LOSVD  [affects: CONTRACT §Observables / production / Upsilon, mass, J / mock calibration]

Found 2026-11-18 (mock calibration §3p, private `results/logs/mockcal/…_20261117_155742/NOTES.md`).
The observed datacube is built from measured velocities (intrinsic LOSVD broadened by per-star
errors `err_v`), while the model LOSVD is intrinsic: `velpsf=0.0` and no per-star convolution.
The fitted Upsilon therefore absorbs the error broadening (σ_obs² ≈ σ_int² + ⟨err²⟩) and is biased
high; errors enter only through the GH error bars. The mock generator added `err_v` noise on top
of such a model again, which double-counts it; the mock fits show an Upsilon bias of the expected
sign and order. Options: (A) keep the convention and generate mocks without extra noise;
(B) convolve the model with a velocity PSF (`velpsf` = typical error; errors are heteroscedastic,
heavy tail); (C) deconvolve per star (e.g. GH/LOSVD fit with per-star errors) — new observable.
Experimental decision: use the per-aperture membership-weighted mixture in the forward
model, and generate each mock with one noise draw from its intrinsic LOSVD (DECISIONS).
Open for production: adopt after paired refits and mock bias checks, or retain the frozen
convention? The size of any Upsilon/J shift has not yet been established.

## Q40. Production passes the Sersic scale radius r_s as AGAMA's effective radius  [affects: production / all production penalties, Upsilon, mass, J]

Found 2026-11-22 (user). AGAMA's Sersic `scaleRadius` is the projected half-mass radius R_e
(`src/potential_spheroid.h`, `SersicParam::scaleRadius`). Wang et al. 2019 give the Sersic
*scale* radius r_s = 16.4′ (m = 0.80); R_e = r_s·b_m^m ≈ 20.0′, the adopted value is
**20.1′** (CONTRACT, DECISIONS 2026-11-22). The experimental harness uses 20.1′ since
2026-11-22 (`ser_id=1`, old 16.4′ libraries/histories refused). Production still uses 16.4′:
the stellar profile is ~20 % too compact, which changes the stellar potential, the density
constraints, the orbit ICs and therefore every production penalty, Upsilon and enclosed mass.
Proposed diff (not applied):

```diff
--- py/Fornax_P21_symm_PCA_w3Sersic_yaVM.py
-scaleRst  =  sc*16.4/60
+scaleRst  =  sc*20.1/60      # AGAMA scaleRadius = R_e (DECISIONS 2026-11-22)
--- py/J_factor_Sersic_Fornax_P21_symm.py   (stellar density of the mass profiles)
-    scaleRst = numpy.pi * D_kpc / 180 * 16.4 / 60
+    scaleRst = numpy.pi * D_kpc / 180 * 20.1 / 60
```

The same literal sits in the non-frozen legacy copies (`Fornax_P21_symm_PCA_w3Sersic.py`,
`*_yaVM_timed.py`) and in `mass_histogram_all_incl.py`. J itself (ρ_halo² only) does not
depend on it directly, but every model selected for J does. Recommendation: apply together
with the other pending production definitions (Q37–Q39) and treat all production results
as 16.4′ results. Blocks: production re-runs and any production J/mass statement.

## Q42. Ser1 catalogue budget (diagnostic only)

The point fan and the subsequent full-library scan should pair the same star-level
measurement draws across comparisons. More expensive refits improve sampling of
rank changes and *post-fit* residual covariance; they are not required to estimate
measurement covariance of the observed moments. Recommendation: start the point
test with 20 fitted catalogues plus the measured control; use a larger, observation-only
ensemble and test covariance convergence across independent blocks. Price 20 vs a
smaller common prefix for the scan using the pilot throughput. Only the launch size
is open, not driver development; see the private ser1 regularization handoff.
