# Project status
2026-12-23 (fornax-dwarf): stepped-ring all-star benchmark complete (harness §3r). Two fixed points, not family discrimination. Local ring-only rescoring, not new halo searches. Private run context and links: `results/doc/LOCAL_RUN_CONTEXT_20261223.md`. Bisymmetric vs unfolded 25-aperture pilot checked with `--dry-run` only. The separate fixed-cusp search has completed. Production unchanged.

## Where the science stands
- Stages 6l–6o verified. Controlled mocks are not a precision calibration for observed Fornax. Global virial moments are not local anisotropy. For the A7/A8 cross-match and P21–Gaia DR4 audit, check membership, selection, error covariance and epoch overlap before comparing projected moments.
- Approved manuscript kinematics promoted. Ser0 regularization and C90 fans complete. Mass/J verified for ser1 and the separate ser0 diagnostic (`results/doc/ANALYSIS_mass_j_20261214.md`). Q16 density sensitivity, thinning, source omissions and empirical J profiles complete (`results/logs/q16_20261215/NOTES.md`). Next: PI review of weighting and coverage before manuscript use; no production estimator changed.
- Free-Q L24 and spherical Q1 finalists at incl=90 (numbers in results/): historical minima do not
  calibrate IC noise; paired seeds favour free-Q, fixed points only (`results/logs/seed/…_20261026_081001/`).
- Q profiles: upper bounds on minima. Local seed-42 searches: compact closed except gh=0; near-spherical
  better but on gh=0/rh=30, at all 20 paired seeds (`results/logs/{qprofile,localpca,seed}/`).
- Cusp audit: gh=1 strongly disfavoured, weak cusps worse than cores (`results/logs/CUSP_ASSESSMENT_20261105.md`).
- **Inclination**: legacy GH constraints change with the model incl (z-flip of `'t'`); rows at incl ≲ 88
  scored against other data; incl=90 unaffected; doc 07 §2/§4 wrong (`results/logs/inclfan/NOTES.md`, Q34).
- **GH errors** (production too): independent bootstrap noise of the doubled copy → errors too small (Q35);
  fix alone (gh_id=3) barely moves penalties, ranking kept.
- Free alpha: modest gain, high-alpha plateau at the prior edge, no precise alpha (`results/logs/localpca/…_20261107_232859/`).
- rh/beta profiles + stage A: every beta branch falls to the rh=30 edge, no gain over the finalist (`results/logs/rhprofile/`).

## Code state

- Production unchanged; CONTRACT: experimental rho0 floor only (3 since 11-27, Q41; 1 since 11-29); library/seed/git-results protocols remain as in §3d, §3g–§3h. Local `'t'` libraries (`py/orblib/`, `orblib_tycho/`) deleted 11-26 (DECISIONS); `'a'` kept.
- Q profile (§3i), local PCA (§3j: 4D TuRBO, starts, fixed parameters), free alpha (§3k: alpha ∈ [0.5, 3],
  PCA 5→4), rh profiles (§3l, Q31: beta=3/4/7/10, 7 radii): seed-42 CRN, isolated histories, resumable.
- Inclination fan (§3m, Q33/Q34): `run_incl_fan.py`, shared integration, exact per-member constraints; `--diagnose` only.
- gh_id (§3n): gh0 bit-identical; `run_ghid{1,3}_reuse.py`, `run_ghid{2,4}_rebuild.py`, `ghcheck_*` rows,
  uncommitted. 11-12: ranking depends on the data definition (`results/logs/ghcheck/NOTES.md`). gh3 (Q35) 11-13: ranking kept;
  gh2/gh1 vs intTime 11-13: both rise (Q36). gh4 (model 'a') 11-15: converges, compact better (Q37).
- Data symmetry (§3o): `--data-sym none|point|bi --model-sym`, Target gamma 0 (Q38), legacy identical;
  `run_datasym_compare.py` 11-16 (i90 T100/1000, i70): with 'a' compact better for every data definition.
  Geometry flags `--rings quantile`, `--r-max X|none`; sky-plane modes now use zero spatial PSF (`_psf0`), legacy unchanged.
- IC-noise scan (§3o, 11-18; 11-28 `--points-localpca`, pairwise summary): `run_datasym_compare.py --ic-seeds/--explicit-alpha/--control-report/
  --summarize-seeds`, tests in `test_datasym_compare.py`; launcher `results/logs/icnoise/launch_icnoise_A25q_T200.sh`.
- New-scheme local search (§3q, 11-19, committed driver): `run_local_pca.py` harness flags, `--int-time`,
  `--save-all-libraries` (harness writes folded libraries), `--weight-temp`, seed-42 `--control-report`.

## Next steps
- Stage 6s v2 resumed on 2026-12-23; review archive differences after completion (`results/doc/COMMAND_ser1_stage6s.md`). Stage 6r PM orientation verified (`results/logs/ser1_stage6r_c90_pa/NOTES.md`); external noise and membership checks pending. Stage 6p verified (`results/logs/ser1_stage6p_c90_recovery/NOTES.md`); `quick` for tables, `run` adds PDF. Family virial predictions and blind J containment: `results/logs/ser1_axes_jcheck/NOTES.md`. Validate J intervals under the measured selection protocol.
- Measured inclination covariance refits and reciprocal winner check verified (`results/logs/ser1_covpair/NOTES.md`, supersedes the earlier match counts). Keep the original edge-on ensemble distinct from the extended inclination comparison.
- Ser0: paired star-level velocity-error pilot and full inventory complete (fixed models, existing orbits only). Private protocol `results/doc/plans/noise_ser0_paired20_20261206.md`; interpretation in `results/logs/velnoise_ser0_all20_20261206_204842/NOTES.md`.
1. Stage A done, stage B deferred. Next: Q32-A (J along the flat rh profile), optional paired seeds
   at rh=10/20/30 and a seeded Q scan near the Q≈0.99 cliff; Q32-B outer tracers.
2. J-factor/mass comparison of near-spherical vs compact families; rh=30/gh=0 bounds; variable-alpha
   J needs separate treatment; legacy incl<90 biased (Q34). Q39 mockcal 11-18: mixture removes the none
   Upsilon bias, families not discriminated. Next: local searches of both families in the new scheme (Q37/Q38
   candidate), **alpha free** (DECISIONS 11-18) — handoff `results/doc/HANDOFF_local_search_newscheme_20261118.md`.
   Step 0 done 11-19 (`results/logs/icnoise/…_20261118_232854/NOTES.md`): seed-42 control bitwise (explicit
   alpha=2 ≡ implicit), IC scatter of P small vs the family gap, Upsilon IC scatter negligible; the PCA
   weight_temp must grow with the new penalty scale. Search code 11-19 (§3q). Compact (`…/localsearch/…_20261119_134257`):
   converged, interior, weak cusp + soft alpha, flat rho0–Υ valley. Near-spherical (`…_20261121_002159`): Q≈1 no minimum, box corner. Fixed-Q series: `results/logs/localsearch/QPROFILE_20261121_173906_NOTES.md`.
   **All of this used Sersic 16.4′ (r_s passed as AGAMA's R_e).** Since 11-22 the harness uses R_e = 20.1′ (`ser_id=1`,
   old libraries/histories refused; CONTRACT, Q40 for production). Fixed-Q, free-Q, warm-start, paired IC, bridge and fixed-cusp diagnostics completed in November. See `results/doc/LOCAL_RUN_CONTEXT_20261223.md` for the run-specific history. The fixed-cusp test is a ranking, not an exclusion of NFW.
3. fornax-dwarf (`~gala`, `agamaBoTorch`): `TZ=Europe/Moscow`; taskset ≤8 cores / scope ≤44 GiB.
   Stop via `systemctl … kill --signal=TERM`: Ctrl-C inside `agama.orbit` exits 130 (state intact).
   No `.venv-ai` here: run the mocked tests with `~/miniforge3/envs/agamaBoTorch/bin/python -m pytest`.
   Devin history (DECISIONS 2026-11-11): `~gala/.local/share/devin/cli/sessions.db`; index `results/doc/SESSIONS.md`.
## Open questions
Q15 (Upsilon Brent → production), Q16 (J weighting), Q17–Q19 (shards, `ic`/`inttime`, naming),
Q20 (`pipefail`), Q23 (OpenMP wrap), Q32 (radial J/outer tracers), Q33 (orbit basis across incl),
Q34 (incl-dependent data), Q35 (bootstrap of doubled copy), Q36 (intTime), Q37 (model 'a'), Q38 (Target gamma), Q39 (err_v in model LOSVD), Q40 (production Sersic 16.4′→20.1′) — see `questions_for_pi.md`. Decided (`DECISIONS.md`): Q21, Q22, Q28–Q31, Q41, TR bound, PCA std floor,
git sync, Q profile, local PCA, gray seeds, free alpha, stage-A rh refinement, incl fan scope, Q43 pilot trace cleanup (done).
