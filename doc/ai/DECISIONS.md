# Decision log

Append-only. One entry per PI decision or per design choice made without the
PI (marked as such). Never rewrite past entries; add a new one that supersedes.
Format: `date | topic | decision | consequence`.

## 2026-06 — Stage-1 PI answers (Q1–Q14, originally in `questions_for_pi.md`)

- **Geometry.** `posang = 46.8` is wrong → `42.3`; `q_ap = 0.7` → `1 − 0.31`.
  All results computed with the old values renamed to `*_PA46.8_*`; new runs
  keep the canonical names. The archive may seed initial points only with
  penalties recomputed (`--init-from-pa468`, opt-in).
- **Q1 penalty.** Cannot be treated as χ². Ranking score only.
- **Q2 J weighting.** As implemented: `w = exp(-(penalty − pen_min)/pen_sigma)`,
  `pen_sigma = max(std, 1e-6)`, normalised, weighted KDE.
- **Q3 `incl` prior.** Physical constraint only:
  `axRZst = sqrt(q_ap² − cos²i)/sin i` real ⇒ `cos i < q_ap`.
- **Q4 result files.** Use all of them, including per-process `_pN` files
  mid-run.
- **Q5 legacy `4UpsBoTorch_Sersic.txt`.** Same column format, older code; keep
  reading it.
- **Q6 `4result_*`.** Monitoring only.
- **Q7 dedup.** Never deduplicate stored rows, not even across hosts — each row
  is a unique experiment result.
- **Q8 metadata sidecars.** Allowed, provided existing file formats stay intact.
- **Q9 bounds.** Changing `bounds_original` requires asking the PI first.
- **Q10 frozen inputs.** `massSt = 14.0` and `D = 143 kpc` fixed; Sersic-error
  propagation must be *separate new code*, not edits to the main script.
  Sersic index uncertainty is ±0.006 (per `Wang_2019_table1…txt`), not ±0.06.
- **Q11 RNG.** Give parallel workers different seeds; the GH observation-error
  bootstrap stays at fixed `seed = 42`.
- **Q12 J-factor script paths.** Analysis runs on the local machine; the
  hardcoded `YADISK_DIR` with the user name is intentional.
- **Q13 Dockerfile.** Added to the repo root together with `check_agama.py`,
  `entrypoint.sh`.
- **Q14 iterations.** PI asked for a recommendation → production
  `pca_update_interval = 12`, `n_iter = 40` per run.

## 2026-08/09 — Experimental harness (agent decisions, PI-approved scope)

- **2026-08 | experiment isolation** | `EXP_ID = d{0|1}_nb{N}_gh{G}_ser{S}` is
  embedded in every derived filename | penalties of different `double`/`n_bin`
  are never pooled.
- **2026-09 | fixed-Q mode** | CLI flag `--Q1` (uppercase Q; lowercase `q` is
  reserved for the stellar flattening in the article); writes
  `Q1d1_nb250_gh0_ser0`, reads both Q modes but filters rows to `Q=1` |
  see `harness/orblib_exp.md`.
- **2026-09 | bounds widened** | `rh 3.5 → 7.0`, `rho0 34 → 10` after the `Q=1`
  run pinned `rh` at the upper bound | diagnostic range, not a physical claim;
  if a new minimum again lands on the bound, build a profile in `rh` instead of
  widening further.
- **2026-09 | orbit-library storage** | streaming per-file upload with MD5
  receipts replaces the tar-snapshot flow; on exhausted delivery attempts the
  run stops cleanly and the VM powers off with data intact | old tars need a
  one-time `index`.
- **2026-09 | harness/paper separation** (this task) | experiment knowledge in
  `doc/ai/`, article drafts in a nested private `paper/` repo, run facts in
  `results/REGISTRY.md` | AGENTS.md stays ≤ 120 lines of pointers. `results/`
  and `paper/` are local-only (public repo): unpublished numbers are never
  committed, so the registry lives outside version control.

## 2026-09-28 — Local archive indexing (PI-requested)

- **MD5 interoperability** | accept case-insensitive hash names in rclone JSON;
  reject missing/invalid hashes before reading archive data | add real-format
  JSON tests and detailed size/hash/stream error reporting.
- **Local-first indexing** | read already downloaded uncompressed tar members
  directly, without extraction; stage JSON under `orblib-index-work/`, outside
  the sync directory | no temporary orbit-library copies or AGAMA execution.
- **Publication gate** | with the sync daemon stopped, verify cloud tar sizes
  and MD5s before writing ready indexes into `orblib/catalog/` and uploading
  only those indexes | failed verification must not publish indexes; existing
  archives are never rewritten. Publication is separately retryable without
  re-indexing unchanged local archives.
- **Execution ownership** | the user runs indexing/publication from their local
  installation with their configured rclone; the agent supplies code, commands
  and isolated tests | no archive cleanup, credentials changes, VM launch or
  shutdown is part of this task.

## 2026-10-01 — Memory fix for library-saving runs (approved plan, now implemented)

Diagnosis of the 2026-09-29 stall (kernel journal + docker logs): a
memory-reclaim livelock, not an OOM — with `swap 0` only file pages were
reclaimable, so eight concurrent library savers kept the VM refaulting for hours.
Details and the per-item behaviour: `harness/orblib_exp.md` §3a.

- **Q21 answered: trajectories dropped** | `agama.orbit()` is called without
  `trajsize` (the result was discarded one line later, ≈3.2 GB per worker) |
  **open verification**: §9.1 of the retired plan still has to be run — recompute
  a penalty from a stored library and re-integrate one control model to show
  `matrix_dens`/`matrix_kinem`/`penalty` are unchanged. Until that is done,
  treat the change as justified-but-unverified on real data.
- **`trajsize` out of the compatibility key** | new files store `0`, `_expected`
  omits the field, `EVALUATION_CONTEXT` no longer hashes it | the seven surviving
  2026-09-29 libraries (`trajsize=1000`) stay reusable; no history row was
  invalidated because none carried a `# storage-context` line yet.
- **Block npz writer + hash while writing** | no full float64 duplicate of the
  big matrices; `HashingWriter` + `register(size=…, md5=…)` + `metadata(deep=False)`
  replace a `testzip()` pass plus a separate hash pass | file format unchanged
  (same member names/dtypes/values); deep validation stays on every path that
  inspects files the process did not write.
- **Save slots** | `ORBLIB_SAVE_SLOTS=2` flock slots cap concurrent savers; no
  stop check on entry | a model whose integration finished is still saved after a
  delivery STOP, as `claim()` already allowed.
- **Host-only swap + swapless container** | `ORBLIB_SWAPFILE=16G` protects sshd/
  journald/orchestrator/rclone; `--memory=$LIM --memory-swap=$LIM` forbids
  container swap so a runaway worker is OOM-killed (137) instead of thrashing the
  VM | a legitimate spike now loses one model without a checkpoint; mitigated by
  the 4-worker default and a generous limit. If the kernel lacks swap accounting
  docker ignores `--memory-swap`, so that case is detected and logged.
- **Fast trigger + 60-minute backstop + fixed graceful order** | PSI/MemAvailable
  trigger in minutes, no-progress backstop at 3600 s; stop → docker stop →
  bounded wait → emergency upload → notify → shutdown | logs now reach
  `galaxy_results_emergency/` even during a STOP, and a failed `sudo shutdown` is
  logged and notified instead of swallowed by `|| true`.
- **Default 4 workers** (`nproc/8`) for library-building runs | the binding
  constraint is memory, not CPU | `--nproc=` still overrides.
- **Run order afterwards** (not started, needs explicit go-ahead): first a
  `--reuse-orblib` pass over the seven surviving libraries with 4 workers, only
  then a fresh 4-worker `--Q1` search on the widened bounds.

## 2026-10-01 — Archived-but-not-local libraries; tar offsets deferred (agent, user-approved plan)

- **Warning + counter, no behaviour change** | when `store.archived(name)` is true
  but no usable local copy loads, `note_archived_rebuild()` prints
  `[orblib] ВНИМАНИЕ: … archived but not local … result not stored (#N)` before
  `agama.orbit`; the per-process `orblib_archived_rebuilds` also goes into the
  `# orblib archive-first-wins … archived_rebuilds=N` history comment | the
  evaluation still runs and its penalty is recorded; the wasted integration
  (typical cause: changed `EVALUATION_CONTEXT` after local cleanup) is now visible.
- **Legacy tar indexes: no re-indexing** | the user already ran
  `index --local-archives orblib --publish`; the indexes hold member name, size,
  MD5, metadata and archive size/MD5 — enough for `import_catalog`/`archived()`.
  The next `prepare` fails on any cloud `orblib_*.tar` without an index, so
  coverage is checked automatically | stream-mode libraries need no indexing
  (individual `objects/<name>` + `catalog/<name>.json`).
- **Tar offsets deferred** | only a future-fetch speed-up; revisit when a
  re-score/fetch mode is designed and ranged `rclone cat --offset --count` is
  confirmed on Yandex. Then: header-only `tarfile` scan (`offset_data`), a
  separate sidecar file (never rewrite existing `legacy_*.json` — `publish()`
  refuses different content under the same name), MD5 check of the fetched range.

## 2026-10-01 — Single-model check of the memory fix (user-approved plan)

- **Separate runner + orchestrator** (`py/run_single_model.py`,
  `py/launch_single_model.sh`) instead of a new mode in the tested launcher |
  the experimental script is imported as a module and only module globals are
  patched inside the runner process; production, the exp script and
  `launch_orblib_exp.sh` stay unchanged.
- **Point** | the free-Q best row at `incl=90` of the production history,
  configuration `d1_nb250_gh0_ser0` (production always doubles). Resolved at run
  time from `4UpsBoTorch_PCA_Sersic_*.txt` rather than hard-coded, so no result
  numbers enter the public repository.
- **4 parallel realisations** | memory stress test like the launcher's 4
  workers plus the IC-realisation scatter needed to judge `prod − ref`. Each
  has its own orbit-library directory (same parameter-derived name).
- **No trajectory A/B re-integration** | not requested; the check rests on the
  penalty comparison and on peak-RSS measurements.
- **History** | only the `exp` row (exactly what the search writes) enters the
  shared d1 pool, under a unique file name; `reuse` (same realisation) and
  `prod` (would carry a wrong `storage-context`) go to a side file.
- **Libraries** | r0's library is delivered to the shared catalog
  (`prepare --resume`, size + MD5, receipt); skipped when the name is already
  archived; r1… stay on the VM.
- **Shutdown by default**, as the launcher; `--no-shutdown` disables.
- Not run yet: the VM run needs an explicit go-ahead.

## 2026-10-03 — Parallel re-evaluation of several known models (user request)

- **Selection** | local d1 free-Q history (production `4UpsBoTorch_PCA_Sersic_*`
  + `Jcomputed_from_raw_*`; d0 and `PA46.8` excluded). First the global best
  plus the next three by penalty; revised the same day on request to the global
  best plus three *distant* good regions: farthest-point selection among rows
  within Δpenalty < 0.06 of the best (≈ realisation scatter), parameters
  normalised by production bounds. The history has a single basin, so these are
  the three ends of its valley (large rh, small rh, gh > 0); genuinely different
  regions all have Δpenalty ≳ 0.6. Rows live in a local-only models file.
- **New orchestrator** `py/launch_multi_model.sh` (copy of the single-model
  memory protections) instead of a mode in the tested `launch_single_model.sh`;
  runner reused with `--protocols exp` plus two small additions
  (`--list-models`, `--ref-source`).
- **Upsilon is still searched** (standard `exp` protocol): the penalty is
  defined as the minimum over Upsilon (CONTRACT); no exp/reuse/prod comparison.
- **All libraries delivered** to the shared catalog (each model is distinct).
- Not run yet: the VM run needs an explicit go-ahead.

## 2026-10-03 — OpenMP threads for orbit integration in the harness (user request)

- **Cause confirmed** | torch's bundled `libgomp.so.1` is shared with AGAMA;
  `torch.set_num_threads(1)` ⇒ `omp_get_max_threads()` = 1 in the main thread
  (8 without torch, 8 inside `agama.setNumThreads(8)`), so `agama.orbit` ran on
  one core per container.
- **Harness fix** | only `agama.orbit` is wrapped in
  `agama.setNumThreads(AGAMA_ORBIT_THREADS)` (`--n_threads` or cpuset size);
  IC sampling, torch/BoTorch and solveOpt unchanged. Results must be
  bit-identical (orbits are independent rows); only wall time changes.
- **Production** untouched; porting is Q23.

## 2026-10-04 — Q22: distinct AGAMA IC seeds in the diagnostic runner (user acting for the PI)

- **Decision** | option A: `agama.setRandomSeed(K)` (K ≥ 1) is called **only**
  by `run_single_model.py --ic-seeds`, right before each `exp` evaluation.
  Search (`Fornax_P21_PCA_w3Sersic_orblib_exp.py`) and production still never
  seed AGAMA; CONTRACT §Randomness unchanged. Per-process seeding of the
  search would be a separate question (Q24, not asked yet).
- **Run design** | 100 seeds (1…100, includes AGAMA's start seed 42 as a
  check against the default-stream result) of the production free-Q best at
  `incl = 90` (d1); no orbit library saved or reused; rows only in separate
  `seeds_*` history files with `# ic_seed: K` per block plus a `.tsv`, nothing
  in the d1 pool or the catalog; layout 4 × 8 CPU, each container runs its 25
  seeds sequentially in one process; VM shutdown at the end as usual.
- **Layout reasoning** | with the OpenMP fix one model is ≈145 s of 32-thread
  integration + ≈20 s mostly serial Upsilon search (no save). ×20.5 on 32 vCPU
  suggests hyper-threading, so parallel containers cannot speed up integration
  itself; they only overlap the serial phases (~10 % by estimate). 4 × 8 keeps
  the peak at ≈10 GB; 8 × 4 gains little with ~1 GB margin per container.
  The run also measures the 4 × 8 throughput (`models_per_hour`).
- Not run yet: the VM run needs an explicit go-ahead.

## 2026-10-05 — TuRBO trust-region upper bound fixed in harness and production (user acting for the PI)

- **Bug** | `TuRBO_PCA_Fixed._tr_bounds` computed the upper TR bound as
  `hi_norm·range + pca_bounds_upper` instead of `+ pca_bounds_lower`, so in every
  PC the TR reached from `centre − L/2` to above the PCA box; proposals left the
  box and were clipped to `bounds_original` in `pca_to_params_fixed` (consistent
  with boundary pile-ups). Same line in all four scripts.
- **Decision** | fixed (one line, `+ self.pca_bounds_lower`) in the harness and,
  on the user's explicit instruction, in `Fornax_P21_symm_PCA_w3Sersic_yaVM.py`,
  `_yaVM_timed.py` and `Fornax_P21_symm_PCA_w3Sersic.py` (the handoff's Q24 is
  thereby answered as option A and not filed). Penalty, apertures, Upsilon search
  and bounds unchanged: only the search dynamics change. Histories produced
  before this commit (incl. the free-Q baseline and the 09-19 Q=1 run) were
  searched with the wide upper TR; their rows stay valid evaluations.
- Test: `test_trust_region_bounds_stay_inside_pca_box` (all four scripts).

## 2026-10-05 — Floor on the weighted std of the PCA scaler (harness only; user acting for the PI)

- **Problem** | with weights `exp(-(p − pmin)/0.1)` the best rows dominate; when they
  share a value (e.g. `rh` on a bound) the weighted std of that column is ≈0 but
  above the old `1e-10` guard, so the column was scaled by ~1e-7 and the PCA box
  blew up (09-19 log: PC1 `[-406, 773]`), making TR lengths meaningless.
- **Decision** | in all three PCA builders (`build_initial_pca_from_bootstrap`,
  `_update_pca_model`, `run_pca_optimization`) `weighted_std` is floored at
  `WeightedScaler.STD_FLOOR_FRAC = 0.05` × the width of `bounds_original` in the
  transformed space (log10 for `rh`, `rho0`). Weight temperature 0.1 unchanged.
  Penalty, bounds and the evaluation are unchanged; only the search geometry.
- **Production** (`_yaVM.py` etc.) unchanged — has the same scaler; porting would
  be a separate question. Test: `test_pca_box_stays_finite_when_best_rows_share_a_bound_value`.

## 2026-10-06 — Q28: `rh` upper bound raised to 30 kpc (user acting for the PI)

- **Answer** | `rh` may be widened. Both copies of `bounds_original` in the harness
  now use `rh ∈ [0.5, 30]` kpc, for **both** modes (free Q and `--Q1`); the other
  bounds are unchanged; CONTRACT updated. Production untouched. 30 kpc covers the
  near-uniform-core limit of the Zhao `alpha=2, beta=3, gh=0` halo inside the data.
- **Why** | `Q=1` probes (local `results/Q1d1_rh_bounds/NOTES.md`): penalty falls
  monotonically up to the old bound 7 kpc, so the minimum was bound-limited.
- **Side effects** | cold-start LHS samples `rh` linearly ⇒ most fresh LHS points
  land at rh > 7 (only without history); the reservation distance is normalised
  by the bound width ⇒ the same `reserve_eps` is ≈4.5× wider in kpc along `rh`;
  the PCA std floor of `rh` grows accordingly (log10 width). `EVALUATION_CONTEXT`
  does not include bounds ⇒ history stays compatible.
- **Protection** | `run_single_model.py` refuses parameters outside the script's
  `bounds_original` (`--list-models` and `run()`), because the objective clips them
  silently and would record another model under the requested label.
- **Delivery** | `launch_single_model.sh`/`launch_multi_model.sh`: `prepare`
  failing with `Conflicting library metadata: <that name>` = the name is in a
  legacy tar index ⇒ archive-first-wins (file kept on the VM, no failure code).
  `compatible_metadata` keeps comparing `trajsize`: the conflict is genuine (another
  realisation under one name) and must not be published.

## 2026-10-06 — Field-only potential convergence diagnostic (user request)

- **Scope** | Step 1A only, isolated under `py/check_potential_convergence/` with
  tests and usage documentation. No changes to the harness, production, scientific
  definitions, launchers or storage; no orbit integration, IC sampling or fitting.
- **Execution** | user will run the installed AGAMA locally as `gala`, without
  Docker. A standalone `--self-test` checks Plummer forces and Multipole export;
  the agent ran only numeric/mocked tests. Real AGAMA validation remains pending.
- **Inputs/units** | read the harness recipe and bounds through restricted AST,
  never execute it; models are explicit local rows. Compare the unscaled G=1
  integration potential, not densities multiplied by Upsilon twice.
- **Reference** | independent spherical quadrature for Q=1 halo; separately tested
  radial/angular/domain convergence for stars and non-spherical halos. An
  unconverged reference cannot produce a pass. Changing grid extent does not
  change the physical halo cutoff.
- **Isolation** | fresh output directory only; actual grids, fingerprints and
  reports retained locally, nothing enters the shared history or library catalog.
  Step 1B (penalty sensitivity) and adoption of new production settings require
  separate approval. Behaviour/commands: `py/check_potential_convergence/README.md`.

## 2026-10-08 — Step 1B implementation and checks without orbits (user request)

- **Approved scope** | prepare the implementation and local mocked/numeric checks,
  not the scientific pilot. Q29 practical tolerance, real seeded/common-IC runs,
  seed-series expansion and production adoption are still pending.
- **Isolation** | a separate diagnostic module with only validation/preflight CLI;
  the paired computational kernel is tested with fake AGAMA, not exposed as a
  real-orbit CLI. No cloud operations, shared pool/catalog writes or data deletion.
- **Harness interface** | a guarded optional callback after baseline construction,
  and extraction of the existing solve equations into a shared helper. Ordinary
  defaults, physical recipe, RNG behaviour and library keys are unchanged.
  No production/upstream, launcher, storage or CONTRACT changes.
- **Verification boundary** | local development dependencies suffice for mock tests
  and static input/evidence validation. A real no-orbit preflight needs the full
  AGAMA/harness environment, available locally or on a separately approved VM;
  it does not verify the real solver, orbit coverage or pilot resource requirements.
  Commands and remaining work: diagnostic README §6 and harness §3f.

## 2026-10-08 — Separate live reproduction from potential serialization (user request)

- **Scope** | fix the non-orbital preflight, verify it, repeat the free-Q preflight
  locally and prepare the continuation handoff. No orbit pilot or production adoption.
- **Reason** | Multipole export reconstructs/prunes coefficients; comparing a live
  object directly to its text export reloaded conflates recipe reproduction with
  serialization error. A spherical smoke test does not establish lossless export.
- **Checks** | keep max 1e-9 for live-to-live reconstruction from the archived recipe
  and for comparison of two reloaded exports; require exact export/grid identity.
  Measure live-to-reloaded differences separately, with explicit warnings rather
  than treating them as recipe drift. This does not certify exported orbit potentials.
- **Reporting** | persist context and per-variant stages/metrics before failures,
  including all/main scores and worst coordinates. Test lossy export, actual field
  drift, nonfinite forces and partial results. Keep the scientific Step 1A thresholds,
  harness, upstream and CONTRACT unchanged by this correction.
- **Outcome location** | local results/registry/handoff hold the actual run details;
  Q29 pilot/tolerance remains open. No scientific penalty evaluation was authorised.

## 2026-10-08 — Two Q1 preflights only (explicit user approval)

- **Scope** | execute the two remaining local Q1 no-orbit preflights sequentially,
  using the existing exact inputs/dense evidence and fresh isolated output paths.
  No IC sampling, orbit integration, solveOpt, shared history/library writes or cloud.
- **Verification** | static input validation, live and serialized reproduction,
  exact grid/export checks, independent export-roundtrip reporting and no-orbit flags.
  Run details remain in the local registry, Q1 notes and potential-check handoff.
- **Boundary** | Q29 common/native seeded protocol, practical penalty tolerance,
  scientific pilot entry point/execution and later seed expansion are recommendations,
  not approved by this preflight-only answer. Production and CONTRACT stay unchanged.

## 2026-10-08 — Q29: prepare the seed-42 pilot for ya VM (user request)

- **Approval** | prepare the pilot according to the recommended design, not execute
  AGAMA/VM/Docker/cloud operations. This supersedes the previous implementation-only
  prohibition on a scientific entry point; real execution remains a separate gate.
- **Protocol** | option B: saved common float64 baseline IC/time for A/B, with native
  B controls. Three fixed input rows; seed 42 only. Free-Q has A/B/A-repeat/C/native
  (five integrations), then each Q1 has A/B/native (three each), eleven in total.
  A is the ordinary baseline; live B is N184/l24 with each baseline's radial limits;
  C is the exact N399/l40 common_fine from dense free-Q evidence. Never integrate a
  loaded coefficient export. No change to production RNG or global scientific recipe.
- **Solve/tolerance** | full-library bounded Upsilon [0.1,1.6], xatol=1e-3, maxiter=50,
  fixed-input and cross-Upsilon solves. An additional xatol=1e-4 check on the same
  matrices does not replace the primary fit. Practical delta_P=0.01; technical
  budget=0.001. These are engineering thresholds, not observational significance.
- **Gates** | validate the exact models/evidence; field-preflight the actual live
  A/B/C objects before sampling. Preserve the AGAMA binary guard on VM; a different
  image needs separately reviewed field evidence, not a bypass. Review the five
  free-Q integrations and resources before explicitly passing its report to Q1.
  Large A→B alone does not fail the pilot; C/B and native/common sensitivity remains
  a separate interpretation issue. Other seeds require another decision.
- **VM isolation** | dedicated single-container launcher, read-only code/input,
  no network/upload/deletion. Optional `--shutdown` and `--notify` (both off by
  default, user request) act only after the container exits and logs/state are
  synced; the delay is a cancellation window, not a compute estimate. Notifications
  come from the host, carry status/exit code only — never penalties or deltas — and
  a failed one never blocks shutdown; failures are logged and warned, never silenced.
  Results are not uploaded, so they stay on the VM disk. Equal RAM and total RAM+swap
  limits, host/disk headroom, timeout/no-progress stops, resource logs and retained
  container state. No changes to ordinary launchers, storage, production or CONTRACT.
- **Implementation** | pilot modes extend the diagnostic runner only; common kernel
  reports partial stages, timings, current/process-peak RSS, exact IC/time and matrix
  manifests. JSON-normalised manifest comparison handles tuple bounds without
  weakening checksums. Harness signal handlers cannot escape its isolated import.
- **Verification/scope** | mock/numeric tests and static validation of local input
  rows, syntax and frozen-file diffs; no new real field/orbit/solver/VM run. Commands
  and artifacts are documented in the existing diagnostic README §7 and local handoff.

## 2026-10-10 — Searches on the workstation tycho via the experimental harness (user request)

- **Strategy** | instead of porting the harness features (OpenMP for
  `agama.orbit`, no trajectories, orbit libraries, timing/RSS logs, signals,
  reservations, PCA fixes, bounds) into the old fork
  `Fornax_P21_symm_PCA_w3Sersic.py`, tycho runs
  `Fornax_P21_PCA_w3Sersic_orblib_exp.py` unchanged through the new
  `py/launch_tycho.sh`. The fork and `run_single.sh` stay untouched (no second
  copy to keep in sync).
- **Budget** | at most a quarter of the host: conda env + one `systemd-run
  --user --scope` for the whole launcher, `CPUQuota = nproc/4 × 100 %`,
  `MemoryMax = MemTotal/4`, `MemorySwapMax=0`, `OOMPolicy=continue`,
  nice/ionice; explicit `--n_threads`. Default 1 worker × 4 threads, option 2×2.
- **Libraries** | saved and reused locally (`--save-orblib --reuse-orblib`), no
  `--stream-orblib`, no cloud catalog; preflight requires 40 GB free.
- **History** | experimental d1 pool `out_tycho_d1_nb250_gh0_ser0*`
  (`Q1d1_*` with `--Q1`), not the canonical `4Ups*` pool.
- Mocked tests only (`tests/test_launch_tycho.py`); a property probe of the
  scope (`--_print-limits`) was checked on the dev machine. No real tycho run.

## 2026-10-12 — tycho runs without network sync (user decision)

- rclone on tycho cannot list Yandex.Disk (`410 GoneError`, also with a fresh
  binary, while `about` works); it will **not** be fixed. Code and result files
  travel by hand (Yandex.Disk daemon on another machine, or scp).
- Consequence: tycho runs are fully offline. User choices: an offline switch
  in the harness (not a stub `rclone`), ntfy kept, disk space checked by the user.
  Implemented as `--offline` in the harness (`load_from_yadisk`/`sync_to_yadisk`
  return before any rclone call, `finalize` skips the sync alarm; default off, VM
  unchanged) and in `launch_tycho.sh` (no rclone, results bundle for manual
  transfer). Details: `harness/orblib_exp.md` §3g.
- Next on tycho (user plan): first `incl=90`; then the Q29 potential-convergence
  pilot that never ran on the ya VM, adapted to tycho; then Q=1 studies.

## 2026-10-13 — Q29 pilot on tycho: native wrapper (user decisions)

- New `py/check_potential_convergence/launch_potential_pair_local.sh`; the runner and
  the docker VM wrapper are unchanged. One systemd user scope, 4 threads (`nproc/4`).
- **Memory 8 GiB** (as on the VM, slightly above MemTotal/4): user choice;
  `--memory-gb` overrides. Swap forbidden in the scope (OOM-kill instead).
- **Sequential only**: refuse when a `agama-tycho-*`/`agama-pair-*` scope is active
  or the `launch_tycho.sh` lock is held.
- **Watchdogs notify only**: on tycho there is no billing and no swapless host
  livelock (scope `MemorySwapMax=0` → OOM-kill); a fixed timeout risks stopping a
  legitimately long refined-potential integration. Stall (`report.json` unchanged
  6 h) and runtime (48 h) send one ntfy each; the host-memory stop is dropped.
- `--threads` must be the same for free-Q and Q1 (environment signature).
- ntfy on by default (`--no-notify`), status only. No real tycho run by the agent.

## 2026-10-14 — Q29 pilot executed on tycho (closes Q29)

- User ran the eleven-integration seed-42 pilot on tycho with
  `launch_potential_pair_local.sh` instead of the ya VM: validate → preflight → free-Q →
  agent review → both Q1 controls. All `pilot_pass`, technical budget met, no OOM.
- The tycho conda env resolved to a different AGAMA build (same 1.0.156, other `agama.so`)
  than the 2026-10-08 evidence; the binary guard stopped the preflight. User chose fresh
  Step 1A evidence in that env (`--mode=fields`) rather than the old env; field metrics and
  statuses matched the old evidence to ≤ 2e-6 relative. The guard was not bypassed.
- Outcome (numbers local only): N184/l24 is converged at penalty level (C agrees);
  free-Q changes by ≫ δP between N23/l4 and N184/l24, Q1 controls by ≲ δP. Follow-up: Q30.

## 2026-10-20 — Git-backed `results/` sync for VM and tycho launchers (user decision)

- **Context** | Yandex.Disk (`rclone`) is unavailable across protocols; history and run
  artifacts now live in the private GitHub repository `results/` (locally excluded from
  the public `Agama` repository), while code and `py/table3.dat` are updated on VMs via
  `git pull` of the public `Agama` repository.
- **Decision** | All experimental launchers (`launch_multi_model.sh`,
  `launch_single_model.sh`, `launch_orblib_exp.sh`, `launch_tycho.sh`) auto-detect
  `${WORK_DIR}/../results/.git` (or accept `--results-dir=DIR`, `--git-results`,
  `--no-git-results`). At start they `git pull --ff-only` and the Python scripts read
  historical `4Ups*`/`out_*` directly from `../results/` (`-v "${RESULTS_DIR}:/results"` in
  Docker) without copying them into `py/`. At finish and on emergency, per-worker
  `out_<host>_<EXP_ID>_<sfx>.txt` files are merged via `append_and_remove` (`HASH:`) into
  the end of the regular file `../results/out_<host>_<EXP_ID>.txt` (no symlinks), while
  logs, reports and `MODELS_FILE` go into `../results/logs/<RUN_TAG>_<TS>/` (`../results/logs/seed/<RUN_TAG>_<TS>/`
  for `--ic-seeds`), followed by `git commit` + `git push` with `pull --rebase` retries.
  `.npz` orbit libraries (~618 MB) stay local on the VM (`ORBLIB_LOCAL_STORE=1` in
  `launch_orblib_exp.sh` preserves save slots and `STOP` handling without `rclone`).

## 2026-10-22 — Q30: refined multipole (`--l24`) for free-Q searches and `Q1d1` consolidation (user decision)

- **Skip fixed-seed valley check** | Do not run a separate `seed=42` pass on `models_top4.txt`;
  proceed directly to the `TuRBO-PCA` `free-Q` search with the converged multipole
  `N=184, lmax=24` (`--l24`, equivalent to `--pot-lmax=24 --pot-ngrid=184`).
- **Zero-overhead `pot_orbit`** | Keep the literal `pot_gal = agama.Potential(..., lmax=4, mmax=0, gridSizeR=23)`
  assignment inside `if diagnostic is not None or (_pot_lmax, _pot_ngrid) == (4, 23):` so the
  Step 1A/1B AST parser (`read_recipe`) and `diagnostic` callback remain intact, while during
  ordinary `--l24` runs (`diagnostic is None`) only `pot_orbit` (`lmax=24, gridSizeR=184`) is
  constructed at runtime (zero extra CPU or RAM overhead).
- **Consolidate `Q=1` history into `Q1d1_*`** | All `Q=1` blocks from single/multi-model probe
  runs previously written into `out_*_d1_nb250_gh0_ser0.txt` are moved into
  `out_*_Q1d1_nb250_gh0_ser0.txt` (`results/`), leaving only old `free-Q` (`lmax=4`) rows in
  `out_*_d1_nb250_gh0_ser0.txt`. Future `Q=1` runs via `run_single_model.py` and launchers use `--Q1`.
- **History and library isolation vs `Q=1` reuse** | Under `--l24`, `HISTORY_ID = d1_nb250_gh0_l24n184_ser0`;
  the `free-Q` PCA/TuRBO pool reads only `out_*_d1_nb250_gh0_l24n184_ser0*.txt` (not mixing in
  the `Q=1` pool). All previous `free-Q` (`lmax=4`) files (`4UpsBoTorch_PCA_Sersic*.txt` and
  `out_*_d1_nb250_gh0_ser0*.txt`) are included in `prior_seed_patterns` to seed initial `free-Q`
  points (`Q != 1`) with orbits and penalties recomputed in `N=184, lmax=24`. For `Q == 1.0`,
  `orblib_key` omits `_l24n184` and `--Q1` reads `Q1d1` history, so existing `Q=1` penalties
  and `.npz` libraries remain reusable without recomputation.

## 2026-10-26 — Finalist batch: library check fix and seed-scan isolation (agent, user request)

- **Bug** (run `…_n2_20261025_225604`) | the runner's final store check compared a deeply
  valid, pre-existing but never registered library with the `claim()` placeholder
  (`state=building`, size/MD5 NULL) and failed both reports after all protocols completed.
- **Fix** | a placeholder of a library only read in this run is reported as
  `store_registered=false`, `store_consistent=null` and is not a failure. Still fatal:
  deep metadata failure, a non-null size/MD5 mismatch, and a library saved by this run
  without registration. The Store itself and its records are unchanged (no implicit
  registration of old files).
- **Control mode** | `launch_tycho.sh --models … --protocols≠exp` passes the new runner flag
  `--require-library` (stop before work if the file is missing; fail if a protocol
  integrated instead of reusing). Reports carry `requested_potential` /
  `potential_provenance`; Q=1 names omit the potential tag, so a reused Q=1 library under
  `--l24` is labelled `unknown_shared_q1_key`, not L24.
- **Seed mode** | `--ic-seeds` uses an isolated `orblib_seed/<TS>_m<i>/` store directory
  (fresh integrations, no save/reuse), so the working `orblib/.storage` gets no records.
- **Summary** | `distinct_models` is reported; the std across different models is not used
  as realisation scatter (`prod_minus_ref_in_scatter` omitted).
- Mocked tests only; the seed scan itself is run by the user on tycho.

## 2026-10-28 — Q profile with common random numbers (user acting for the PI; plan item 2)

- **Goal** | test whether the flattened (free-Q) and spherical (Q=1) solutions are connected:
  profile of the penalty over Q with (gh, rh, rho0) re-optimised in the whole `bounds_original`
  box (the narrow PCA box of the free-Q search is not used). New driver `py/run_q_profile.py`,
  `launch_tycho.sh --q-profile`; harness, storage, production and CONTRACT unchanged.
- **CRN** | Q22 extended to this diagnostic driver only: `agama.setRandomSeed(42)` before every
  evaluation (42 = AGAMA's start seed = the default stream of a fresh process, so earlier
  single/multi-model rows are seed-42 realisations). Justification: Q29 showed `A_repeat ≡ A` and
  only small B_native−B shifts at a fixed seed; the seed-42 rho0 sweeps of the Q=1 probe rounds are
  smooth far below the realisation scatter. The smoothness cut at the lowest Q is only logged.
- **Grid** | lowest Q = Q of the Q29 seed-42 L24 free-Q point (taken from the priors), then
  0.30, 0.35, 0.50, 0.65, 0.80, 0.90, 1.0 (0.30 added: the compact branch is narrow in Q in the old
  L4 rows). Whole grid in one run.
- **Starts / budget (variant A)** | two continuation branches over the whole grid (`compact` up
  from the lowest Q, `extended` down from Q=1, each starting from the neighbour's best), 10
  evaluations per branch per Q, 6 Sobol points per Q, a `global` branch (+10) only for a far good
  Sobol point ⇒ 208 evaluations (max 288), ~31 h on tycho. Not the search's "40 iterations": that
  budget would leave 2–3 steps per branch per Q.
- **Priors** | known seed-42 rows enter the GP without recomputation: the Q29 B_native L24
  points and the Q=1 probe rounds 1–4 (N23/l4; at Q=1 the l4→l24 shift is small); duplicates keep
  l24. File: private `results/logs/qprofile/qprofile_prior_points.txt`.
- **Storage** | rows only in `qprofile_*` files (no pool glob) — they do not enter the PCA. Orbit
  libraries of evaluations with penalty ≤ 3.5 and Q ≠ 1 are saved after the evaluation into the
  shared `orblib/` under the standard name (never overwriting), so a later `--reuse-orblib` search
  hitting such a point does not integrate it again (its row then is the seed-42 realisation).
  Q=1 libraries are not saved (untagged names would mix L24 with N23/l4).
- **Re-evaluation with other seeds** | not planned now; decided after the run from the size of
  any barrier/branch crossing relative to the known two-realisation scatter.
- Mocked tests only (`tests/test_q_profile.py`, `test_launch_tycho.py`); the run is done by the user.

## 2026-10-31 — Q profile: dense grid beyond Q=1, rejected points in the GP, budget extension (user)

- **Grid** | next profile at Q = 0.28, 0.29 (compact wall), 0.95 (spherical wall), 1.1, 1.2
  (prolate side) with the same starts. `--q-grid` no longer has to end at 1: the extended branch
  starts at the grid Q closest to 1 (here 0.95) and is continued down, then up; compact goes up
  from the lowest Q as before (at 0.95 it starts from the best at 0.29 — accepted; a warm start
  from the previous profile was declined). Default grid behaviour is unchanged.
- **Smoothness check** | off for this run (`--no-smooth-check`): CRN smoothness is already
  measured; the 4 points would take 40 % of the compact budget at the wall.
- **Rejected points** | a completed evaluation with a finite penalty ≥ `FAILED_PENALTY` (1e5;
  not the 1e6 sentinel) is `rejected`: it enters the GP at its Q capped at 1e5 so cusp regions
  are not proposed again (the 2026-10-29 run repeated gh = 0.64 at Q=1), is never a branch best
  or baseline, and does not count towards `--max-failures`. Legacy `failed` records with such a
  penalty in the error text are treated alike. The penalty threshold itself is unchanged.
- **Budget extension** | on resume larger `--local-budget/--global-budget` continue every branch
  stopped by budget (trust region kept); budgets omitted ⇒ stored; smaller ⇒ refused. A
  per-Q filter was declined.
- Mocked tests only; the run is started by the user on tycho.

## 2026-11-03 — Resolve local parameters before varying the IC seed (user)

- Keep AGAMA IC seed 42 for the next parameter investigation; defer additional seed scans
  until the local parameter regions have been explored at that seed.
- Two independent local searches around the compact and near-spherical candidates are under
  discussion. Their proposed windows and budgets are in the private run notes; this is not
  approval to launch them or alter the frozen physical bounds.
- Any such search must reset the IC seed before each evaluation and use observations with
  matching seed/protocol provenance. The ordinary PCA search advances AGAMA's RNG and pools
  historical realisations, so its existing launch command does not meet this requirement.

## 2026-11-03 — Local 4D-PCA search at seed 42, near-spherical box (user)

- **Driver** | new `py/run_local_pca.py` + `launch_tycho.sh --local-pca` (harness §3j), not flags in
  the harness's `run_pca_optimization` (pool/reservation/prior logic, no per-evaluation seed).
  Evaluation path shared with the Q profile (`build_evaluator(prefix=…)`): `setRandomSeed(42)`
  before every evaluation, `exp` protocol, `.npz` ≤ 3.5 into the shared `orblib/`.
- **PCA 4D** | all four components of (Q, gh, log rh, log rho0), built as in the harness (best 30 %,
  weights exp(−ΔP/0.1), std floor 0.05 × box width), refit every 6 evaluations; the local box is
  imposed by linear constraints in PC space. GP on −log P with learned noise (as the Q profile,
  robust to outlier priors), not the harness's fixed noise on −P.
- **First run** | box Q 0.90–1.05, gh 0–0.20, rh 10–30, rho0 15–60; 60 new evaluations = 8 Sobol +
  52 TuRBO (one trust region, restart on collapse); the 30 in-box seed-42 points of the two Q
  profiles enter without recomputation (same harness SHA256 and evaluation context, checked at
  dry-run and start). Preflight runs a BoTorch self-test of the constrained proposal.
- Mocked tests only; the run on tycho is started by the user. The compact-region search will use
  the same driver with another `--box` (not decided yet).

## 2026-11-04 — Compact local search with explicit boundary starts (user)

- Prepare the compact-region analogue with the same 4D PCA, per-evaluation AGAMA seed 42,
  L24/exp evaluator and internal Upsilon search. Keep physical bounds and scientific definitions.
- **Budget:** 60 new evaluations. User selected four explicit gh=0 starts, four dispersed Sobol
  points and 52 TuRBO steps rather than eight Sobol points. The starts probe the lower-Q side;
  their other halo coordinates come from the compatible compact candidate. A fixed-coordinate
  slice is not a minimised Q profile.
- **Inputs:** only provenance-checked Q-profile observations are reused without recalculation.
  Exact compact box, coordinates and source results are private:
  `results/logs/localpca/HANDOFF_LOCALPCA_COMPACT.md` and `compact_initial_points.txt`.
- **Implementation:** optional `--initial-points` in `run_local_pca.py` and `launch_tycho.sh`;
  coordinates are evaluated before Sobol and count towards the budget. Ordered starts and file
  SHA256 are checkpointed; recorded starts are not repeated on resume. Old states without
  these fields remain compatible when no file is supplied.
- Preparation/tests only, no agent-run optimisation or tycho operations. The user launches after
  delivery and successful preflight, separately from the near-spherical run. Other IC seeds and
  J-factor work remain deferred until local parameter searches are assessed.

## 2026-11-05 — Weak-cusp local search (user)

- Same driver/evaluator as the two core searches (4D PCA, AGAMA seed 42 per evaluation,
  L24/exp, internal Upsilon); no code change. Box limited in Q to the sampled weak-cusp side
  (user chose the narrower Q range); physical bounds and scientific definitions unchanged.
- **Budget:** first stage of 24 new evaluations = four explicit fixed-shape Q starts at the
  best weak-cusp coordinates, four Sobol points, 16 TuRBO steps; extension by `--budget` on
  resume only after inspecting the result (edge hits, late improvement).
- Only provenance-checked Q-profile observations are reused as priors. Exact box, starts and
  numbers are private: `results/logs/localpca/HANDOFF_LOCALPCA_WEAKCUSP.md`,
  `weakcusp_initial_points.txt`. Run on tycho is started by the user after preflight.

## 2026-11-06 — Paired IC-seed scan of the two seed-42 optima on gray (user)

- **Models** | both: the near-spherical (m0) and the compact (m1) local-PCA optima, in one run. The
  compact point is kept because the decisive quantity is the paired gap, and gray may be a
  different AGAMA build, so only points computed in the same run are directly comparable.
  Parameters are taken at full double precision from the search states (private models file).
- **Seeds** | `42,1-20` in this order. Seed 42 first = cross-host control: it must reproduce the
  tycho seed-42 values (bit-identical or within the Q29 technical budget); otherwise gray results
  are interpreted only within this run. Seeds 1–20 share labels with the 2026-10-26 scan.
- **Run** | `launch_tycho.sh --l24 --git-results --threads=4 --models=… --ic-seeds=42,1-20` on gray
  with `TYCHO_MEM_MAX` = 3.5 GiB: ≤ 1/3 of the CPUs and ≤ 1/2 of the RAM (the `--models` default
  of 8 GiB exceeds gray's RAM). `exp`, L24, fresh orbits, no libraries; no code change.
- **Git** | launchers push only `results/` with rebase retries; concurrent tycho/gray runs write
  disjoint timestamped directories. Hand-off with commands and checks (private):
  `results/logs/seed/HANDOFF_SEED_NEARSPH_COMPACT_GRAY.md`. The run is started by the user.

## 2026-11-07 — gray launch without a delegated `cpu` controller (user; run completed)

- gray delegates only `memory pids` to the user manager and its systemd rejects `OOMPolicy` for
  scopes. Instead of an admin change, the seed scan ran inside an outer `systemd-run --user --scope`
  with MemoryMax / MemoryHigh / MemorySwapMax=0 and `taskset` to four distinct physical cores, with
  `launch_tycho.sh --no-scope --threads=4 --git-results`. Memory limit and swap ban were verified in the
  scope (`memory.oom.group=0`); CPU stays ≤ 1/3 by affinity. No code change.
- Seed-42 control failed the bit-level criterion (different build, different `GEOM_HASH`), but the IC
  stream is the same; gray results combine with tycho at the 0.01 level only. Numbers: private run NOTES.

## 2026-11-06 — Fixed-gh=1 (r^-1 inner cusp) search at seed 42 (user)

- **Why** | the cusp audit found no optimised gh≈1 model (only Sobol probes), so an exclusion
  statement needs an optimised fixed-gh=1 family. Frozen alpha=2: this is an r^-1 inner cusp in our
  family, not literal NFW (alpha=1 would need PI approval and a harness change).
- **Code** | user chose exact gh=1 over a narrow gh slab: `run_local_pca.py` accepts `NAME=v:v` in
  `--box` and searches the remaining free parameters (≥ 2) with a k-dimensional PCA/GP/TuRBO
  (§3j). All-free boxes are bit-identical; harness, evaluator, bounds and CONTRACT unchanged.
- **Run** | one run Q 0.05–1.3, gh=1, physical rh 0.5–30 and rho0 10–120; L24/exp, seed 42, internal
  Upsilon; 40 new evaluations = 6 explicit starts across Q (rho0 matched to the inner density of good fits) + 6 Sobol +
  28 TuRBO; no prior lies on gh=1 (both Q-profile states pinned for the context check). Private
  hand-off and starts: `results/logs/localpca/HANDOFF_LOCALPCA_GH1.md`, `gh1_initial_points.txt`.
  Started by the user on tycho after preflight; extension or a second-basin run decided afterwards.

## 2026-11-07 — AGAMA on fornax-dwarf: native install in ~gala, no Docker (user)

- **Host** | fornax-dwarf: Debian 13, AMD Ryzen 9 7900X (Zen 4, AVX-512), 24 threads, 61 GiB, NVMe RAID1;
  sudo needs a password, user manager delegates `cpu memory pids`, linger enabled without sudo.
- **Why no Docker** | `agama_ready.tar.gz` is a `docker save` of `agama:latest` (Ubuntu 24.04, Python 3.12,
  upstream master, `-march=native` on an unknown Intel CPU). Bit-level parity with the VM is not required
  (0.01 level suffices, as gray vs tycho); a fresh `-march=native` build on Zen 4 is safer and faster; the VM
  launchers end with `sudo shutdown` and rely on the dead rclone path. Native `launch_tycho.sh` covers the host.
- **Why not system Python** | Debian 3.13 lacks pip/ensurepip/`Python.h` without sudo; user chose Miniforge
  `~/miniforge3`, env `agamaBoTorch`, Python 3.12 (as VM/tycho). Only python+pip from conda, the rest via pip.
- **Order** | Python stack first so numpy is final (torch 2.12.0+cpu, botorch 0.18.1, gpytorch 1.15.2,
  linear_operator 0.6.1, scikit-learn 1.9.0, numpy 2.5.4) → cvxopt 1.3.2 wheel + `cvxopt.h`/`blas_redefines.h`
  from the 1.3.2 sdist → GSL 2.7, GLPK 5.0 static `-fPIC` → Eigen 3.4.0 headers → UNSIO fork (`-fPIC`), all in
  `~/Agama/extras` → `pip install --no-build-isolation --build-option=--yes .`; setup.py generated
  `Makefile.local` with `-march=native -fopenmp` and HAVE_PYTHON/EIGEN/CVXOPT/GLPK/UNSIO. AGAMA 1.0.159.
  Four transitive deps released < 7 days ago were pinned back (astropy-iers-data, python-dateutil 2.9.0.post0,
  threadpoolctl 3.7.0, mypy_extensions 1.1.0); full pins in `~/agama-install/requirements.lock`.
- **Checks** | `ldd` clean (static GSL/GLPK/UNSIO), `check_agama.py`/`check_imports.py` OK (run from outside
  the repo root, else the bare `./agama.so` shadows the package), `py/alltest` 31 OK / 1 SKIPPED (amuse),
  mocked harness tests 213 passed. Protocol, lock files and logs: `~/agama-install/` on the host.
- **Open** | preflight and a seed-42 cross-host control are run by the user; no GitHub key for private
  `results/` on the host yet (deploy key or `--offline`).

## 2026-11-07 — Free halo alpha in the near-spherical local search, PCA 5 → 4 (user)

- **Parameter** | Our frozen `alphah = 2` is the Zhao/Spheroid transition sharpness — Hayashi's alpha
  (Hayashi, Chiba & Ishiyama 2020, ApJ 904, 45; Hayashi et al. 2023, ApJ 953, 185; Hayashi et al. 2026,
  PASJ 78, 745), `beta_trans` in Wardana, Chiba & Hayashi 2025 (ApJ 982, 167). User chose Hayashi's
  flat-prior range **0.5 ≤ alpha ≤ 3** (not 0–3: AGAMA needs alpha > 0).
- **Scope** | Experimental opt-in only (`run_local_pca.py --fit-alpha`, `launch_tycho.sh`), harness §3k.
  CONTRACT, production, `alphah = 2` default and `bounds_original` unchanged; proposing alpha for
  production would need the PI.
- **Search** | Previous near-spherical box Q 0.90–1.05, gh 0–0.20, rh 10–30, rho0 15–60 plus alpha 0.5–3;
  incl=90, L24, seed 42 per evaluation, internal Upsilon. PCA of five parameters cut to **four**
  components (user's choice over 4 PCA + separate alpha); dropped component pinned at the best point
  of each refit; stop if alpha's loading on the kept components < 0.05.
- **Budget** | 80 new evaluations = 4 starts (best near-spherical point, alpha 2/0.5/1/3; alpha=2 is the
  control) + 16 Sobol + 60 TuRBO. Old alpha=2 penalties are not imported. Private starts:
  `results/logs/localpca/alpha_initial_points.txt`, hand-off `HANDOFF_LOCALPCA_ALPHA.md`.
- **Libraries** | alpha enters the hashed key with a schema marker and the `.npz` metadata; legacy keys
  and files unchanged. Mocked tests only; the run is started by the user after preflight.

## 2026-11-07 — fornax-dwarf: project times in MSK, run limits (user)

- **Time zone** | fornax-dwarf runs in system UTC (NTP-synced); other hosts use MSK. Git is unaffected
  (commits store epoch + offset), but run-directory names (`date +%Y%m%d_%H%M%S`), log lines, history
  `# Time:`/`# Start` headers and `datetime.now()` columns are zone-less local time. User chose
  `export TZ=Europe/Moscow` for user `gala` only (`~/.bashrc`, `~/.profile`); system zone and other users
  unchanged, no sudo. Convention: all project times are MSK.
- **Limits** | the free-alpha run uses at most 8 of 12 physical cores and ≤ 48 GB RAM:
  `taskset -c 0-7,12-19` (cores 0–7 with SMT siblings) + `--threads=16` (CPUQuota 1600 %) and
  `--memory-gb=44` (44 GiB ≈ 47.2 GB, swap 0). conda is not on PATH there: activate via
  `source ~/miniforge3/etc/profile.d/conda.sh && conda activate agamaBoTorch` before the launcher.

## 2026-11-08 — Q31: prepare diagnostic rh profiles at beta=3,4,7,10 (user)

- **Request** | "Подготовь диагностические профили по rh для β=3,4,7,10".
  Authorises experimental beta support and preparation, not a long AGAMA run,
  a production change, an aperture change or a new J-factor definition.
- **Implementation** | `run_rh_profile.py`, `launch_tycho.sh --rh-profile`;
  harness §3l. Explicit beta in density evaluation, library key/metadata and
  history. Even beta=3 is isolated from legacy libraries; defaults stay frozen.
- **Initial diagnostic plan** | rh=0.5,1,2,5,10,20,30 within existing bounds;
  nuisance Q/gh/rho0 use the full physical box and alpha [0.5,3].
  Four free dimensions per fixed (beta,rh), full PCA 4→4; one TuRBO/GP per cell.
  Incl=90, L24, seed-42 CRN and the existing Upsilon protocol.
- **Budget/continuation** | Up to 24 evaluations per cell including 8 Sobol,
  supplied initial coordinates and one neighbour continuation; max 672.
  Starts supply coordinates only. Per-cell checkpoints; increasing the budget
  extends every cell without replacing its original continuation coordinates.
  Finite-budget minima remain upper estimates; boundary hits are explicit.
- **Delivery** | Private starts and instructions in
  `results/logs/rhprofile/{rh_beta_initial_points.txt,HANDOFF_RH_BETA.md}`.
  Existing fornax-dwarf limits: 8 physical cores/16 SMT threads, 44 GiB, swap 0.
  A synthetic full-4D BoTorch self-test passed on that host from a temporary
  code copy, without importing/evaluating AGAMA; host repository untouched.
- **Remaining** | Radial J decomposition and inclusion of outer tracers were
  not requested in this preparation task; tracked separately in Q32.

## 2026-11-10 — Local refinement of the extended family at fixed rh, stage A (user)

- **Request** | "создай файл стартов и инструкцию … Этап B пока не надо" after the completed
  Q31 rh/beta profiles left most large-rh cell winners at their inherited starts.
- **Design** | Existing `run_rh_profile.py` / `launch_tycho.sh --rh-profile`, no code change.
  beta=3,10; rh=30,20,10,5 (continuation from larger rh); local search box
  Q 0.93–1.05, gh 0–0.05, rho0 25–70, alpha 1.5–3 (optimisation aid, physical bounds unchanged).
  20 evaluations/cell: 2 starts + ≤1 continuation + 4 Sobol + TuRBO; ≤160 total; `.npz` only
  at penalty ≤ 1.25. Seed-42 CRN, L24, incl=90, apertures and Upsilon protocol unchanged.
- **rh stays fixed per cell** | A free local rh drifts to the upper edge of its window
  (the free-rh [10,30] alpha search ended at 29.93), and PCA 5→4 would pin a data-dependent
  direction at the anchor. Full 4D PCA per fixed (beta, rh) keeps the profile well defined.
- **Deferred** | Stage B (compact family at rh=2,5); beta=4,7 only if beta=3 and 10 disagree;
  paired IC-seed check of refined optima if the profile is flat at the 0.001–0.01 level.
- **Delivery** | Private `results/logs/rhprofile/{rh_local_extended_starts.txt,HANDOFF_RH_LOCAL_A.md}`.

## 2026-11-10 — Inclination fan: shared orbit basis, scope and driver (user)

- **Question asked** | Can the same orbit libraries be reused for other inclinations if the
  change of the stellar shape turns out to be unimportant?
- **Finding (code, not opinion)** | Stored `.npz` cannot be reused at another inclination at
  all: `TargetLOSVD::addPoint` applies the `(alpha,beta,gamma)` rotation during integration
  and `finalizeDatacube` folds the cube into apertures, so the projection lives inside
  `matrix_kinem`, and trajectories are not recorded. Reuse can only mean sharing everything
  before the projection (potential, ICs, integration: `orbit_s ≈ 400 s` vs `solveOpt ≈ 11 s`),
  i.e. one `agama.orbit` call with one LOSVD target per inclination.
- **Refinement of the premise** | The shape question is narrower than it looked: the
  observations do not depend on `incl` (doc 07 §2), and the aperture masses and
  `DensityDataset` constraints are rebuilt from the exact `axRZst(i)` of each member for
  free. Only E1 (stellar quadrupole in the potential) and E2 (IC sampling density, a basis
  choice) stay approximate; the reference member remains exact.
- **User answers** | Range 70–90° only; the purpose is numbers for the article; nothing is to
  be run yet beyond the free diagnostics; the code goes into a new driver `py/run_incl_fan.py`.
- **Delivered** | `py/run_incl_fan.py` (`--dry-run`/`--summarize` stdlib-only, `--diagnose`
  without orbits, `--benchmark`, `--fan`) and `tests/test_incl_fan.py` (22 tests, no AGAMA).
  Production, `CONTRACT` and the harness script are untouched; fan rows go to
  `incl_fan_*.txt`, matched by no pool glob. Harness runbook §3m.
- **Blocked** | Any fan run meant to produce article numbers waits for Q33 (A: screening only,
  final numbers recomputed exactly; B: published with a measured E1+E2 systematic; C: no fan).

## 2026-11-11 — Devin sessions continue on fornax-dwarf; plans and summaries in results/doc (user)

- **Request** | Move the non-git Devin hand-off artefacts into the private `results` repo
  (new folder `doc`) and continue the same dialogues on fornax-dwarf.
- **In git (private results/doc)** | `plans/` (project plans from `~/.devin/plans`), `summaries/` and
  `summaries_compaction/` (from `~/.local/share/devin/{,cli/}summaries`), `SESSIONS.md` index and the
  read-only generator `export_sessions.py`. Moved, not copied: originals removed after a byte comparison.
  Personal sessions (non-project working directory or an explicit id list) are excluded.
- **Not in git** | `sessions.db` (2.5 GB): consistent `sqlite3` backup, `working_directory`
  `/home/wind/Agama` → `/home/gala/Agama` in the copy only, zstd (154 MB) + sha256-checked transfer to
  `~gala/.local/share/devin/cli/` (mode 600, dirs 700). Integrity and row counts equal to the source.
  Server permissions `config.json` with `/home/wind` → `/home/gala`. Devin versions equal (3.12.43).
- **Rule** | One authoritative host per dialogue: from now on fornax-dwarf. The local DB is an
  archive; two copies diverge and cannot be merged. The copy also contains the user's personal
  sessions (dir mode 700 on a shared host); delete them with `/rm-session` if undesired.

## 2026-11-11 — Stage-A rh refinement analysed (user)

- **Outcome** | Run `rhprofile_…_20261110_131919` (fornax-dwarf, 160 evaluations, exit 0): shared
  coordinates reproduce penalty/Upsilon bit-for-bit; the transplanted free-alpha finalist stays best at
  rh≥10 for beta=3 and 10; both branches still decrease to the rh=30 edge. Only beta=10, rh=5 moved
  (alpha at its upper bound, not converged). No bound, aperture or production change follows.
- **Next** | Stage B stays deferred. Recommended follow-ups are recorded in STATUS (Q32-A J along the
  profile; optional paired seeds and a Q scan near Q≈0.99); none is started without a user request.

## 2026-11-11 — Fan stage-0 diagnostics: observed data depend on incl; driver corrected (agent)

- **Run** | User ran `run_incl_fan.py --diagnose --l24` on fornax-dwarf (m0/m1 finalists, grid
  70–90, reference 80); agent re-ran it after the fix. No orbits, no penalties; private
  `results/logs/inclfan/NOTES.md`, REGISTRY row.
- **Finding** | The 2026-11-10 premise "observations do not depend on `incl`" (doc 07 §2) is
  false for the current code: with `symmetry='t'` `TargetLOSVD::addPoint` bins every observed
  star together with its z-flip, which lands at `(x, y_ cos 2i)` with velocity `-vl cos 2i`.
  The observed dispersion falls with `incl`; in penalty units the data change is large at
  70–80°, comparable with the best penalty at 85° and negligible only near edge-on.
  `incl = 90` results are unaffected. Production is identical. Doc 07 annotated; CONTRACT
  untouched — PI question Q34 (recommended: bin the data in the edge-on placement).
- **Driver fix** | `faf535d` gave every fan member the harness (reference-incl) data. Now
  `observed_constraints()` rebuilds `ghm_val/ghm_err` per member exactly as the harness would
  (seed-42 bootstrap; harness member keeps the harness arrays); D4 reports the shift in penalty
  units with a self-check (passed: zero difference at the harness inclination); `--bootstrap`
  removed. Mock Target now applies the z-flip; 22 tests pass.
- **Other checks** | Aperture-mass control at quadrature level (pipeline sound). E1 grows away
  from the reference and is larger for the low-density extended halo; a two-reference fan is
  preferable for 70–90. Small compared with the data effect at every `incl ≠ 90`.

## 2026-11-12 — gh_id variants of the observed GH data and two check drivers (user request)

- **gh_id** | The reserved `--gh-id` now selects the data definition (Q34/Q35):
  0 nominal (unchanged, verified bit-identical to HEAD on real AGAMA: cube, GH values/errors,
  constraints, GEOM_HASH, evaluation context); 1 observational Target `symmetry='n'` + paired
  bootstrap noise of the doubled copy, model Targets `'t'` (gh_id=0 libraries valid, same key);
  2 as 1 with model Targets `'n'` (own `orblib_key` marker, library storage refused). Diagnostic
  only; CONTRACT and production keep gh_id=0 until Q34/Q35 are answered.
- **Drivers** | `run_ghid1_reuse.py` (existing libraries, integration blocked, gh_id=0 control
  on the same library) and `run_ghid2_rebuild.py` (fresh integration at the row's IC seed, not
  stored), shared code in `ghid_check.py`; isolated `ghcheck_*` histories under their gh_id.
- **Points (user)** | Best near-spherical with any alpha and the best point of the compact
  minimum, selected at run time from the seed-42 l24 `search.tsv` tables (frozen beta). The
  compact library was built on tycho (other `GEOM_HASH`); it is used on another host only with
  `--allow-foreign-geometry`, the gh_id=0 control measuring the offset.
- **Not run** | No evaluation yet; only the no-orbit verification (private
  `results/logs/ghcheck/verify_20261112.{py,log}`).

## 2026-11-13 — gh_id=3: Q35 alone (user request, follow-up 1 of the gh_id checks)

- **Why** | gh_id=1/2 changed the data symmetrisation and flipped or blew up the family ranking;
  the article-relevant question is whether the gh_id=0 ranking survives the bootstrap fix only.
- **What** | `GH_VARIANTS[3] = ('t','t',True)`: data Target and model Targets `'t'`, paired noise of
  the doubled copy. No-orbit check on real AGAMA: datacube and GH values bit-identical to gh_id=0,
  errors larger (as in Q35), same `orblib_key`, own evaluation context. Driver
  `run_ghid3_reuse.py` = mode reuse with gh_id=3 (stored libraries, integration blocked, gh_id=0
  control). Prepared, not run.
- **Run (2026-11-13, user)** | `run_ghid3_reuse.py` on both finalists: penalties barely change, the
  near-spherical family stays better with a slightly smaller gap, Upsilon essentially unchanged.
  The earlier expectation (penalty ÷ squared error factor) is refuted: re-solved residuals grow
  with the errors (regularisation-limited fit). Q35 text corrected; numbers private
  (`results/logs/ghcheck/NOTES.md`).

## 2026-11-13 — gh_id=2 vs integration time (user request, follow-up 2 of the gh_id checks)

- **Question** | Is the gh_id=2 gain of the near-spherical model (unsymmetrised library absorbs the
  major-axis asymmetry of the 'n' data, the compact one does not) physical, or an artefact of
  incomplete phase mixing: nearly planar orbits precessing slowly (rate ∝ potential flattening)
  that are not z-symmetric within intTime=100 Tcirc?
- **Prepared** | `run_ghid2_rebuild.py --int-times …` (objective's `intTime`, recorded and checked),
  `--with-gh1` (the 't' model on the same ICs as the floor reference), `--family`. Planned run:
  near-spherical, intTime 100/300/1000, gh2 and gh1 → 6 integrations, cost ∝ intTime. Prediction
  of the artefact hypothesis: gh2 rises with intTime towards the gh1 level, gh1 stays flat;
  T=100 must reproduce the 2026-11-12 values. Libraries are never saved at intTime ≠ 100.
- **Run (2026-11-13, user)** | Near-spherical, intTime 100/300/1000, gh2 and gh1 on identical ICs
  (T=100 reproduces the earlier values). gh2 rises steeply with intTime and is not converged at
  1000 Tcirc → its advantage is largely incomplete phase mixing (hypothesis supported). gh1 —
  the symmetrised model — rises too, so the penalty of the standard library depends on intTime.
  Numbers private (`results/logs/ghcheck/NOTES.md`); PI question Q36.

## 2026-11-15 — gh_id=4: model Targets 'a' vs integration time (user request, Q36-D)

- **Why** | The potential is axisymmetric, the model Targets use `'t'` (no azimuthal averaging of
  the recorded points); `reference.tex` asks the Target symmetry to match the potential. Q36-D
  hypothesis: `'a'` removes the finite-time graininess behind the intTime dependence of Q36.
- **What** | `GH_VARIANTS[4] = ('t','a',True)`: observed data as gh_id=3 (data Target `'t'`, paired
  noise of the doubled copy), model Targets `'a'`; own matrices (`_msym-v1_a` key marker,
  `--save/--reuse/--stream-orblib` refused), own history id/evaluation context. Driver
  `run_ghid4_rebuild.py` (mode rebuild, gh_id=4); `--with-t-model` (alias `--with-gh1`) adds the
  't' model with the same data (gh_id=1 for 2, 3 for 4). Not an approved definition.
- **Run (2026-11-15, started by the assistant on user request)** | both finalists, intTime
  100/300/600/1000, 8 fresh seed-42 integrations, nothing stored, ≈2 h. First point
  (near-spherical, T=100): with the same data and ICs the `'a'` model fits far worse than the
  `'t'` model — the near-spherical fit quality relies on orbit contributions that are not
  azimuthally mixed. Numbers private (`results/logs/ghcheck/NOTES.md`).
- **Result (all 8 rows, status ok)** | With `'a'` the penalty converges ≈ 1/intTime (little change
  beyond 300 Tcirc): Q36-D confirmed. Both finalists fit much worse than with `'t'`; the ranking
  of the two points reverses (compact better) at every intTime; the near-spherical Upsilon rises.
  The near-spherical preference of the `'t'` searches is, for these points, a non-equilibrium
  artefact (orbits not mixed in azimuth). PI question Q37 (adopt `'a'` for model Targets).

## 2026-11-15 — sky-plane data symmetrisation: design choices (user, plan stage)

- **Context** | Applying `symmetry='t'` to observed stars places them at an assumed depth/velocity
  direction and reflects them in intrinsic axes; the images are exact only at incl=90 (Q34). The
  admissible symmetries of the projected LOSVD follow without unknown coordinates: point symmetry
  P (-u,-w,-v) for any point-symmetric model; for an axisymmetric, z-symmetric, phase-mixed model
  additionally (-u,w,-v) and (u,-w,v) at any inclination (bi-symmetry).
- **Found** | The LOSVD Target uses `gamma=gamma2`, which rotates the already posang-rotated data
  back to east/north: apertures (built in the major-axis frame) are applied 47.7° off the galaxy
  axes, with very uneven star counts (harness and production; data and model consistent). Q38.
- **Decided (user)** | new data modes use Target `gamma=0`; the folded modes keep ≈25 apertures
  (n_bin of real stars chosen accordingly); the old data processing (`'t'` + doubling, gamma2)
  stays in the experimental harness only as an explicit legacy/control mode. Production frozen.

## 2026-11-15 — sky-plane data symmetrisation implemented (user request "выполняй")

- **What** | Harness `--data-sym none|point|bi` + `--model-sym t|a|n` (+ `--n-apertures`, default
  25) and `--target-gamma posang|zero`; `'t'` is no longer used for the observed stars in the new
  modes (data Target `'n'`, each star once, apertures in the fold region, mirror images + one fold
  operator for data and model, Target gamma 0). Legacy (default) is bit-identical and stays as
  the control. `dsym_code` metadata + `intTime` now checked on local reuse. Driver
  `run_datasym_compare.py` (one shared integration per point/intTime for all variants). Harness
  doc §3o; tests `test_datasym.py`, `test_datasym_compare.py`.
- **Verified without orbits** | legacy identical; 25 apertures; exact image folding of the
  Sersic aperture masses and of the velocity axis; bi data identical at incl 70/90; at incl 90 the
  legacy `'t'` data equal the bi fold, at 70 not. Not an approved scoring definition (Q37/Q38).
- **Runs (2026-11-16, both finalists, seed 42, shared integration)** | incl 90 at intTime 100 and
  1000, incl 70 at 100; numbers private (`results/logs/ghcheck/NOTES.md`). Controls reproduce the
  gh3/gh4 values bit-for-bit. With model `'a'` the compact point is better under every data
  definition and the penalty is converged in intTime; the near-spherical preference survives only
  in the production-like combination (legacy data, misaligned apertures, `'t'` model, intTime
  100). Point-folded data carry a halo- and intTime-independent excess over the bi-folded data
  (their non-bisymmetric part; significance needs a noise calibration). The new data are identical
  at incl 70 and 90; legacy data at 70 have a markedly lower velocity dispersion (z-flipped copies
  carry −vl·cos 2i), biasing Upsilon low — legacy incl<90 results are biased (Q34).

## 2026-11-16 — aperture geometry flags for the folded data modes (user request)

- **Decided (user)** | add `--r-max X|none`, an equal-weight ring rule (`--rings quantile`) and use
  `--n-apertures` for an aperture-count scan; experimental harness only, defaults unchanged
  (legacy rejects the new flags; r_max = 2.1 stays the CONTRACT value until the PI decides).
- **Why** | the 1000-pixel limit that motivated r_max = 2.1 lives in
  `schwarzlib.makeGridForTargetLOSVD`, which the harness never calls (explicit non-uniform grid);
  the greedy ring rule leaves uneven outer apertures (bi/25: 64–169 stars vs 113).
- **Prepared, not run** | scan bi + model `'a'`, 12/25/50 equal-weight apertures, both finalists,
  incl 90, one shared integration, greedy Ba as the control (harness doc §3o); user: intTime 200
  and every variant library saved (driver `--save-orblib`, smoke test of the save path first).
- **Run (2026-11-17)** | scan done (numbers private, `results/logs/ghcheck/NOTES.md`): the family
  ranking is the same at 12, 25 and 50 apertures; equal-weight rings at 25 lower the penalty
  slightly without changing the gap or Upsilon; at 50 apertures (~57 stars) the GH fit shows a
  small-N bias (lower sigma and Upsilon). 25 apertures remain the working choice.

## 2026-11-17 — mock-data calibration prepared (user request; not run)

- **Decided (user)** | experiments E1 (perfect-model penalty at 12/25/50 apertures, Upsilon
  bias), E2 (family discrimination), E3 (point vs bi excess); 100 mocks per truth for 25
  apertures and E3, 50 for 12/50; truth = Ba-A25-q fit of the real data with the model LOSVD on
  the A50 cells of the same integration (no new integration for E1/E2).
- **Implemented** | `py/run_mock_calibration.py` (harness doc §3p), `tests/test_mock_calibration.py`,
  local launcher `results/logs/mockcal/launch_mockcal.sh` (E3 integration, prepare with controls,
  smoke, parallel shards, summary). Harness and production unchanged.

2026-11-18 — PI: use zero spatial PSF for the new experimental sky-plane calculations (Ba).
Recompute rather than reuse 10 pc libraries; retain the legacy control and frozen production.

2026-11-18 — PI (Q39, experimental harness only): `mixture` is the sky-plane default.
Use membership-weighted per-aperture velocity error kernels after Upsilon scaling in both
scoring paths. Keep intrinsic orbit libraries reusable across scoring modes, keep `none`
as control and keep legacy/production unchanged. No inference on Upsilon or J until refits.

2026-11-18 — User: re-run the mock calibration with spatial psf=0 and mixture scoring before any
Upsilon/J inference. Truth = mixture fit of the real data (Ba-A25-q, intrinsic A50 LOSVD of the same
integration), one measurement error per mock star, E1/E2/E3 as before plus E1N (paired `none` refit of
the A25 E1 mocks). New libraries only (old 10 pc scans are incompatible); launch left to the user.

2026-11-18 — User: in the local searches of the new scheme (Ba-A25-q, psf0, mixture, T200) alpha is
**free in both families** (`--fit-alpha`, alpha ∈ [0.5, 3]); this answers the alpha question of the
local-search handoff. Before any search code, measure the IC noise of the penalty (handoff §5 step 0):
the two Ba-A25-q finalists with explicit alpha (compact 2.0, nearsph 2.937), seeds 42 (control: must
reproduce `report_pair.json` bitwise) and 1–20, seed-major, one target Ba-A25-q, no libraries saved
(`run_datasym_compare.py --ic-seeds`, harness doc §3o). The search-code changes (handoff §4) and the
PCA weight/threshold choices follow from the measured scatter in a separate plan. Launch left to the user.

2026-11-19 — User (new-scheme local search, compact family first): free-alpha TuRBO search (`--fit-alpha`,
PCA 5→4) in Ba-A25-q / psf0 / mixture / intTime 200 / CRN seed 42 in the extended box Q 0.18–0.36,
gh 0–0.3, rh 1–8, rho0 30–120, alpha 0.5–3 (inside `bounds_original`); budget 60 = 1 initial (the compact
finalist with alpha 2.0, which is also the bitwise control against `report_pair.json`) + 16 Sobol + 43 TuRBO;
PCA weight temperature 0.3 (scaled to the measured IC noise), `improve_rel`/`cutoff_start` unchanged; the
library of every evaluation is saved (by the harness, folded) for the later mock calibration of Δ and σ.
Driver options: harness doc §3q. Code and tests committed separately; launch left to the user (private
tmux launcher in `results/logs/localsearch/`). The near-spherical search follows separately.

2026-11-20 — User (new-scheme local search, near-spherical family): same protocol as the compact search
(free alpha 0.5–3, PCA 5→4, Ba-A25-q / psf0 / mixture / intTime 200 / CRN seed 42, 8 threads, weight
temperature 0.3, every library saved by the harness) in the extended box Q 0.85–1.15, gh 0–0.3, rh 8–30,
rho0 10–80 (rh = 30 and gh = 0 are the frozen `bounds_original` edges); budget 90 = 2 initial + 16 Sobol +
72 TuRBO. Initial point 0 is the near-spherical point of the seed-42 pair control (bitwise control);
initial point 1 is the best alpha = 2 near-spherical point of the old-scheme search, giving a new-scheme
alpha = 2 reference for the production J code. Private tmux launcher in `results/logs/localsearch/`;
launch left to the user.

2026-11-21 — User (new-scheme Q profile at free alpha, after the near-spherical search ended in the low-Q
corner of its box): fixed Q = 0.4, 0.5, 0.6, 0.7, 0.8 through the box (`Q=v:v`), gh, rh, rho0, alpha free,
same protocol as the two local searches, about 30 evaluations per Q. `run_local_pca.py --fit-alpha` now
accepts fixed Q/gh/rh/rho0 (alpha must stay free); with four free parameters the PCA keeps all four.
Design choices of the launcher (private, `results/logs/localsearch/`): a one-evaluation control that must
reproduce the near-spherical best bitwise (no seed-42 reference exists at the new Q values); box gh 0–0.5,
rh 2–20, rho0 10–120, alpha 0.5–3 (covers both bests); 3 initial points per Q (compact-best shape,
log-linear interpolation, near-spherical-best shape) + 8 Sobol + 19 TuRBO; Q order coarse to fine.
Launch left to the user.

2026-11-22 — User: test the stellar half-light radius on the best existing library only,
outside the ongoing search, with two dedicated cores and a 4 GiB hard limit. Refit the
density and aperture-light constraints on the same matrices; no change to the frozen
radius or its production use. A rebuild in a different potential is a separate decision.

2026-11-22 (follow-up) — User authorized one new library at the same halo point, with
the corrected stellar radius in the potential, initial conditions and light targets.
Keep it outside all search stores and fit the saved library with the same protocol.
Same two-core, 4 GiB budget; neither production nor the active search adopts this radius.

2026-11-22 — User/PI (Sersic radius): AGAMA's Sersic `scaleRadius` is the projected half-mass
radius, so the code value is R_e = 20.1′, not the paper's Sersic scale radius r_s = 16.4′
(R_e = r_s·b_m^m ≈ 20.0′ for m = 0.80, inside the ±0.2′ error of r_s). CONTRACT updated with
this approval; production files stay frozen (diff in Q40). Experimental harness: `scaleRst =
sc*20.1/60`, hard-coded, no switch; the nominal Sersic id becomes `ser_id=1` (default),
`ser_id=0` (16.4′) is refused at start, `>1` stays reserved for perturbations. `ser_id` is in
`EXP_ID`/`HISTORY_ID`, pool globs, library names, required `.npz` metadata and the evaluation
context, so 20.1′ histories and libraries never mix with the 16.4′ ones; libraries also record
`sersic_re_arcmin = 20.1`, which reuse/archived checks, `run_q_profile.save_library` and
`run_mock_calibration` require. Shell launchers' EXP_ID moved to `_ser1`. Every earlier result
(local searches, Q profile, icnoise, mockcal, production) is a 16.4′ result. Next: compact
free-alpha local search with 20.1′ in the previous box, budget 90 (2 initial: previous best and
the alpha=2 finalist; 16 Sobol; 72 TuRBO), no bitwise control (no 20.1′ reference exists).

2026-11-23 — User/PI: before repeating the Q profile, prepare a free-Q near-spherical search
at the corrected Sersic radius, using the compact search protocol. Keep Q 0.85–1.15, rh 8–30,
rho0 10–80 and alpha 0.5–3; widen only the local gh box to 0–0.5, not `bounds_original`.
Budget 60 = 2 starts + 16 Sobol + 42 TuRBO. Use the coordinates of the classical and previous
edge points, not their scores or libraries. No numerical control at the old radius. Keep the
new history and every folded library in separate `nearsph` / `re201` paths. Launch is manual.

2026-11-24 — User: prepare the launch of a fixed-Q profile at the corrected Sersic radius,
as planned: first a one-evaluation replay of the corrected near-spherical best at its exact
Q (must reproduce penalty, Upsilon and ICs, else stop), then Q = 0.5, 0.8, 0.4, 0.6 with
30 evaluations each (3 starts from the two corrected bests and their interpolation, 8 Sobol,
19 TuRBO); gh 0–0.5, rh 2–20, rho0 10–120, alpha 0.5–3 free; same protocol as the
corrected local searches; every library saved in its own store. Q = 0.7 deferred. Private
launcher with a series STOP marker and verified resume; launch left to the user.

2026-11-25 — User (follow-up of the corrected-radius fixed-Q profile): extend the Q = 0.5, 0.6,
0.4 slices in place from 30 to 50 evaluations (resume of the same TuRBO states, nothing
re-evaluated), and run a new series with slices Q = 0.35 and 0.30 (replay control + 30 each:
4 starts = the three of the first series + the shape of Q050 record 29 of the first series,
8 Sobol, 18 TuRBO). Same protocol and box. The private launcher gained `EXTEND` (only with
`RESUME=1`; budgets only grow, recorded per series) and `SLICES` (fresh series only); the first
series' inputs still regenerate byte for byte. Launch left to the user.

2026-11-26 — User: free disk space by deleting the local orbit libraries of the legacy `'t'`
model (no `dsym_code`; d1_nb250, ser0 = 16.4′, intTime 100): every `.npz` in `py/orblib/` and
`py/orblib_tycho/` (each file checked before deletion) and the four symlinks to them in
`py/orblib_ghcheck/reuse_gh{1,3}_*`. No manifest kept. All `'a'` libraries (`dsym_code` 321,
`py/orblib_ghcheck/`), including the ser0 ones, are kept. History rows and reports untouched.
Consequence: `ghid_check.py` reuse (gh_id 1/3) on those points and IC comparisons against these
libraries (`ic_library` in rebuild / `run_datasym_compare`) need a fresh integration.

2026-11-26 — User (after the corrected-radius profile follow-up): prepare (1) a free-Q search
between the two families, box Q 0.40–0.65, local gh cap raised to 0.8 (rh 2–20, rho0 10–120,
alpha 0.5–3; `bounds_original` and rho0 ≥ 10 unchanged), 60 = 3 starts (exact bests of the
Q050/Q060/Q040 slices) + 16 Sobol + 41 TuRBO, start 0 a bitwise replay control of Q050 id 38;
then (2) extend the Q = 0.30 slice to 50 and run a new series with a Q = 0.32 slice (existing
4-start rule, gh cap 0.5 kept for comparability). New private launcher for (1); the profile
launcher/helper unchanged. Launch left to the user.

2026-11-27 — User/PI (answer to Q41, option b): lower the rho0 floor to 3.0 in the experimental harness
only (`bounds_original` in both places of `Fornax_P21_PCA_w3Sersic_orblib_exp.py`); production
`_yaVM.py` keeps 10. The evaluation context does not contain the halo bounds and the objective clips
to them, so evaluations inside the old bounds stay valid; each reuse is checked by a bitwise replay.
Continue from the histories (warm start, no re-evaluation): `run_local_pca.py` imports free-alpha
local-PCA states as priors (stored bounds inside the current ones, same context/scheme); with a changed
harness only after a one-evaluation control run of the current code reproduced one of those records
(`--prior-control`). Runs prepared: intermediate (Q 0.40–0.65, gh 0–0.8, rh 2–30, rho0 3–120; 60
priors, 2 probes at rho0 6/4 + 38 TuRBO), compact (Q 0.18–0.36, gh 0–0.5, rh 1–30, rho0 3–120;
110 priors, 40 TuRBO), Q = 0.32 slice (gh 0–0.5, rh 2–30, rho0 3–120; 30 priors, 20 TuRBO), each after
its control replay. Old private launchers pin the previous harness and now refuse to run. Launch by the user.

2026-11-28 — User: near-spherical branch with the experimental rho0 floor 3, warm-started, box Q 0.70–1.15
(bridging the gap to the intermediate branch), gh 0–0.5, rh 2–30, rho0 3–120, alpha 0.5–3; priors = the
corrected near-spherical search and the Q = 0.8 slice (same harness, one context); a bitwise replay of the
near-spherical best first; 40 new evaluations (2 probes below the old floor + 38 TuRBO). Same harness and
driver as the 11-27 warm series; the private launcher gained `SET=nearsph`. Launch by the user.

2026-11-28 — User: paired IC seeds (42 control + 1–20, seed-major, nothing saved) of the two R_e = 20.1′
minima — compact (warm rho0-floor-3 series, compact stage) and intermediate (free-Q intermediate search) —
with their recorded free alpha; the near-spherical edge point is not included. `run_datasym_compare.py`
gained `--points-localpca` (the local-search record is the point and its seed-42 control, with
scheme/context checks) and pairwise differences in `--summarize-seeds` (compact − nearsph output
unchanged). Rejected: a private helper writing imitation `report_dscmp`/`report_pair` files (no checks of
the evaluation context). Diagnostic of IC noise at fixed points only, not of family discrimination by the
data. Launch by the user.

2026-11-29 — User: experimental rho0 floor lowered from 3 to 1 (both `bounds_original` in the experimental
harness; production keeps 10, CONTRACT marks it experimental-only), for a fixed-gh=1 (NFW-like inner cusp)
search in the corrected-radius scheme after earlier searches reached the previous floor. Only the
clipping range changes (the evaluation context does not include the bounds), so points inside the old bounds
evaluate identically; the harness sha changes, so pinned private launchers of finished runs refuse and
warm starts from older states need `--prior-control`. Test of the stored-bounds refusal moved to rho0 0.5.

2026-11-30 — User: test the outer velocities as a prediction, not a refit. Replay the two
selected models using only the historical cut-sample apertures; freeze their orbit weights and
Upsilon before predicting one disjoint, angle-pooled outer annulus with the same velocity
folding and measurement-error convention. Assess velocities only (no aperture-mass residual).
This diagnostic neither changes the production penalty nor adds entries to the search history.

2026-11-30 — User: follow up with a stepped outer polygon sharing the old terminal edges;
include all additional members, update only affected observations, and retain the inner
intrinsic projections. For the same two finalists prepare both frozen predictions and joint
refits, timing archive extension against an independent full rebuild on matched ICs and
targets. Persist only a parent-bound ring delta, not a full duplicate; do not replace old
libraries or start the real benchmark while preparing the launcher.

2026-11-30 — Local ring-extension batch plan: refit Upsilon and the common orbit
weights for each fixed halo immediately after validating its delta. Write the joint
score to a separately tagged, resumable stepped-geometry history, never to the
cut-sample search history. A completed projection alone is not a completed fit.

2026-12-04 — User: prepare the ring-only rescoring (joint 26 apertures, Upsilon refit) of the 331
Sersic 16.4′ (`ser0`) libraries as a diagnostic, not mixed with `ser1`. Option A: the harness that
built them (commit 10d0c4f, SHA-256 pinned) is extracted from git and imported; the current harness
keeps refusing `ser_id=0`. Option (a): a paired A/B benchmark of the two seed-42 mock points first
(reference deltas and joint scores), then the batch. `run_stepped26_benchmark.py` is not edited (its
SHA is pinned in the finished ser1 artifacts); the ser0 benchmark is a thin module on top of it, and
`run_ringonly_local.py` gained `--scheme ser0`, an IC gate and `--old-control`. Launch by the user.

2026-12-06 - User: do not add orbits in the superseded 16.4' scheme. Develop the stellar
velocity measurement-error diagnostic on its fixed inventory: reuse each parent's density
and inner LOSVD matrices and its matching ring delta. No new halo points or IC integrations.
The catalogue noise model and number of realizations are proposals, not approved run settings.

2026-12-06 - User: plan a paired star-level pilot with 20 catalogues on selected ser0
models. The same catalogue is used across competing models; the unperturbed replay is
separate. Plan only, not a launch or an extension of the orbit inventory.

2026-12-06 - Velocity-error pilot driver `run_velnoise_ser0.py`: reference = first compact role;
r=0 control must reproduce the ring-only history before any perturbed fit; the inner 25 GH rows of
each catalogue are rebuilt from its own velocities (not copied). Launch by the user.

2026-12-06 - User: extend the velocity-error test to all 331 ser0 parents on the same 20 catalogues
(new driver `run_velnoise_ser0_all.py`; the pilot driver stays unchanged). Model-major, r=0 control per
model, failed perturbed fits recorded and excluded from the summary. Launch by the user.

2026-12-07 - PI: distinguish spherical (`r`) and cylindrical (`\tilde R`) radii in
manuscript notation; keep the projected elliptical radius (`R`) and halo spheroidal
radius (`\tilde r`) distinct. Editorial only; no change to the model or stored results.

2026-12-07 - PI selected archived-Upsilon control plus four new regularization
strengths for a paired ser0 diagnostic on the original catalogue. Refit Upsilon
and weights only for the new strengths; recover control weights at archived Upsilon.
Keep signed per-aperture residuals. Prepare a local handoff for planning and
launch-command preparation; the PI launches separately. Production remains unchanged.

2026-12-08 - User/PI: regularization diagnostic on ser0 (`run_regul_ser0.py`, new driver; old drivers
unchanged). Lambda grid 1 (control, archived Upsilon, no search), 0.1, 0.3, 3, 10. Libraries selected by
the joint ring-only penalty, P - P_min <= 5. Coverage and inventory details are in the private
`results/doc/LOCAL_RUN_CONTEXT_20261223.md`. Excluded parents are listed in the manifest, nothing is deleted.
Cut check in the pilot: if any model's gap to the lambda=1 compact
best shrinks by more than 2.5 (D/2) at some lambda, widen the cut in a new run directory. Launch by the user.
2026-12-08 - Regularization run as one chain (`launch_regul_ser0.sh --chain`): preflight, pilot, `--check-pilot`
gate (all pilot pairs ok, cut check passed), then the full run; any failure stops the chain. A crossed
lambda x velocity-error test is deferred: only if the measured-catalogue scan shows lambda moving the family
contrasts by an amount comparable to the noise spread, on the family bests only. Launch by the user.

2026-12-08 - Regularization control arithmetic fix: preserve the benchmark's native GH
dtype when squaring/summing before adding the mass residual. Keep strict archival
penalty, weight-digest and aggregate checks; compare JSON residual recomputation with
the existing decomposition tolerance. New run directory after the driver hash change;
do not rewrite the failed run's manifest. No real fits started during the repair.

2026-12-08 - User: the ser0 (16.4') diagnostics are complete; delete the ser0 ring-only parent libraries to
continue with R_e = 20.1', keeping a reference set (benchmark controls, family bests + cut edge,
regularization bests, velocity-error winners). Delete only the approved inventory via the local
`results/logs/prune_ser0_parents.py` (inventory with SHA-256 checked against the history, `--apply` with an
explicit file count, refuses on any change or a running Fornax job). Ring deltas, histories, results, the
mockcal/apscan ser0 libraries and all ser1 libraries stay. Deletion is run by the user.

2026-12-08 - User: next session develops the ser1 (R_e = 20.1') counterpart of the regularization
diagnostic with per-aperture signed residuals and several lambda per loaded library; handoff
`results/doc/HANDOFF_ser1_regularization_residuals_20261208.md`. Open for the PI there: selection (all 766
recommended), lambda grid, family labels by source (not Q), number of model-parallel workers. Launch by the user.

2026-12-08 - PI settled the ser1 scan scope: all parents, extended lambda grid
(control 1 plus 0.03, 0.1, 0.3, 3, 10, 30), source-based families including bridge
in intermediate and separate fixed-Q slices. Use paired stellar catalogues at every
lambda. First test inclinations at the best archived halo: distinguish frozen
edge-on response, reprojected edge-on trajectories, and inclination-specific
dynamics; compare frozen vs rebuilt sky apertures. Persist new libraries as
trajectories only in this point experiment. Review its results before deciding on
inclinations for the scan; the scan neither integrates nor writes orbit libraries.
Catalogue counts and 6 vs 8 fit workers are planning/benchmark choices, not PI
decisions. No calculations authorized by this handoff.

2026-12-08 - Point-fan implementation: validate a two-resolution subset against native
Targets at edge-on and the lowest requested inclination before building full trajectories.
Reuse pilot trajectory chunks; keep direct comparison matrices only in memory. Alias
fixed/rebuilt apertures only after independently checking sky grids, polygons, signed
images and membership at each angle. The private launcher has no scan stage. Numerical
budgets and sampling defaults are documented in `results/doc/COMMAND_ser1_pointfan.md`;
they are implementation choices to validate, not scientific bounds or PI fit results.

2026-12-08 - User requested reusable process parallelism for projections and fits.
Keep the native integrations sequential by angle. Distribute orbit blocks and
independent fits, not terms within a solve; share matrices in RAM without adding
an on-disk matrix library. The local launcher uses up to eight pinned workers;
one and six are supported for serial checks and throughput/memory comparisons.
Do not loosen the archive or projection gates. No full-run speedup is assumed.

2026-12-08 - For the requested single-orbit native-replay test, record the
phase points consumed by the target and the accepted step durations, not
regular trajectory output. Derive the symmetry rotation with the original
AGAMA implementation from the unconverted point bits. Isolate capture/replay
in a private binding build; neither a full native-stream library nor a change
to the point-fan gate is implied.

2026-12-08 - PI requested a separate native matrix-only point experiment:
one common-dynamics multi-angle pass and independent dynamics per inclination,
including a separately integrated edge-on control. Preserve the fitted aperture
decomposition per case; do not start a broader search or resume the failed
uniform-trajectory path. Preparation is not authorization to launch.

2026-12-08 (Q43) - PI confirmed permanent deletion of only the listed pilot
trajectory blocks. Checksums verified before removal; the native test trace
and its original identity block were verified unchanged afterwards. The exact
list is retained in `results/doc/plans/matrixfan_ser1_cleanup_candidates.sha256`.

2026-12-08 - PI requested preparing the full four-competitor native inclination
comparison, without a wall-clock cutoff. Reuse the compact C reference and each
competitor's edge-on joint matrices; integrate only the other requested angles.
Command preparation is not a request to start the calculation.

2026-12-09 - PI requested a paired inclination check of the best local halo:
reuse its off-edge fit, keep all five halo coordinates fixed and refit Upsilon
and orbit weights on the independent edge-on library. Prepare the command only.

2026-12-09 - PI requested a command for the full off-edge fan of the local
winner on its existing native matrix. Reuse the measured fit, use the same
paired catalogues as the reference fan, and do not start the run in preparation.

2026-12-09 - PI requested the measured edge-on tail and a small first group
of full fans including the new local winner. Prepare this stage only; preserve
its individual fits for the later group scan.

2026-12-10 - PI requested preparing the remaining edge-on low-penalty fans.
Exclude the verified completed fans, use the same velocity catalogues and
regularizations, and leave the scientific launch to the PI.

2026-12-14 - Prepare only the local ser1 mass/J index and pilot. Keep the
verified input snapshot separate from the manually launched pilot. Test
the exact observer cone against independent quadrature; legacy sampling
is a diagnostic, not an acceptance reference. No production or weighting change.

2026-12-14 - After pilot verification, keep the signed pilot code and
snapshot intact. Use a separate local C90 launcher with independent mass
and J gates, reusing the checked controls and integrating all cones together.

2026-12-14 - For the remaining inclinations use a separate local stage
after C90 verification. Pair by exact halo parameters and catalogue, not
folder names; tabulate orientation and Upsilon contributions separately.

2026-12-14 - PI requested mass/J commands for the archived 16.4 arcmin
photometry as a sensitivity check only. Keep ser0 separate; compare joint
edge-on fits at identical halo parameters, velocity catalogue and lambda.
Retain every parent even when two parents share one numerical density base.

2026-12-16 - PI requested a launch command for a ser1 parametric-bootstrap
pilot. Use the intrinsic aperture LOSVD and one error draw per star, refit
Upsilon and orbit weights on existing C90 matrices. This tests combined
velocity sampling and measurement noise, not measurement noise alone.
Separate local protocol: `results/doc/COMMAND_ser1_paramboot.md`.

2026-12-16 - PI requested residual diagnostics and planning the GH covariance
bootstrap. Omit terms from the saved scores only, not from the fits. Keep
within-aperture resampling separate from perturbing measured velocities;
do not add the covariances or change production scoring. Local protocol:
`results/doc/COMMAND_ser1_ghcov.md`.

2026-12-16 - PI requested A8 diagnostics and a time-estimated partial
covariance refit plan without a runtime cap. Separate local measured-data
protocol `results/doc/COMMAND_ser1_covfit.md`: use the stellar bootstrap
blocks in the harness linear GH convention, retain photometry when omitting
A8 kinematics. No production metric or catalogue changes.

2026-12-18 - PI requested preparation of the stage-6a regularization command,
not its launch. Reuse the verified stage-5 artificial catalogues and lambda=1
fits exactly; scan only the orbit-weight penalty at lambda 0.03, 0.1, 0.3,
3, 10 and 30 with free Upsilon. The first grid is a documented 23-halo
stress test enriched in stage-5 lambda=1 winners, not an independent sample;
fixed-J recalibration is deferred until the lambda response is known.
Local protocol: `results/doc/COMMAND_ser1_stage6a.md`.

2026-12-19 - PI requested preparation, not launch, of the regularization
extension. Stage 6b uses the same mocks and grid, adds lambda 100, 300
and 1000 in a separate directory and compares predictions against lambda
30 on matched complete training cases. No production setting selected.
Local protocol: `results/doc/COMMAND_ser1_stage6b.md`.

2026-12-19 - PI requested the command for the measured-data comparison,
not launch or a new mock series. Stage 6c keeps the full stage-4 C90
geometry grid and covariance including A8, reuses nominal fits, and
refits weights and Upsilon at lambda 30, 100 and 300. This is a sensitivity
check, not a change to production. `results/doc/COMMAND_ser1_stage6c.md`.

2026-12-20 - PI requested preparation, not launch, of stage 6d. Omit A7
and A8 kinematics separately and jointly at lambda 100, retaining all
photometric constraints. Reuse the measured stage-6c full solution for
each geometry. Compare refits with rescoring and report omitted predictions
separately from selection. `results/doc/COMMAND_ser1_stage6d.md`.

2026-12-20 - PI requested the stage-6e command, not launch. Diagnose
individual stars, groups and pre-folding quadrants on the fixed geometry.
Compare the observed kinematic pattern with fixed and scanned aperture
pairs in archived mocks, not a new dynamical fit or a significance test.
Local protocol: `results/doc/COMMAND_ser1_stage6e.md`.

2026-12-20 - PI requested the stage-6f command, not launch. Keep the
stage-6e aperture criteria and sample fresh streams from the archived
stage-5 intrinsic LOSVDs. Stronger-regularization fits lack stored
intrinsic profiles, so do not approximate them or refit in this step.
See `results/doc/COMMAND_ser1_stage6f.md`.

2026-12-20 - PI requested the stage-6g command, not launch. Recover the
stronger-regularization generators at their measured Upsilon and require
the original weight digests before sampling. Pair by generator and draw
with stage 6f using common random numbers. `results/doc/COMMAND_ser1_stage6g.md`.

2026-12-20 - PI requested preparation only for stage 6h. Compare the saved
paired catalogues with measured stars using membership-weighted velocity
moments, quantiles and empirical CDFs. Keep the archived GH diagnostics
as controls; each description uses its own observed thresholds. See
`results/doc/COMMAND_ser1_stage6h.md`.

2026-12-20 - PI requested the stage-6i command, not launch. Compare
hard and projected aperture weights separately from velocity errors
and GH truncation. Retain signed spatial contributions for moments;
quantiles with positive-only contributions are a sensitivity check,
not the exact projection. See `results/doc/COMMAND_ser1_stage6i.md`.

2026-12-21 - PI requested the command for new-grid halo recovery, not launch.
Stage 6m design: reserve fresh Q strata outside the prior mock grid and
generate new velocities. Exclude generating geometries from the main
competition. Compare balanced and shifted family counts, truth inclusion,
and held-out predictions on matched catalogues. Same measured stars and
library archive, not external data. See `results/doc/COMMAND_ser1_stage6m.md`.

2026-12-21 - PI requested a command, not a launch, for recovery without
preselection on measured Fornax kinematics. Stage 6o design proposal:
cross flattening and inner slope with a prescribed circular speed, make
photometry-only generators, reserve distinct trial shapes and separate
orbit seeds, compare with a fixed profile. Retain the survey footprint,
errors and membership. Pilot before full run. `results/doc/COMMAND_ser1_stage6o.md`.

2026-12-21 | Off-edge covariance comparison (PI request, plan only) |
Use the sealed native matrices and inclination-specific density targets.
Match to the existing edge-on fits by exact halo coordinates, never by
nearest neighbour; keep unmatched fits separate. `results/doc/COMMAND_ser1_covfit_incl.md`.

2026-12-21 | Reciprocal inclination check (command requested, no run) |
Build only the missing native counterpart of each strong-regularization
winner. Reuse the measured fits at the selection angles and retain the
same signed contrast at both strengths. `results/doc/COMMAND_ser1_covpair.md`.

2026-12-22 | Stage 6p (command requested, plan only) |
Reuse the controlled archive's blind ranking and separate own controls.
Evaluate static profiles and new cone integrals, stratify signed J errors
by true shape, slope and velocity scale. `results/doc/COMMAND_ser1_stage6p.md`.

2026-12-22 | Stage 6p short analysis |
Share the cone quadrature only for identical halo shapes, scale by the
squared density normalization and verify against direct integration.
Publish the verified tables and text before optional plotting. Preserve
the original blind selection and separate truth controls.

2026-12-22 | Stage 6r-a/b preparation |
Replay measured LOS weights at each archived normalization before sampling
any trajectories. Keep signed sky phases separate from folded LOS controls.
No PM fit, changes to the weights, or full orbit-library rebuild in this pilot.
`results/doc/COMMAND_ser1_stage6r.md`.

2026-12-22 | Stage 6r projected profiles and maps |
Use common photometric annuli and fixed angular smoothing widths for
model-only contrasts. Rotate each sample to the local sky basis before
pooling moments. Keep this separate from the observed-star estimator.

2026-12-22 | Stage 6r conditional PM comparison |
Use the same positions, per-star error tensors and fitted mean-field basis
for simulated and observed PM catalogues. Profile the mean independently
of fixed LOS weights. Check absolute component dispersions as well as
pairwise scores, and distinguish noise calibration from matched-noise power.

2026-12-22 | Stage 6r PM calibration sensitivity |
Separate the free intrinsic dispersion fit from calibration conditional on
each LOS model. Replay matched noise draws for common and axis-dependent
stress tests. Treat shared sky-cell offsets as sensitivity scenarios only.

2026-12-22 | Stage 6r PM orientation |
Calibrate native component errors before transport. Allow a free intrinsic
velocity ellipse, distinguish its orientation from the spatial sectors,
and share nuisance parameters across equal-information annuli. Check
spatial resampling and omissions before interpreting radial variation.

2026-12-22 | Q44, Stage 6s | PI requested the full command without a
separate pilot, not its execution. Use the proposed fixed stellar GH
covariance for the original matched velocity perturbations. Project the
union of the measured selections at both regularization strengths, not
the perturbed weights. Keep Gaia external and measured controls mandatory.
Local protocol: `results/doc/COMMAND_ser1_stage6s.md`.

2026-12-23 | Stage 6s step 2 | PI: record measured replay mismatches,
retain actual solutions and continue for batch review. Numerical limits
classify differences only. Archive integrity, fixed inputs and validity
of each solution remain mandatory. No restart requested in this step.
