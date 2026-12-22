# Runbook — experimental harness `orblib_exp`

Files: `py/Fornax_P21_PCA_w3Sersic_orblib_exp.py`, `py/launch_orblib_exp.sh`,
`py/orblib_storage.py`, single-model check `py/run_single_model.py` +
`py/launch_single_model.sh` (§3b), Q profile `py/run_q_profile.py` (§3i), tests in `tests/test_orblib_q1.py`,
`tests/test_orblib_storage.py`, `tests/test_single_model.py`. Production scripts are **not** part of this and
must not be touched (see `../CONTRACT.md`, `production.md`).

## 1. Experiment identity

- `EXP_ID = d{0|1}_nb{N}_gh{G}[_l{L}n{R}]_ser{S}`; fixed-Q writes `Q1d1_nb250_gh0_ser1`
  (and `--l24` free-Q writes `d1_nb250_gh0_l24n184_ser1`). Names with `_ser0` below are
  historical (16.4′ Sersic, see the next item).
- Sersic (DECISIONS 2026-11-22): AGAMA's Sersic `scaleRadius` is the projected half-mass
  radius, so `scaleRst = sc*20.1/60` (R_e = 20.1′; the paper's r_s = 16.4′ was passed before).
  The nominal Sersic id is `ser_id=1` (default); `--ser-id 0` (16.4′) is refused, `>1` raises
  `NotImplementedError` (reserved for perturbations). Through `ser_id` the 20.1′ histories,
  pools, library names (`…_ser1_…`), metadata and evaluation context are disjoint from the 16.4′
  ones; libraries also carry `sersic_re_arcmin = 20.1`, required on reuse, by `Store.archived`,
  `run_q_profile.save_library` and `run_mock_calibration`. All results before 2026-11-22
  (production, local searches, Q profile, icnoise, mockcal) are 16.4′ results.
  `EXP_ID` is embedded in `hostname_proc`, so every derived file is isolated per
  experiment. Penalties from different `d`/`nb` or different `free-Q` multipole grids are never pooled.
- `out_{tag}.txt` — history (one line per model, read by parallel workers);
  `log_{tag}.txt` — human-readable log, read by nobody.
- Variations: `--no-double`, `--n-bin`, `--gh-id`, `--ser-id` (only 1; see above), `--save-orblib`, `--reuse-orblib`,
  `--stream-orblib`, `--Q1`, `--l24` (`--pot-lmax=24 --pot-ngrid=184`),
  `--offline` (no rclone at all, §3g).
- Refined multipole (`--l24`): builds only `pot_orbit` (`lmax=24, gridSizeR=184`)
  at runtime when `diagnostic is None` (baseline `pot_gal` stays inside a guarded
  branch for the Step 1A/1B AST parser and `diagnostic` callback). For `free-Q`
  (`--l24`), `history_ids = ['d1_nb250_gh0_l24n184_ser0']` so the PCA/TuRBO pool is
  isolated from both old `lmax=4` rows and the `Q=1` pool; all previous `free-Q`
  history files (`4UpsBoTorch_PCA_Sersic*.txt` and `out_*_d1_nb250_gh0_ser0*.txt`)
  enter `prior_seed_patterns` and seed initial `Q != 1` points with orbits and
  `penalty` recomputed in `N=184, lmax=24`. For `Q == 1.0`, `orblib_key` omits
  `_l24n184` so spherical-halo `.npz` libraries remain reusable without recomputation.
- `gh` is the halo inner slope (a search parameter); `gh_id` is the observational
  GH perturbation id. Orbit matrices depend on `(Q, gh, rh, rho0, incl, double,
  n_bin, ser_id)` but **not** on `gh_id`.
- Datacube grid is built from the actual aperture vertices (not from sectors 1/3),
  and `GEOM_HASH` enters the orbit-library cache key.

## 2. Fixed-Q (`--Q1`) mode

- `./launch_orblib_exp.sh --Q1 --incl=90.0` (add `--nproc=8`, `--no-shutdown`).
  `--Q1 --no-double` is rejected. `incl` is fixed per launch, never optimised.
- Reads both Q modes' compatible history (all hosts, per-process and merged),
  then filters rows to `Q=1`; free-Q readers accept all Q. Writers, logs and
  checkpoints stay separate. Never deduplicate rows.
- External prior points are projected to `Q=1` and their penalty **recomputed**;
  old penalties are not training observations.
- PCA weights everywhere: `exp(-(penalty − penalty.min()) / 0.1)` — prevents
  all-zero underflow on cold-start penalties above 100. The weighted std is
  floored at `WeightedScaler.STD_FLOOR_FRAC` (0.05) × the bound width in the
  transformed space (log10 `rh`, `rho0`) **before** the `< 1e-10 → 1.0`
  guard, so best rows sharing a bound value (or zero-variance `gh=0` subsets) no
  longer blow up or zero out a PCA axis (2026-10-05 / 2026-10-15, harness only).
- Q1 seeding before the first PCA: per source (compatible `out`, canonical
  `4Ups`, opt-in PA46.8) at most 24 nearest-`Q` candidates, ranked by old penalty
  within their own source, ordered with rank-biased per-process RNG; at most 10
  evaluations per process; already-present `Q=1` points and repeated projections
  are skipped before computing. Shared history is refreshed every 4 candidates
  and at the end; a worker may stop early once shared history gained 10 valid
  points. Having 10 points with penalty < 10 skips the stage, but that threshold
  is **never required**. A deficit is filled by one bounded LHS batch; persistent
  failure is an explicit error. Resume from a checkpoint skips this stage.
- Q1 checkpoints store physical parameters and reproject into the PCA basis
  rebuilt at resume.
- TuRBO trust region (`_tr_bounds`): `[centre ± L/2·range]` clamped to the PCA
  box (upper-bound bug fixed 2026-10-05, also in production; DECISIONS).
  Histories before that fix were searched with a TR extending above the box.
- The J-factor post-processing does not yet parse `Q1d1_*` filenames.

## 3. Streaming orbit-library storage (single VM)

- `--stream-orblib` supersedes the legacy tar download/snapshot functions still
  present in the launcher; never run both at once. New libraries are individual
  objects under `galAgama/orblib/objects/` with receipts under `catalog/`.
- `py/orblib_storage.py` is stdlib-only; SQLite state, locks, stop/finish markers
  and receipts live in the gitignored `py/orblib/.storage/`. One controller per
  workspace; multi-VM publication is not implemented.
- Old tars need a one-time index. Prefer the local-archive procedure below when
  the tar files are already downloaded. The existing streaming command
  `python3 orblib_storage.py index --root ./orblib --timeout 7200` still reads
  tar contents from the cloud; never run it during development without an
  explicit user request.
- A local `.npz` is deleted only after the remote object and manifest pass
  size + MD5 checks. Pre-existing untracked libraries are uploaded but not
  auto-deleted; `prune-verified --root ./orblib` lists, `--apply` deletes only
  freshly re-verified copies (needs explicit permission).
- Defaults: `ORBLIB_UPLOAD_ATTEMPTS=3`, `ORBLIB_FILE_TIMEOUT=900` s per whole
  file attempt, `ORBLIB_RESERVE_BYTES=2e9` for checkpoints/logs/metadata; workers
  additionally reserve the estimated uncompressed size plus ZIP overhead from a
  shared budget.
- On exhausted delivery attempts: STOP — no new models, running models finish and
  checkpoint locally without mandatory cloud sync, the launcher waits and then
  shuts down even with undelivered files (`--no-shutdown` suppresses only the
  shutdown). Never delete a VM or disk that still holds undelivered state.
- `--resume` drains the queue first; persistent failure powers off without
  starting workers. Old free-Q checkpoints without physical parameters are
  rejected in streaming mode. A completed checkpoint has a checksum-bound
  completion marker, so an interrupted one cannot be silently overwritten.
- Completed-point prevention reads compatible history before the expensive
  evaluation and rechecks after claiming the library; no rows are deleted.
  New rows carry a storage-context marker; untagged legacy rows keep the old
  experiment/inclination compatibility assumption. Metadata comparisons allow
  only 1e-12 roundoff, not the six-digit filename quantisation.
- Archive-first-wins: if a library already has a receipt but no usable local
  copy (deleted after delivery, or unreadable), the model is re-integrated and
  its penalty recorded, but the new realisation is **not** stored. This is
  reported before integration as `[orblib] ВНИМАНИЕ: … archived but not local
  … result not stored (#N in this process)` and in the history comment
  `# orblib archive-first-wins … archived_rebuilds=N`. There is no cloud fetch.
- Indexing: stream-mode libraries need none (each is its own object plus
  receipt, fetchable with `rclone copyto`). Legacy tar indexes store member
  name/size/MD5/metadata but no tar offsets; fetching one member currently means
  reading the tar (see `DECISIONS.md`, 2026-10-01).

### Local tar indexing and verified publication

Run from the installed `py/` directory, where `orblib_storage.py` and `orblib/`
are present. Stop the Yandex.Disk sync client first and leave it stopped until
publication succeeds. Do not run this alongside a calculation or another
storage controller. The helper does not start/stop the sync client itself.

```bash
python3 orblib_storage.py index --local-archives orblib --publish
```

- `orblib-index-work/` is created automatically (override with `--root`). It
  must be outside the archive/sync directory, including after symlink resolution.
  The standard `py/orblib-index-work/` path is gitignored.
- The helper opens existing **uncompressed `.tar`** files read-only and reads
  embedded `.npz` ZIP members through seekable file views. It validates metadata,
  ZIP CRCs, member MD5s and whole-tar MD5s without extracting `.npz` files or
  creating tar copies. Extra disk space is needed only for JSON indexes and
  control files; the streaming reader's one-member-plus-2-GB requirement does
  not apply to this local mode. AGAMA/NumPy are not required for the helper.
- Unpublished indexes go to `orblib-index-work/catalog/`, not into the sync tree.
  They include a local source stamp (device, inode, size, mtime and ctime).
  Unchanged, successfully indexed archives are reused on retry. Source changes
  during indexing are rejected; changes since indexing require re-indexing.
- Without `--publish`, indexing is entirely local and does not call rclone.
  With `--publish`, every selected cloud tar must first match the computed size
  and MD5. A missing/mismatching tar aborts before any publication.
- Only then are public indexes written under `orblib/catalog/` (without the
  private local source stamp) and uploaded to `yandex:galAgama/orblib/catalog/`.
  Cloud tar metadata is rechecked around publication; final index size/MD5 is
  verified. No tar or `.npz` payloads are uploaded, deleted, or rewritten.
  Conflicting existing local/remote index files are not overwritten.
- `--remote` and `--config` override the standard rclone remote and the current
  user's config. `--timeout` limits rclone operations, not local tar scanning.
- All selected `orblib_*.tar` files are indexed (both d0 and d1, not Q1-only).
  On an archive/member error the helper reports the names and stops; a partial
  set of staging indexes is not accepted as a complete publication batch.

Separate offline indexing and retryable publication:

```bash
python3 orblib_storage.py index --local-archives orblib
python3 orblib_storage.py publish-indexes --local-archives orblib
```

If publication fails, keep the sync client stopped and repeat `publish-indexes`
after resolving the error. This validates source stamps and cloud checksums
without decompressing libraries again. After exit code 0 and the final
`All local indexes published` message, the sync client may be restarted.

The corrected helper must also be deployed on the VM: `rclone lsjson` hash
names are parsed case-insensitively, and missing/invalid MD5s fail before a
large archive is streamed. `stat()` requests one object's metadata instead of
rehashing an entire local tree. Stream errors include archive name, expected
and actual size/MD5, rclone exit status and stderr. Tests exercise lowercase
JSON, missing hashes, tiny local tar files, publication failure/retry and
mocked rclone CLI, with no real cloud operations.

## 3a. Memory budget and watchdogs (after the 2026-09-29 stall)

The stall was a memory-reclaim livelock, not an OOM: with `swap 0` the kernel
could only reclaim file pages, so eight workers saving libraries at once kept
allocating while the VM spent hours refaulting pages (84 MB/s reads, dead SSH).
Everything below exists to keep that from recurring.

- **No trajectories.** `agama.orbit()` is called without `trajsize`; target
  matrices are accumulated during integration and do not depend on trajectory
  recording. Previously `trajsize=1000` allocated ≈3.2 GB per worker that the
  next line discarded. The script asserts one matrix per dataset.
- **Explicit OpenMP thread count for `agama.orbit`.** torch ships its own
  `libgomp.so.1` with the system SONAME, so AGAMA binds to it, and
  `torch.set_num_threads(1)` at import sets the main thread's OpenMP limit to 1:
  until 2026-10-03 every integration ran on one core. The call is now wrapped in
  `with agama.setNumThreads(AGAMA_ORBIT_THREADS)`, where
  `AGAMA_ORBIT_THREADS = --n_threads or len(os.sched_getaffinity(0))` (the
  container cpuset). It must be explicit: `setNumThreads(0)` restores the value
  seen at its first call, i.e. 1. IC sampling stays outside, so libraries for the
  same point stay bit-identical; torch/BoTorch keep one thread. The count is
  logged in `[orbitlib]` and in the `# orbitlib times` history comment
  (`omp_threads=`). Verified 2026-10-03: same library MD5 as the single-thread
  run, integration ≈20× faster on 32 vCPU. Production has the same issue (Q23).
- **`trajsize` is outside the library compatibility key.** New files store
  `trajsize=TRAJSIZE_STORED=0` (the field stays present because
  `orblib_storage.SCALARS` requires it), and the `_expected` dict omits it, so a
  legacy library (`1000`) and a new one (`0`) are equally reusable. It is also
  out of `EVALUATION_CONTEXT`; no history row carried a `# storage-context`
  line when this changed, so nothing was invalidated.
- **Block writer.** `write_orblib_npz()` writes the `.npz` member by member:
  the two big matrices get a hand-written `'<f8'` `.npy` header plus ~8 MB row
  blocks converted on the fly, so no full float64 duplicate of
  `matrix_dens`/`matrix_kinem` ever exists (previously ≈1.14 GB per worker).
  Member names, dtypes and values are identical to the old
  `savez_compressed` output. Atomic `.tmp` → `fsync` → `os.replace` is kept.
- **Hash while writing.** `HashingWriter` yields size + MD5 in the writing pass;
  `store.register(name, size=…, md5=…)` then validates with one full read and
  `metadata(deep=False)` instead of a `testzip()` pass plus a hash pass. Deep
  validation stays on every path inspecting files this process did not write
  (`prepare`, `prune-verified`, indexing).
- **Save slots.** Convert + write + register run inside `store.save_slot()`,
  `ORBLIB_SAVE_SLOTS=2` flock slots under `.storage/`. There is deliberately no
  stop check on entry — a model whose integration finished must still be saved
  after a delivery STOP — but the stop is honoured while waiting for a slot.
- **Signals.** SIGTERM/SIGINT write the storage `STOP` marker with reason
  `signal <name> from controller`; the existing polls turn that into
  `StorageStop` → checkpoint → exit 75, which the launcher understands. Without
  a store the checkpoint is written directly (`save_initial_checkpoint` before
  TuRBO, then `save_checkpoint` with `turbo.params_obs` once TuRBO starts). A signal arriving inside a long C
  call (`agama.orbit`, `agama.solveOpt`) is acted on only after that call
  returns — hence the launcher's `ORBLIB_STOP_GRACE`. A container killed by the
  cgroup OOM gets SIGKILL and writes **no** checkpoint; what survives: history
  rows already written, delivered `.npz`, released `flock`s, expiring claims.
- **`log_mem(tag)`** prints RSS and `MemAvailable` before/after integration,
  around the npz write, after `register` and after the Upsilon search.
- **Worker default** is `nproc/8` (4 on 32 vCPU, 8 threads each) because the
  binding constraint is memory, not CPU. `--nproc=` still overrides.
- **Host swapfile** (step 0a, `ORBLIB_SWAPFILE=16G`, `0` disables): protects
  host processes (sshd, journald, orchestrator, rclone) only. Failure is a
  warning, never fatal.
- **Swapless container limit:** `--memory=$LIM --memory-swap=$LIM`, where
  `LIM = (MemTotal − 4 GB)/N_PROC` (override with `ORBLIB_MEM_LIMIT`, bytes).
  In docker `--memory-swap` is the *combined* RAM+swap ceiling, so equality
  means no container swap and an OOM-kill at the limit; leaving it unset
  defaults to `2 × --memory`. `check_swap_limit_support` asks
  `docker info --format '{{.SwapLimit}}'` (and falls back to the
  `No swap limit support` warning); where accounting is missing docker ignores
  `--memory-swap` silently, so the launcher warns, sets `vm.swappiness=1` and
  caps `ORBLIB_STALL_TIMEOUT` at 900 s. Exit 137 lands in the existing
  per-container error path.
- **Resource sampler** every `ORBLIB_MONITOR_INTERVAL=60` s →
  `monitor_{RUN_TAG}_{TIMESTAMP}.log` (`free -m`, `/proc/pressure/memory`,
  `docker stats`, `df`), uploaded with the other logs.
- **Two stall triggers** in the step-3 wait loop, sampled every
  `ORBLIB_WATCH_INTERVAL=10` s:
  *fast* — `MemAvailable` below `ORBLIB_MIN_AVAIL_MB=2048`, or
  `/proc/pressure/memory` `some avg60` above `ORBLIB_PSI_LIMIT=20` % for
  `ORBLIB_PSI_SAMPLES=3` consecutive samples;
  *slow backstop* — newest mtime across `dockerlog_*`, `log_*_p*.txt`,
  `out_*_p*.txt`, `orblib/*.npz*` not advancing for
  `ORBLIB_STALL_TIMEOUT=3600` s. `ORBLIB_MEMINFO`/`ORBLIB_PSI_PATH` exist so
  tests can drive both triggers without real memory pressure.
- **Fixed graceful order** (`handle_stall`): diagnostics (free, pressure,
  top-10 by RSS, `docker stats`, `df`) → `storage_cli stop` →
  `docker stop -t ${ORBLIB_STOP_GRACE:-1800}` → bounded wait on worker PIDs,
  then `docker kill` → `emergency_upload` → urgent notify →
  `schedule_shutdown 1`. Upload always precedes shutdown.
- **`emergency_upload()`** copies `$LOGFILE`, `monitor_*.log`, `dockerlog_*`,
  `log_*_p*.txt`, `out_*` and `.storage/STOP` to
  `galaxy_results_emergency/{RUN_TAG}_{TIMESTAMP}/`, deliberately bypassing the
  `storage_stopped && return 0` guard in `upload_to_yadisk` — that guard is why
  the 09-29 logs had to be copied off the VM by hand. Called from both triggers,
  from the `storage_stopped` branch of step 3 and from `on_exit`.
- **Shutdown accountability:** a failed `sudo shutdown` is no longer hidden by
  `|| true`; the exit status is logged explicitly and an `urgent` notification
  is sent so the VM cannot silently keep burning quota.

Expected per-worker peak afterwards: ≈1.5–2 GB instead of ≈4–5 GB ⇒ ≈8 GB for
four workers on 31 GiB.

## 3b. Single-model check (`run_single_model.py`, `launch_single_model.sh`)

Purpose: verify the memory fix and the experimental pipeline on real data by
re-evaluating one known model, not by searching. Tests: `tests/test_single_model.py`.

- `bash launch_single_model.sh` (from the installed `py/`): default point is
  the minimum-penalty row at `--incl` (default 90) of the production free-Q
  history `4UpsBoTorch_PCA_Sersic_*.txt` in the working directory, resolved at
  run time and logged verbatim (no result numbers in tracked files); its
  penalty/Upsilon are the reference. Configuration `d1_nb250_gh0_ser0`.
  Without those files all four `--Q= --gh= --rh= --rho0=` (or
  `--params-from=`) are required; layouts of `out_*`/`4Ups*`, `J_factor_*` and
  `Jcomputed_*` are detected by token count.
  Flags: `--repeats=4`, `--no-shutdown`, `--no-upload`, `--preflight`
  (one container, geometry/library name only, no uploads, no shutdown),
  `--Q= --gh= --rh= --rho0= --ref-penalty= --ref-upsilon= --params-from=GLOB
  --protocols=`. Refuses to start while `orblib/.launcher.lock` is held or when
  free disk < `repeats × SINGLE_BYTES_PER_REPEAT + ORBLIB_RESERVE_BYTES`.
- The runner imports the experimental script as a module (`--save-orblib
  --reuse-orblib --orblib-dir`, no `--stream-orblib`/`--Q1`/`--no-double`),
  installs a **local** `Store` (claim → save slot → block writer + hashing →
  `register`), replaces `completed_point` (otherwise the point already in the
  pool would be refused) and `checkpoint_for_stop` (no search checkpoint), and
  initialises the globals that normally come from `run_pca_optimization`.
  `pc_coords` is a dummy vector: `None` would crash the row writer.
- Protocols on **one** integration, each with an empty `_ups_recent` (full
  bracket) and `proc_rng` reseeded by `--subsample-seed` (AGAMA RNG untouched):
  `exp` (module defaults; integrates and saves; the only row written to the
  shared d1 pool, `out_<host>_d1_nb250_gh0_ser0_single<TS>r<i>.txt`),
  `reuse` (same settings on the reloaded float64 library) and `prod`
  (`xatol=1e-3`, no sub-sample, `min_pen=res.fun`). `reuse`/`prod` rows go to
  `single_<hostname_proc>.txt`, which no pool glob matches (a reuse row is the
  same IC realisation, and a prod row would carry a wrong `storage-context`).
- Report `report_single_<TS>_r<i>.json/.txt`: penalties, Upsilon, probes,
  wall time, peak RSS (`VmHWM`, reset per protocol), orbit/save/load times,
  deltas vs reference, both datacube grid upper bounds (`grid_identical` vs the
  production `bound_circR` formula), `GEOM_HASH`, `EVALUATION_CONTEXT`,
  library size/MD5/deep metadata check and store consistency.
  `run_single_model.py --summarize report_*.json` (stdlib only) aggregates.
- Each realisation has its own suffix and `orblib_single/<TS>_r<i>/`: the
  library name depends only on the parameters, so all realisations share it.
  Consequently each container has its own two save slots (four concurrent
  savers — stricter than the search). After the containers: pool files are
  uploaded as-is to `galAgama/` (unique names, no merge into the host file),
  reports/side files/logs to `galAgama/single_model/<RUN_TAG>_<TS>/`, and **only
  r0's** library goes to the shared catalog via `orblib_storage.py prepare
  --resume --root orblib_single/<TS>_r0` (size + MD5, receipt; the managed local
  copy is deleted after verification). If `catalog/<name>.json` already exists
  the upload is skipped and the file kept. A name known only from a **tar
  index** (legacy shards) makes `prepare` fail with `Conflicting library
  metadata: <name>` (same name, another realisation); the launcher treats
  exactly that message as archive-first-wins too (file kept, isolated root left
  stopped, exit code unaffected). r1… stay on the VM.
- Parameters outside the script's `bounds_original` are refused (the objective
  would clip them silently and record another model): `run()` stops after the
  module import with `status=failed`, exit 2, before any integration.
- Memory protections, watchdogs, emergency upload and verified shutdown are
  copies of §3a (`ORBLIB_*` variables keep their meaning); SIGTERM from
  `docker stop` makes the runner write a partial report and exit 75.
- Reading the result: `grid_identical=false` ⇒ the comparison with the
  production penalty is biased by geometry; `prod − ref` against the scatter of
  the repeats ⇒ consistency with production; `prod − exp` ⇒ Upsilon speed-up
  effect (Q15); `reuse − exp` ⇒ storage round trip (≈0 expected).

## 3c. Several different models in parallel (`launch_multi_model.sh`)

Re-evaluates N **different** known models at once (one container each, cores
split evenly), without protocol comparison: `run_single_model.py --protocols exp`
= one integration + the standard Upsilon search + library save. Tests:
`tests/test_single_model.py` (`*multi*`, `*models_file*`).

- `bash launch_multi_model.sh --models=FILE [--no-shutdown] [--no-upload] [--preflight]`.
  FILE: one history row per container in any layout the runner parses
  (`out_*`/`4Ups*`, `J_factor_*`, `Jcomputed_*`), optional trailing `# label`;
  comments/garbage lines are skipped; duplicate parameter sets are refused
  (same library name and, with AGAMA's fixed start seed, the same realisation),
  so are rows outside `bounds_original` (read from the script with `ast`).
  `run_single_model.py --list-models FILE` (stdlib) shows what will run.
  `incl` and `Q gh rh rho0` come from the row, its penalty/Upsilon are the
  reference (`--ref-penalty/--ref-upsilon`, label → `--ref-source`). The file is
  kept outside the repository (no result numbers in tracked files).
- Names: suffix `multi<TS>m<i>`, library dir `orblib_single/<TS>_m<i>/`, report
  `report_multi_<TS>_m<i>.json/.txt`, pool row
  `out_<host>_d1_nb250_gh0_ser0_multi<TS>m<i>.txt` (uploaded as-is to `galAgama/`),
  results/logs/models file → `galAgama/single_model/multi_d1_nb250_gh0_ser0_n<N>_<TS>/`,
  summary `summary_multi_<TS>.txt` = the per-model text reports concatenated.
- **Every** model's library goes to the shared catalog (`prepare --resume` +
  `check` per directory, skipped when `catalog/<name>.json` exists or the name
  is in a tar index — see §3b).
- `--preflight` runs all N containers without integration, no history/`.npz`
  upload, no shutdown. Lock `orblib_single/.launcher.lock` is shared with
  `launch_single_model.sh`; memory protections/watchdogs/shutdown as §3b.

## 3d. IC-seed scan (`--ic-seeds`, Q22 option A, DECISIONS 2026-10-04)

Measures the orbit-IC realisation scatter of **one** model. Diagnostic only:
the search and production never call `agama.setRandomSeed` (CONTRACT §Randomness).
Tests: `tests/test_single_model.py` (`*seed*`).

- `bash launch_single_model.sh --ic-seeds=1-100 --repeats=4 [--preflight]`
  (point as in §3b, default = min-penalty row at `--incl`). Seeds (integers
  ≥ 1, ranges/lists; `0` = clock in AGAMA ⇒ rejected) are split round-robin by
  `run_single_model.py --split-seeds SPEC --workers N` (stdlib): container j
  gets seeds j+1, j+1+N, … Bad spec, more containers than seeds or
  `--protocols` ≠ `exp` ⇒ exit 2 before any side effect.
- Each container imports the module **once** (saves ~18 s/seed) and for every
  seed calls `agama.setRandomSeed(K)` right before `halo_IC_lib_weights_pca_fixed`
  (`exp` protocol, empty `_ups_recent`, same `--subsample-seed`). The reset
  covers all per-thread AGAMA streams and `densityStars.sample()` is the only
  RNG consumer of the script, run single-threaded ⇒ the realisation depends on
  the seed only (not on order, layout or earlier seeds). AGAMA's start seed is
  42 (`src/math_random.cpp`) ⇒ seed 42 should reproduce the default-stream
  result of a fresh process — a built-in check of the mechanism.
- No library: the module gets neither `--save-orblib` nor `--reuse-orblib`
  (every seed is a new realisation under the same library name). The local
  `Store` is kept for STOP/claim handling only.
- History: `seeds_<host>_d1_nb250_gh0_ser0_single<TS>r<i>.txt` (no pool glob
  matches `seeds_*`), the standard block preceded by `# ic_seed: K`; one line
  per seed in the `.tsv` with the same stem (seed, status, penalty, Upsilon,
  probes, sample/orbit/solveOpt/wall s, peak RSS, `omp_threads`, time).
  A rerun with the same `--seed-file` skips seeds whose block is complete;
  a failed seed is recorded and the scan continues (container exit 1);
  STOP/SIGTERM ⇒ exit 75 between or inside evaluations.
- Report `report_single_<TS>_r<i>.json` → `ic_seeds.requested/results`;
  `--summarize` adds `seed_scan`: n ok / missing, mean/std/SEM, q16/median/q84,
  `mean_minus_ref` (+ in std, fraction of seeds ≤ ref), `seed42_penalty`,
  `distinct_penalties`/`identical_realisations`, orbit/wall time,
  `omp_threads`, `models_per_hour` (layout throughput) and the per-seed table.
  When reports come from ≥ 2 distinct models (e.g. a paired `--models=FILE --ic-seeds=SPEC`
  batch on `tycho`), `seed_scan` also includes `by_model` (per-model statistics) and
  `paired` (paired differences `dp = P(m_i) − P(m_0)` and `dups` across common `ok` seeds,
  with `mean/std/SEM`, `q16/median/q84`, `ref_dp`, `fraction_gt_zero` and `n_for_sem_0p01`).
- Upload: seed files (failure ⇒ exit code 1), reports, summary, logs →
  `galAgama/seed_scan/seeds_d1_nb250_gh0_ser0_i<incl>_<TS>/`; nothing to `galAgama/`
  (pool) or to the catalog. Memory protections, watchdogs, shutdown as §3b.
- Layout: 4×8 recommended (overlaps the single-threaded Upsilon search of one
  container with the integration of others; peak ≈ 4 × 2.6 GB). 1×32 is ~10 %
  slower by estimate; 8×4 gains little and leaves ~1 GB margin per container.

## 3e. Field-only potential check (Step 1A)

Separate tool, tests and full local-run instructions:
[`py/check_potential_convergence/README.md`](../../../py/check_potential_convergence/README.md).
It reads the harness recipe via AST, compares gravitational fields and real radial
meshes, and never integrates orbits, fits weights, seeds RNG, accesses cloud storage
or writes history rows. The user runs `--self-test` and then `--models FILE` under
local `gala` Python with AGAMA; no Docker. Fresh output directories only.
Q=1 halo forces use independent quadrature; stars/free-Q references must demonstrate
numerical convergence. `pass` concerns sampled fields, not penalty. Scientific Step 1B runs are deferred.

## 3f. Step 1B preflight and isolated pilot

`py/check_potential_convergence/run_potential_pair.py` retains `--validate-inputs`
(AST/JSON/export validation, no AGAMA import) and `--preflight` (local full harness
runtime, observations and A/B fields, no IC/orbits/solve). README §6 describes these;
§7 adds explicit `--validate-pilot`, `--pilot-preflight` (including free-Q C) and
`--pilot` for the prepared seed-42 diagnostic, with separate execution approval.

The objective accepts an optional programmatic `diagnostic` callback after baseline
construction, before sampling/library access/fitting/history. It requires explicit
in-bounds parameters and disabled save/reuse/store. Callback failures propagate;
normal evaluation still follows its original path. `solve_orbit_library` shares
the existing solve/penalty equations and optionally returns weights, predictions
and unscaled linear-constraint residuals. No new search or production flags.

The diagnostic kernel is covered with fake AGAMA: common IC/time, separate native
controls, full-library Upsilon protocol, exact context/checksum matching, mmap
matrix reload and preserved partial reports. Ordinary orblib keys/storage are
unchanged; diagnostic matrices live in independent directories with manifests.
Source Step 1A recipe is checked independently of the changed harness source hash;
preflight requires the same AGAMA binary, matching export bytes/grids, and live
field agreement with an independently reconstructed archived recipe (max 1e-9).
Live-to-export/reload differences are separate non-gating serialization diagnostics;
AGAMA export recomputes/prunes harmonics and is not lossless. Reloaded current/archived
exports are also compared. Runtime context and per-variant stages/metrics persist
before failures; a normal failure of A does not suppress B's diagnostics.
A preflight pass certifies reproduction of live construction, not accuracy of a
reloaded .ini as an orbit potential. Neither preflight nor mock tests establish
IC admissibility, solver readiness or pilot memory/runtime. Q29 now approves preparing
the recommended pilot, not executing it on the VM. Free-Q runs A/B/A-repeat/C/native;
each Q1 runs A/B/native after an explicit reviewed free-Q report and environment check.
Working potentials are the checked live objects, with construction provenance in the
manifest. Full Upsilon searches use xatol=1e-3, with fixed/cross solves; xatol=1e-4
is a separate diagnostic. delta_P=0.01 and technical budget=0.001 are engineering
criteria, not significance. No automatic seed expansion or production adoption.

The dedicated `launch_potential_pair.sh` uses one offline, memory/swap-limited
container with read-only inputs/code, separate output, resource/time/stall guards
and retained container state. It never invokes the ordinary launchers, cloud
storage, swap setup or deletion. Shutdown and ntfy are opt-in (`--shutdown`,
`--notify`), run after the container and synced logs, and record explicit
success/failure. Notifications are host-side and status-only, never result values;
results are never uploaded and remain on the VM disk. A different VM binary
requires reviewed Step 1A evidence there; no fingerprint bypass. Pilot STOP/signal
handling is isolated from the harness checkpoint handler. No real VM/orbit run was
performed while preparing this interface.

On tycho the same runner is driven by `launch_potential_pair_local.sh` (README §8,
DECISIONS 2026-10-13): same CLI/input checks, but conda + one `systemd-run --user
--scope` (`CPUQuota=threads×100%`, default `nproc/4`; `MemoryMax` 8 GiB;
`MemorySwapMax=0`; `OOMPolicy=continue`; nice/ionice), real paths instead of
read-only mounts, no network isolation (the runner has no network code). It refuses
to run next to an active `agama-tycho-*`/`agama-pair-*` scope or the `launch_tycho.sh`
lock. Stall/runtime watchdogs only send one status-only ntfy, never stop; TERM is
forwarded to the runner (KILL after `PAIR_STOP_GRACE`), exit 124. Resource samples
come from the scope cgroup (`resources.jsonl`, `scope_state.txt` with `oom_kill`).
No rclone/docker/sudo/shutdown/upload. Tests: `test_potential_pair_local.py`.

## 3g. Running on the workstation tycho (`launch_tycho.sh`)

Purpose: run the same search harness on the shared 16-thread / 31 GiB
workstation within a quarter of its resources. It replaces the old local
fork `Fornax_P21_symm_PCA_w3Sersic.py` + `run_single.sh`, which stays as a
historical file: no OpenMP for `agama.orbit` (OMP=1 plus torch's libgomp
limit), `trajsize=1000`, no libraries, old bounds, canonical `4Ups*` pool.
Tests: `tests/test_launch_tycho.py` (PATH stubs, no systemd/AGAMA/rclone).

- `bash launch_tycho.sh --preflight`, then `bash launch_tycho.sh [--incl=90.0]
  [--Q1] [--l24] [--models=FILE] [--ic-seeds=SPEC] [--protocols=LIST] [--q-profile …, §3i] [--memory-gb=N]
  [--nproc=1] [--threads=N] [--resume] [--orblib-dir=DIR] [--no-save-orblib]
  [--no-sync] [--offline]`. Run it in tmux or with `loginctl enable-linger`:
  without linger the user scope dies at logout (preflight warns). With
  `--models=FILE`, `run_single_model.py` evaluates each row of `FILE`
  sequentially inside the single scope (default `MemoryMax=8 GiB`,
  `threads=nproc/4`, libraries saved in `orblib/`), writes
  `summary_multi_<TS>.txt/.json` (including `run_single_model.py --summarize`)
  and `out_<host>_<EXP_ID>_multi<TS>m<i>.txt` pool files, and with `--offline`
  bundles them into `tycho_results_*.tar.gz`. Adding `--ic-seeds=SPEC` (e.g.
  `--ic-seeds=1-20`) runs all seeds of each model in one Python process with
  `SAVE_ORBLIB=0`, writes `seeds_*_multi<TS>m<i>.txt/.tsv` and paired `dP`
  statistics to `results/logs/seed/seeds_multi_<EXP_ID>_n<N>_<TS>/` without
  touching `results/out_<host>_*.txt`. Seed mode uses an isolated
  `orblib_seed/<TS>_m<i>/` store directory, so its claims never add records
  to the working `orblib/.storage`. Adding `--protocols=exp,reuse,prod`
  checks full-library `Upsilon` (`prod`) against `exp` on existing `.npz`
  libraries (runner `--require-library`: stop before any work if the file is
  missing, fail if a protocol integrated instead of reusing) and archives
  `out_*_multi*` / `single_*_multi*` in `results/logs/multi_<EXP_ID>_n<N>_<TS>/`
  without duplicating rows in `results/out_<host>_*.txt`.
- Runner library check (`check_library` / `library_failure`): deep metadata
  failure and a non-null size/MD5 mismatch are fatal; so is a library saved by
  this run whose store record is still a `claim()` placeholder. A pre-existing
  library that was only read leaves a `state=building`, size/MD5 NULL
  placeholder: reported as `store_registered=false`, `store_consistent=null`,
  not a failure (bug of run 2026-10-25). The report also records
  `requested_potential` and `potential_provenance` (`matches_requested`,
  `baseline`, `unknown_shared_q1_key`): Q=1 library names omit the potential
  tag, so a reused Q=1 library under `--l24` may hold N23/l4 matrices.
  `--summarize` sets `distinct_models` and drops `prod_minus_ref_in_scatter`
  when reports come from different models.
- Budget: the launcher re-execs itself in ONE transient `systemd-run --user
  --scope` (`agama-tycho-<EXP_ID>_i<incl>-<TS>.scope`), so workers, merge and
  rclone share it: `CPUQuota = threads×100 %` (default threads `nproc/4`),
  `MemoryMax = MemTotal/4` (`TYCHO_MEM_MAX`), `MemoryHigh` 90 % of it,
  `MemorySwapMax=0` (OOM-kill instead of swapping, as on the VM),
  `IOWeight=10` (only if the `io` controller is delegated), `OOMPolicy=continue`
  (an OOM-killed worker must not stop the launcher before the merge), plus
  `nice -n 19 ionice -c 3`. Inside the scope it logs `memory.max`/`swap.max`/
  `cpu.max` and refuses to start if `memory.max` is unset.
- Workers: default 1 × all threads; `--nproc=2` splits threads (2×2). Save
  slots do not apply (they exist only with `--stream-orblib`), so two workers
  may write `.npz` at once (block writer, ~8 MB buffers). AGAMA gets an explicit
  `--n_threads`, because the quota does not narrow the affinity mask (the
  harness default would be 16 threads). `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS`
  are set by the launcher **before** Python starts: the harness's own
  `os.environ[...]` assignment runs after `import numpy, torch` and no longer
  affects their thread pools.
- Harness flags: `--save-orblib --reuse-orblib --orblib-dir`, **never**
  `--stream-orblib`; `--no-double`, `--n-bin`, `--gh-id`, `--ser-id`,
  `--n_threads`, `--suffix` are rejected (pool `d1_nb250_gh0_ser0` /
  `Q1d1_*` only). Libraries stay on the local disk (~0.6 GB each). Preflight
  requires `TYCHO_MIN_FREE_GB=40` free in the library directory.
- Preflight: harness/`orblib_storage.py`/`table3.dat` present; conda env
  (`CONDA_ENV=agamaBoTorch`, `""` skips) imports agama with
  `setNumThreads`, torch, botorch, gpytorch, sklearn, scipy, requests; `cpu` and
  `memory` delegated to `user@UID.service`; linger; disk; `rclone lsf`; free
  `.tycho_launcher.lock`; with `--preflight` also a probe scope printing the
  applied limits. `--no-scope` exists only as an explicit, unlimited fallback.
- History as in `launch_orblib_exp.sh`: `append_and_remove` with `HASH:`,
  per-process → `out_<host>_<EXP_ID>.txt`, upload, remote per-process copies
  deleted; resume downloads missing per-process files/checkpoints; `.resv`
  of this experiment cleared at start. Logs (`launch_tycho_*`, `runlog_*`,
  `monitor_tycho_*`, `log_*_pN`) go to `galAgama/tycho_logs/<RUN_TAG>_<TS>/`.
  `--no-sync` disables only the launcher's uploads; the harness still syncs
  history through rclone (live result sharing).
- **`--offline`** (tycho has no working rclone, DECISIONS 2026-10-12): the
  launcher passes `--offline` to the harness, never calls rclone (also not in
  preflight, which instead counts local `out_*_[Q1]d1_nb250_gh0_ser0*` and
  `4UpsBoTorch_PCA_Sersic*` inputs) and at the end packs
  `tycho_results_<RUN_TAG>_<TS>.tar.gz` (host history, launcher/run/monitor
  logs, `log_*_pN`; no `.npz`, no checkpoints) for manual transfer. In the
  harness `--offline` makes `load_from_yadisk` / `sync_to_yadisk` return before
  any subprocess call and `finalize` skip the sync step and its alarm; ntfy
  completion/error messages stay. `--offline --stream-orblib` is rejected.
  Inputs from other hosts are copied by hand and are read-only.
- Stop: `systemctl --user kill --signal=TERM <unit>.scope` (printed at start). Avoid Ctrl-C:
  AGAMA's `orbit()` catches SIGINT itself and raises `KeyboardInterrupt` mid-integration, so the
  driver exits 130 at once (Q-profile/local-PCA state from the last finished evaluation is intact
  and resumes; status stays `running`, no report; the evaluation in progress is recomputed). TERM
  is handled only after the running C call returns: a strongly flattened model (Q≈0.05–0.07) spends
  ~35 min in one `orbit()`, longer than the default grace — set `TYCHO_STOP_GRACE` higher at launch
  or accept the KILL (137, same intact state). The
  launcher re-sends TERM to workers alive after 5 s and KILLs them after
  `TYCHO_STOP_GRACE=1800` s. `tee` ignores INT/TERM so the checkpoint write
  cannot hit a broken pipe. Exit 75 = checkpoint written, 137 = OOM/KILL (no
  checkpoint; rows and `.npz` survive); the merge runs in every case.
- Monitoring: every `TYCHO_MONITOR_INTERVAL=60` s `free`, memory PSI and
  `memory.current/peak`, `cpu.stat`, `df` of the scope; final `memory.peak`
  and `usage_usec` in the launcher log; per-model timings stay in `log_*` and
  the `# orbitlib times` comments.
- No docker, sudo, swapfile or shutdown. Reservations are per host, so a
  simultaneous VM run at the same `incl` can duplicate evaluations (no data
  corruption); prefer different `incl`. Real tycho runs are done by the user.
- Other hosts (e.g. gray, 12 vCPU / 7.7 GiB): the same launcher works; file names carry
  `hostname`, the ntfy title still reads "Tycho <host>". Set limits explicitly: `--threads=N`
  (default nproc/4) and `TYCHO_MEM_MAX=<bytes>` — with `--models`/drivers the default is 8 GiB,
  which may exceed the host RAM. Pass `--git-results` (exit 2 if `../results/.git` is missing
  instead of falling back to rclone) and `git -C ../results pull --ff-only` **before** launching:
  `--models=FILE` is resolved before the launcher's own pull. Keep `results/` clean (`add -A`).
  Without a delegated `cpu` controller (preflight dies): wrap the launcher in
  `systemd-run --user --scope -p MemoryMax=… -p MemoryHigh=… -p MemorySwapMax=0 taskset -c <cores> …`
  and pass `--no-scope` (drop `OOMPolicy` if systemd rejects it; check `memory.oom.group=0`). The
  launcher then prints "limits NOT applied" and an unused MemoryMax; the real limits appear in its
  `memory.max=` log lines. Different hosts/builds give different `GEOM_HASH` (bit-level inputs) and
  slightly different penalties at the same AGAMA seed.
- fornax-dwarf (Ryzen 9 7900X, 12 cores / 24 threads, 61 GiB, Debian 13): native install in `~gala`,
  conda env `agamaBoTorch` (Miniforge, Python 3.12) — the launcher's default `CONDA_ENV` works as is.
  `cpu memory pids` are delegated and linger is on, so the scope applies its limits fully; set
  `--threads` (≤ 12 physical cores) and `TYCHO_MEM_MAX` explicitly. No Docker, so the VM launchers
  do not run there. Build and checks: DECISIONS 2026-11-07, `~/agama-install/ENVIRONMENT.txt` on the host.

## 3h. Git-backed `results/` synchronization (without `rclone` / Yandex.Disk)

When `${WORK_DIR}/../results/.git` is present (or `--git-results` / `--results-dir=DIR` is passed; disable with `--no-git-results`), all four launchers (`launch_multi_model.sh`, `launch_single_model.sh`, `launch_orblib_exp.sh`, `launch_tycho.sh`) switch automatically from `rclone` to the private `results/` Git repository (`DECISIONS.md` 2026-10-20):

- **Direct reading from `../results/`**: `Fornax_P21_PCA_w3Sersic_orblib_exp.py` and `run_single_model.py` read `4UpsBoTorch_PCA_*.txt` and `out_*_[Q1]d*_nb*_gh*_ser*.txt` directly from `RESULTS_DIR` (`../results`, mounted in Docker as `-v "${RESULTS_DIR}:/results"` with `RESULTS_DIR=/results`), without copying history files into `py/`. At start the launcher runs `git -C "$RESULTS_DIR" pull --ff-only` (unless `--preflight`). `--models=FILE` is also resolved relative to `RESULTS_DIR`, `RESULTS_DIR/logs/`, `RESULTS_DIR/logs/Q1d1_rh_bounds/` and `RESULTS_DIR/Q1d1_rh_bounds/`.
- **Orbit libraries (`.npz`)**: kept locally on the VM/host (`DO_UPLOAD=0` in single/multi; `--offline` + `ORBLIB_LOCAL_STORE=1` in `launch_orblib_exp.sh` so local `Store` save slots, disk reserve and `STOP` markers still work without `rclone`). `.npz` and `.tar` are excluded by `results/.gitignore`.
- **Merged per-host history (`out_<host>_<EXP_ID>.txt`, no symlinks) and run logs**: each worker writes its temporary `out_<host>_<EXP_ID>_<sfx>.txt` in `py/`; at finish (and on emergency) all per-worker files are merged via `append_and_remove` (`HASH:`) into the end of the regular file `RESULTS_DIR/out_<host>_<EXP_ID>.txt` (materialising any legacy symlink at that path first). Logs, reports, summaries and `MODELS_FILE` go directly to `RESULTS_DIR/logs/<RUN_TAG>_<TS>/` (for `--ic-seeds` — `RESULTS_DIR/logs/seed/<RUN_TAG>_<TS>/`), followed by `git add -A`, `git commit`, and `git push` (with up to 3 `git pull --rebase --autostash` retries).

## 3i. Q profile (`run_q_profile.py`, `launch_tycho.sh --q-profile`)

Profile of the penalty along the halo flattening Q (plan item 2 after the finalist seed
scan; DECISIONS 2026-10-28). Diagnostic only: production and the search are unchanged.
Tests: `tests/test_q_profile.py`, `tests/test_launch_tycho.py` (`*q_profile*`).

- `bash launch_tycho.sh --q-profile [--endpoints=FILE] [--prior-points=FILE|--no-prior-points]
  [--q-grid=LIST] [--save-below=3.5] [--resume-profile=DIR] [--local-budget=N] [--global-budget=N]
  [--no-smooth-check] [--preflight]`. Always `--l24`; refuses
  `--models/--ic-seeds/--protocols/--Q1/--resume/--nproc>1`. Defaults: endpoints
  `models_finalists_q1_freeq.txt`, priors `qprofile_prior_points.txt` (both looked up in `py/`,
  `results/`, `results/logs/{qprofile,seed,Q1d1_rh_bounds}/`), MemoryMax 8 GiB, threads nproc/4.
  Preflight and the start print `run_q_profile.py --dry-run` (grid, starts, priors, budget).
- Grid (default) `low, 0.30, 0.35, 0.50, 0.65, 0.80, 0.90, 1.0`; any strictly increasing list
  inside `bounds_original` Q (Q = 1 need not be present, Q > 1 allowed). `low` = the lowest Q < 1
  of the `pot=l24` priors (the Q29 seed-42 L24 point, which thus enters as data), else the Q of
  the Q<1 finalist. The extended branch starts at the **anchor** = grid Q closest to 1 (lower one
  on a tie; the last Q for the default grid).
- Evaluation: the harness is imported once (`--l24 --orblib-dir orblib_qprofile/<name>
  --no-resume`, **no** `--save-orblib/--reuse-orblib`): an existing `.npz` of the same name
  (another realisation) must not replace the seeded one, and the harness would save before
  the penalty is known. Every evaluation: `agama.setRandomSeed(42)` + `exp` protocol of
  `run_single_model.run_protocol` (CRN: all points share one IC realisation; seed 42 = the
  default stream of a fresh process). Isolated store as in seed mode.
- Search per Q in the unit cube (gh linear, rh and rho0 logarithmic over `bounds_original`,
  no PCA): trust-region BO (GP on −log P of all points at that Q, qLogNEI with the branch's
  points as baseline; TR 0.4, min 0.05, max 0.8, ×2 after 2 successes > 0.002, /2 after 3
  failures; duplicate proposals count as failures without an evaluation).
  Order: `compact@Q_low` (start = Q<1 finalist's gh, rh, rho0; first 4 extra points
  rho0×{0.97, 0.985, 1.015, 1.03} from the branch budget → quadratic-residual smoothness check,
  logged only; `--no-smooth-check` skips it, `smooth_check.verdict='disabled'`),
  Sobol@Q_low, `extended@anchor` (Q=1 finalist's gh, rh, rho0), Sobol@anchor, then Sobol +
  `compact` for every higher Q (start = compact best at the previous Q), then `extended` from
  the anchor downwards to Q_low and afterwards upwards to the last Q (start = extended best at
  the neighbour towards the anchor). Budget (variant A): 10 evaluations per branch per Q, 6 Sobol
  per Q ⇒ 26 per Q, 208 for the default grid (~31 h at 540 s); a Sobol point farther than 0.25
  from both branch bests and below 1.5 × their best spawns `global@Q` (+10, max 288). Two
  branches closer than 0.05 with |ΔP| ≤ 0.01 ⇒ the later one is `merged` and is not continued
  beyond that Q on the same side of its origin (compact: Q_low; extended: the anchor).
- Status of an evaluation: `ok`; `rejected` = finite penalty ≥ `FAILED_PENALTY` (1e5, cusp
  halos give 1e7–1e11; `run_single_model.ProtocolError.penalty`), except the harness sentinel
  1e6; `failed` = crash/NaN/sentinel/no history block. Rejected points enter the GP at their Q
  with penalty capped at 1e5 (y = −log 1e5, within the range of `ok` points), are never a
  branch best, a qLogNEI baseline or a global candidate, count as "no improvement" for the TR,
  and reset (not increment) the consecutive-failure counter. Legacy `failed` records of older
  states whose error reads `evaluation failed (penalty=X)` with such an X are treated the same.
  The report lists `failed` and `rejected` separately.
- Priors (`--prior-points`, any history layout, label tokens `pot=l24|l4 protocol=… src=…`):
  GP observations at their Q, no recomputation, no budget; a branch start equal to a prior
  reuses it. Rows with Q off the grid are skipped; duplicates keep `pot=l24`.
- Output (`results/logs/qprofile/<name>/` with git results, else `py/qprofile/<name>/`):
  `profile_state.json` (atomic after every evaluation; config hash, runs with harness/driver
  SHA256), `profile.tsv`, `qprofile_<hostname_proc>.txt` (standard blocks preceded by
  `# qprofile: …` and `# ic_seed: 42`; no pool glob reads `qprofile_*`), `report_qprofile.json/.txt`
  (`run_q_profile.py --summarize DIR`, stdlib), launcher/runlog/monitor logs.
- Libraries: after the penalty is known, evaluations with penalty ≤ `--save-below` and Q ≠ 1
  (Q=1 names carry no potential tag) are written by the driver (captured `agama.orbit`
  inputs/outputs, `write_orblib_npz` + `HashingWriter`, metadata check, `os.link` → never
  overwrites) into the shared `orblib/` under the standard L24 name; skipped if the name or
  `.building` exists or free disk < `TYCHO_MIN_FREE_GB`. A later `--l24 --reuse-orblib` search
  reuses them (penalty recomputed in ~1 min; the realisation is the seed-42 one).
- Resume: `--q-profile --resume-profile=<name>` with the same inputs (grid, endpoints, priors,
  `--no-smooth-check`, seeds); a difference is refused with the names of the differing config
  keys (e.g. resuming the 2026-10-29 run, which had no priors, needs `--no-prior-points` once
  `qprofile_prior_points.txt` is findable). Budgets are not part of the identity: omitted ⇒ the
  stored ones; larger `--local-budget`/`--global-budget` ⇒ every branch with `status=budget`
  (not merged) gets the new budget and continues with its trust region as it was; converged,
  skipped and failed branches stay; smaller ⇒ refused. The extension is recorded in
  `runs[-1].extended`. An interrupted evaluation is recomputed deterministically. Exit 75 =
  stopped with state saved, 1 = 5 consecutive failed evaluations or error.
- Reading: profile = min over all points at Q; `barrier` = max interior profile − max of the
  ends; `hysteresis` = both branches present and > 0.1 apart; `branch_switch_Q`. One seed:
  shapes between neighbouring points are reliable, differences between distant parameters
  carry the scatter of two independent realisations (√2 × the seed-scan sd) — decide on
  re-evaluation with other seeds only after the run.

## 3j. Local PCA search (`run_local_pca.py`, `launch_tycho.sh --local-pca`)

Local TuRBO search in a full 4D PCA basis at a fixed IC seed (DECISIONS 2026-11-03): resolve
the parameters of one region before varying the seed. Diagnostic only: harness, production and
CONTRACT unchanged. Tests: `tests/test_local_pca.py`, `tests/test_launch_tycho.py` (`*local_pca*`).

- `bash launch_tycho.sh --local-pca --box=Q=a:b,gh=a:b,rh=a:b,rho0=a:b [--budget=60] [--n-sobol=8]
  [--initial-points=FILE] [--prior-states=LIST|none] [--resume-search=DIR] [--save-below=3.5] [--preflight]`. Always
  `--l24`, MemoryMax 8 GiB, 1 process; refuses `--q-profile/--models/--ic-seeds/--protocols/--Q1/
  --resume/--nproc>1`. `--box` is required and must lie inside `bounds_original` (Upsilon stays the
  internal search on [0.1, 1.6]). Preflight prints `run_local_pca.py --dry-run` (box, priors, best
  prior, budget) and runs `--self-test` with the conda Python: qLogNEI with the box constraints on a
  synthetic objective must return a feasible point, otherwise the launcher stops.
- Evaluation: as the Q profile (`run_q_profile.build_evaluator(prefix='localpca')`): harness imported
  once with `--l24 --orblib-dir orblib_localpca/<name> --no-resume`; every evaluation
  `agama.setRandomSeed(42)` + `exp` protocol with subsample seed 20261001 and an empty Upsilon
  bracket history; `.npz` with penalty ≤ `--save-below` and Q ≠ 1 saved into the shared `orblib/`
  after the evaluation (never overwriting); statuses `ok`/`rejected`/`failed` as in §3i.
- Priors (`--prior-states`, default every `results/logs/qprofile/qprofile_*/profile_state.json`;
  `none` = without): the seed-42 evaluations (`source=qprofile`, not the profile's own priors) inside
  the box, without recomputation and outside the budget; rejected ones (also legacy `failed` with
  such a penalty) enter capped at 1e5. A state is refused unless `opt_seed=42`, `pot=l24`, same
  `incl` and `bounds_original`, and all its runs share one complete context (`exp_id`, `geom_hash`,
  `evaluation_context`, `harness_sha256`); the states must agree with each other, with the current
  harness file (dry-run) and with the imported module (run). Duplicates are skipped.
- Coordinates x = (Q, gh, log10 rh, log10 rho0). PCA as in the harness, but with **all 4
  components**: ok points, adaptive cutoff (best 30 %, ≥ 10, port of `adaptive_penalty_cutoff`),
  weights `exp(-(P − Pmin)/0.1)`, weighted mean/std with the std floored at 0.05 × the box width in
  x, unweighted centring + SVD (sign fixed). Normalised coordinates u ∈ [0,1]^4 = bounding box of
  the 16 box corners in PC space; the physical box is 8 linear constraints `A u ≥ b` (no clipping
  except round-off). Refit every 6 new evaluations (bases stored in the state); the identity
  basis is used with < 2 ok points.
- Fixed parameters (DECISIONS 2026-11-06, gh=1 search): a `--box` item `NAME=v:v` (lo == hi)
  fixes that parameter; at least two must stay free. PCA (k components of the free x columns,
  std floor and corners over free dims), the 2k box constraints, Sobol (d = k, same seed),
  GP/qLogNEI and the TR cube all live in the k-dimensional space; `x_from_u` reinserts the fixed
  values (bases store `free`/`x_fixed`; older bases without them are read as all-free). Box
  distance and edge flags skip fixed dims; dry-run prints `PCA: k components of (…), fixed
  NAME=v`, the report has `fixed`. Initial points keep four columns and must equal the fixed
  value; priors enter only if they lie on it. An all-free box is bit-identical to before
  (stored bases and Sobol points of the real states reproduced exactly).
- Optional explicit starts (DECISIONS 2026-11-04): `--initial-points=FILE`, four whitespace-separated
  columns `Q gh rh rho0`, blank lines and `#` comments allowed. These are new coordinates, **not**
  measured observations: no Upsilon, penalty or timestamp columns. The stdlib parser refuses empty,
  malformed/nonfinite, out-of-box/physical-bounds rows and duplicates within the file or against
  imported priors before AGAMA starts. Launcher resolves paths as for other inputs, also looking
  in `results/logs/localpca/`. Coordinates, input path and SHA256 are stored in the config.
- Schedule: explicit starts in file order (if provided), then `--n-sobol` scrambled Sobol points
  (d=4, seed 20261103) in the box (Q, gh linear; rh,
  rho0 logarithmic), then TuRBO steps until `--budget` new evaluations. TR centred at the best ok
  point (priors included), cube [c ± L/2] ∩ [0,1]^4 ∩ box; harness hyperparameters (L 0.6, min
  0.5^7, max 1.6, ×2 after 3 successes, /2 after 4 failures, success = relative improvement
  > 1e-4, restart at 0.6 after a collapse). Proposal: GP (`SingleTaskGP`, y = −log P, learned noise
  ≥ 1e-6, as §3i) + qLogNEI over all GP points, `optimize_acqf(..., inequality_constraints)`;
  an infeasible proposal is replaced by the nearest feasible sample (`projected`), a failed one by a
  feasible random sample (`fallback`) — counted per record (`proposal`) and in the report. A
  duplicate (< 1e-6 in box-normalised x) costs no evaluation and counts as a TR failure; 50
  duplicates in a row stop the run (`stalled`).
  Explicit starts and Sobol both count towards the budget; their sum must not exceed it.
  Every explicit start uses the shared seed-42 evaluator, re-optimises Upsilon and contributes
  its result to the GP/PCA under the usual status rules. Dry-run prints the start coordinates
  and the full initial/Sobol/TuRBO budget breakdown; without a file the old schedule is unchanged.
- Output (`results/logs/localpca/<name>/`, offline `py/localpca/<name>/`): `search_state.json`
  (atomic after every evaluation; config with priors and their provenance (state path, sha256,
  record id), TR, bases, runs with harness/driver SHA256 and context), `search.tsv`,
  `localpca_<hostname_proc>.txt` (blocks preceded by `# localpca: …` and `# ic_seed: 42`; no pool
  glob reads it), `report_localpca.json/.txt` (`--summarize DIR`, stdlib): best / best prior /
  best new (7 numbers, rho0·Υ), improvement over the best prior, edges of the box and of
  `bounds_original`, edge counts within +0.25/+0.5 of the best, PCA explained variance and axes,
  proposal counts, TR state, `evaluation_kinds` counts for initial/Sobol/BO.
- Resume: `--local-pca --resume-search=<name>` with the same inputs (box, priors, seeds, initial
  points file and its path, `--n-sobol`); budget
  omitted ⇒ stored, larger ⇒ the search continues, smaller ⇒ refused; other differences are refused
  with the names of the config keys. Initial records carry `kind=initial`/`initial_index`;
  recorded starts are not repeated (including failed/rejected ones), while an interrupted
  evaluation not yet recorded can be repeated. Old states without initial-point config fields
  are treated as having no explicit starts, so near-spherical checkpoints remain compatible.
  Exit 75 = stopped with state saved, 1 = 5 consecutive failures
  or error, 0 = done or stalled.
- Reading: one IC realisation (seed 42), comparable with the Q profiles' seed-42 points; penalty is
  not χ². An optimum on a box edge that is not a physical bound calls for a wider box (inside
  `bounds_original`); one on `rh = 30` / `gh = 0` is conditional on those bounds.

## 3k. Local PCA search with free halo alpha (`--local-pca --fit-alpha`)

Experimental exception (DECISIONS 2026-11-07, user): the Spheroid transition sharpness `alpha`
(frozen `alphah = 2` everywhere else, CONTRACT unchanged) becomes a fifth searched coordinate.
Tests: `test_local_pca.py` (`*alpha*`), `test_single_model.py` (`*alpha*`), `test_q_profile.py`
(`save_library…alpha…`), `test_launch_tycho.py` (`*fit_alpha*`).

- Literature: same convention as AGAMA (`[1 + (r/rh)^alpha]^{(gh-beta)/alpha}`, larger = sharper);
  Hayashi, Chiba & Ishiyama 2020 (ApJ 904, 45) and Hayashi et al. 2023 (ApJ 953, 185) fit it
  with a flat prior **0.5 ≤ alpha ≤ 3** (same range in Hayashi et al. 2026, PASJ 78, 745, SPARC).
  Wardana, Chiba & Hayashi 2025 (ApJ 982, 167) call it `beta_trans` (0–3) and use `alpha` for the
  outer slope (our `betah`). AGAMA needs alpha > 0. Our profile also has the fixed outer cutoff.
- `bash launch_tycho.sh --local-pca --fit-alpha [--pca-components=4]
  --box=Q=a:b,gh=a:b,rh=a:b,rho0=a:b,alpha=a:b [--initial-points=FILE] …`. The box needs all five
  items, alpha free (DECISIONS 2026-11-21: Q, gh, rh, rho0 may be fixed with `NAME=v:v`, e.g. a Q
  profile at free alpha; with at most four free parameters the PCA keeps all of them, no dropped
  component, no plane caveat in the report), alpha inside `ALPHA_FIT_BOUNDS = (0.5, 3.0)` (harness global, equal to
  `run_local_pca.ALPHA_BOUNDS`; checked at start). `bounds_original` stays four-parameter.
  `--pca-components` accepts only 4. Initial points: five columns `Q gh rh rho0 alpha`.
- Prior states: Q-profile and four-parameter localpca evaluations (alpha=2) are not imported. Warm
  start (DECISIONS 2026-11-27): `--prior-states` of earlier **free-alpha** local-PCA states —
  seed 42, pot l24, incl, subsample seed and scheme equal, stored bounds inside the current ones
  (the objective clips to `bounds_original`, so a point inside the old bounds was evaluated unchanged),
  one evaluation context; `ok`/`rejected` records inside the box enter GP and PCA without
  recomputation and do not count towards `--budget`. A changed harness sha is accepted only with
  `--prior-control DIR`: a finished one-evaluation control run of the current harness+driver
  (initial point 0 reproduced a prior record: P exactly, Upsilon 1e-12, identical ICs) whose report
  names that prior state and record (`read_prior_control`, recorded as `config.prior_control`).
  Old states cannot be resumed as alpha searches (config keys `fit_alpha`, `pca_components`,
  `min_alpha_loading`, `min_variance_frac` differ) and vice versa.
- Evaluation: params carry `alpha`; `run_single_model.run_protocol` passes it as the objective's
  `alphah` argument (module default untouched). `halo_IC_lib_weights_pca_fixed` refuses a non-finite
  or out-of-range explicit alpha and one that differs from `alphah` (ValueError before any work ⇒
  status `failed`), builds `agama.Density(alpha=…)`, writes `# halo alpha: alpha=<repr>` after the
  data row (run_protocol checks it). Without explicit alpha nothing changes.
- Libraries: `orblib_key(Q, gh, rh, rho0, alpha=None)` adds `_alpha-v1_<repr(alpha)>` to the hashed
  parameter key when alpha is given ⇒ even alpha=2 gets a name of its own; without alpha the key is
  unchanged. The name pattern (`NAME_RE`) is unchanged. `.npz` of the harness and of
  `run_q_profile.save_library` carry an `alpha` scalar; `orblib_storage.metadata` reads it as
  optional (`OPTIONAL_SCALARS`), and `compatible_metadata` with expected alpha rejects a file without it.
- PCA 5 → 4: x = (Q, gh, log10 rh, log10 rho0, alpha), alpha linear. Same weighting/cutoff/std floor/SVD
  as §3j over five columns; the first 4 components are searched, `explained` covers all five. The
  dropped component is pinned at the coordinate of the best ok point at every refit (`anchor`,
  `anchor_id`): the searched 4D affine plane contains it exactly (a boundary optimum at gh=0/rh=30
  stays feasible). `zlo/zhi` = projection of the 32 box corners; the box = 10 linear constraints in
  4 coordinates. Bases also store `dropped`, `dropped_explained`, `drop_residual_rms` (good points'
  distance from the plane in standardised units) and `alpha_loading` (norm of alpha's loadings on the
  kept components). The run stops (`RunFailed`, state kept, exit 1) with < 2 ok points, a zero 4th
  component (`min_variance_frac`) or `alpha_loading < 0.05` — i.e. alpha would be silently frozen.
- Schedule as §3j: starts, then Sobol in the 5D physical box, then TuRBO in the 4 PCA coordinates.
  Records keep the real 5D parameters; the GP sees their projections (approximation).
- Names: state dir `logs/localpca/localpca_alpha_<EXP_ID>_i<incl>_<ts>/`, history
  `localpca_alpha_<hostname_proc>.txt`, record `source=localpca_alpha`, `search.tsv` with an `alpha`
  column after `rho0`. No pool glob matches them. The report adds `alpha_explored`, `pca` and the
  reduced-basis diagnostics.
- Reading: minimum over the visited 4D planes, not a proven 5D minimum; the alpha starts are a slice,
  not a profile; the result is conditional on the local box and on gh=0/rh=30. Penalty is not χ²;
  Hayashi's range is a prior, not a confidence interval. Production J-factor code assumes alpha=2.

## 3l. rh profiles with fixed beta (`run_rh_profile.py`, `launch_tycho.sh --rh-profile`)

Prepared at the user's request (2026-11-08, Q31); this is an opt-in diagnostic.
Production, CONTRACT, default `alphah=2`, `betah=3`, apertures and physical bounds
remain unchanged. No previous alpha/beta penalty is imported.

- Default grid: beta=3,4,7,10; rh=0.5,1,2,5,10,20,30 kpc. `--beta-grid` accepts
  increasing subsets of those four values; `--rh-grid` must increase within
  the current physical rh interval. At every grid point, Q/gh/rho0 span the full
  `bounds_original` ranges and alpha spans [0.5,3]. `--profile-box` may restrict
  the five-coordinate domain within these ranges; all spans must be free
  before rh is fixed at each grid point.
- `--profile-starts=FILE`: coordinates `Q gh rh rho0 alpha` (no penalties).
  rh is projected to each grid value. Without a file, a generic central-box
  core start is used. The private run handoff supplies representative finalists.
- Evaluator/protocol: same `run_q_profile.build_evaluator` (one import, L24/N184),
  seed 42 before every evaluation, `exp` Upsilon protocol with its final full
  solve. `run_single_model.run_protocol` passes explicit beta to the objective
  and verifies its history comment. The objective validates beta in [3,10]
  against its `betah` argument before any density/orbit work.
- Search: one `run_local_pca.Search` per `(beta,rh)`. Fixed rh leaves four free
  coordinates `(Q, gh, log10 rho0, alpha)`; PCA retains **all four** components.
  The reduced 5→4 alpha-search approximation is not used here.
  Beta branches increase; within each branch rh decreases. Up to one extra
  starting point comes from the nearest larger rh, or from the previous beta
  at maximum rh when beginning a new beta branch. Duplicate start coordinates
  are evaluated once per cell; existing result rows are never removed.
- Default budget: at most 24 evaluations per cell, 8 of them Sobol, then TuRBO
  after the starts; 28 cells, at most 672 new evaluations. Every cell uses the
  same Sobol sequence in nuisance coordinates. `--cell-budget` and
  `--cell-sobol` control these counts. No successful start/Sobol evaluation ⇒
  `no_valid_model`, no reported minimum for that cell. Repeated actual failures
  stop the entire run; rejected cusp evaluations are counted separately.
- Histories `rhprofile_*` are isolated from ordinary pools. Explicit beta enters
  `orblib_key` via `_beta-v1_<repr>` and `.npz` metadata alongside alpha, including
  beta=3. Missing/mismatched beta cannot satisfy the expected metadata.
  Names without beta and default alpha-only behaviour are unchanged.
  Libraries are published after evaluation under the usual penalty/disk/Q≠1
  policy; `--no-save-orblib` disables publishing.
- Output: `logs/rhprofile/<run>/rh_profile_state.json`, per-cell
  `beta_<repr>_rh_<repr>/search_state.json` (atomic after every evaluation) and
  `search.tsv` with alpha/beta, plus shared `rhprofile_<hostname_proc>.txt`.
  `rh_profile.tsv` / `report_rhprofile.json/.txt` contain minima, nuisance
  parameters, Upsilon, rho0×Upsilon, failure/rejection counts and boundary flags.
  `--summarize DIR` regenerates derived summaries from checkpoints using stdlib.
- Resume: `--resume-rh-profile=DIR`; same grids/box/starts/seeds required.
  Omitted `--cell-budget` inherits the stored value; larger extends all cells,
  smaller is refused. Each cell's continuation coordinates are pinned when
  first created, including on budget extension. The manifest checks
  EXP_ID/GEOM_HASH/evaluation context and hashes of the harness and driver
  dependencies; changed code/context requires a separate run.
- Launcher: one worker in the existing CPU/memory scope; preflight runs a
  synthetic constrained full-4D BoTorch self-test, without AGAMA evaluation.
  Git delivery and offline bundles preserve cell subdirectories; rclone
  delivery also preserves them, avoiding collisions between `search_state.json`
  basenames. Usual exit statuses: 75 stopped with checkpoint, 1 failure.
- Interpretation: budget-limited upper estimates of minima, not calibrated
  confidence curves. Report grid edges and nuisance boundaries; beta=3 at the
  top rh edge does not demonstrate a data-constrained upper J. No J calculation
  or change to the frozen J definitions is part of this driver.

## 3m. Inclination fan (`run_incl_fan.py`, diagnostic; stage-0 `--diagnose` run 2026-11-11)

- Why a stored library cannot be reused at another inclination: `TargetLOSVD::addPoint`
  applies the `(alpha,beta,gamma)` rotation during integration and `finalizeDatacube`
  folds the cube into apertures, so the projection is inside `matrix_kinem`; trajectories
  are not recorded (`TRAJSIZE_STORED=0`). Shared instead: potential, ICs and the
  integration — `orbit_s ≈ 400 s` against `solveOpt total ≈ 11 s` per model.
- Scheme: one `agama.orbit` with `[DensitySphHarm] + [LOSVD(beta_i) for i in grid]`, then one
  Upsilon search per member on the shared density matrix and that member's kinematic matrix.
  Per-inclination datasets get exactly what the harness would use at that inclination:
  aperture masses and `DensityDataset.cons_val` from the exact `axRZst(i)`, and the observed
  GH data recomputed by `observed_constraints()` (harness star table, Target and seed-42
  bootstrap; the harness member keeps the harness arrays). The data are **not**
  `incl`-invariant: with `symmetry='t'` the Target bins every star with its z-flip, which
  lands at `(x, y_ cos 2i)` with velocity `-vl cos 2i` (a mirror only at 90) — Q34, doc 07.
  Remaining approximations: E1 stellar quadrupole in the potential, E2 IC sampling density
  (a basis choice). The reference member is an exact model; the others are not (Q33).
- Modes: `--dry-run`/`--summarize` (stdlib only, run on the host), `--diagnose` (D0 shape
  table; D1 aperture masses — exact-vs-exact is a pipeline control, zero up to quadrature
  (~1e-6) because `q_proj = q_ap` for every `incl`; D2 intrinsic constraints; D4 shift of the
  observed data vs the harness inclination in penalty units, `Σ((Δval)/err)²`, with a
  self-check that must reproduce the harness arrays; the E1 force/v_circ bound; **no
  orbits**), `--benchmark` (marginal time, dtype and memory of an extra LOSVD target at
  small `--num-orbits`, plus bit-identity of the first target), `--fan` (one integration per
  model row).
- fornax-dwarf: `conda activate agamaBoTorch`, run from `~/Agama/py` with `taskset -c 0-7`,
  outputs under `../results/logs/inclfan/`; `--diagnose --l24` with two models takes minutes.
- Isolation: the harness is imported through the existing `diagnostic=` hook contract only
  for its static state; storage must be disabled (`--save-orblib`/`--reuse-orblib` are never
  passed and an enabled store is refused). Rows go to `incl_fan_<host_proc>_i<ref>.txt`,
  matched by no pool glob, with `exact=yes|no` per member and a "not for pooling" header.
  `--incl-grid` is restricted to 70–90 deg (user decision 2026-11-10).
- Cost model: `fan_s = orbit_s*(1+(K-1)*f) + K*solve_s`; `f` is unknown until `--benchmark`
  and `--dry-run` refuses to quote a speedup without it. Memory: +0.52 GB per extra target
  (float32, 100k orbits, 25 apertures x 52 b-splines), so large K trades workers for members.
- Not done yet: `--benchmark`, and the paired exact-vs-fan pilot that would turn E1+E2 into a
  number (≥ 10 IC seeds per configuration against the measured IC scatter); both wait for Q34.

## 3n. gh_id: definitions of the observed GH data (Q34/Q35, diagnostic; DECISIONS 2026-11-12)

- `--gh-id` (harness) selects `GH_VARIANTS[gh_id] = (DATA_SYMMETRY, MODEL_SYMMETRY, PAIRED_BOOT)`:
  `0 = ('t','t',False)` nominal, bit-identical to the code before gh_id existed;
  `1 = ('n','t',True)` the Target that bins the **observations** has `symmetry='n'` and the
  bootstrap perturbs the doubled copy `(-X,-Y,-vl)` by minus the original's deviate, model
  Targets (`kinemParams2` → `KinemDatasetGH`) stay `'t'`; `2 = ('n','n',True)` as 1, model
  Targets `'n'` too; `3 = ('t','t',True)` (2026-11-13) data binned as in 0, only the paired
  noise (Q35 alone: GH values identical to 0, errors larger); `4 = ('t','a',True)` (2026-11-15,
  Q36-D) data as 3, model Targets `'a'` (random azimuth per recorded point + bi-symmetric images,
  the symmetry of the axisymmetric potential). Not an approved definition:
  CONTRACT and production keep gh_id=0.
- Pairing: the star table carries `src` (row of the filtered P21) and `sgn` (+1 original,
  −1 copy); `bootstrap_velocity_noise()` draws one deviate per star and bootstrap realisation.
  gh_id=0 keeps one deviate per row (the old draw). gh_id 1 and 2 have identical data.
- Libraries: the `.npz` keep only the model side, so gh_id=1 and 3 reuse gh_id=0 libraries (same
  key). gh_id=2 and 4 change `matrix_kinem`: `orblib_key` adds a `_msym-v1_<n|a>` marker and
  `--save-orblib/--reuse-orblib/--stream-orblib` are refused (the metadata do not record the
  model symmetry). History ids carry `gh<N>`, so pools never mix gh_ids.
- Drivers (run from `py/`, `conda activate agamaBoTorch`, `taskset -c 0-7`): `run_ghid1_reuse.py`,
  `run_ghid3_reuse.py`, `run_ghid2_rebuild.py` and `run_ghid4_rebuild.py`, thin wrappers of
  `ghid_check.py` (`MODES`: reuse accepts gh_id 1/3, rebuild gh_id 2/4). Points: the best
  near-spherical (Q ≥ 0.8, any alpha) and the best compact (Q ≤ 0.5) row with IC seed 42 and
  frozen beta of the l24 `search.tsv` tables under `../results/logs`; `--dry-run` (stdlib)
  prints them and where their libraries are (`--library-dir`, default `orblib`, `orblib_tycho`).
  - reuse (gh_id=1 or 3): validates the library (physics key, metadata, matrix shapes), symlinks
    it under the local name into an isolated store (`orblib_ghcheck/…`), blocks `agama.orbit`, and
    evaluates a gh_id=0 control and gh_id=1/3 on the same library. A library from another host
    has another `GEOM_HASH` (bit-level differences of the aperture vertices; grids and sector
    summaries print identically) and needs `--allow-foreign-geometry`; the control shows the
    cross-host offset.
  - rebuild (gh_id=2 or 4): fresh integration with `agama.setRandomSeed(<row seed>)` first (the IC
    stream of the stored library), nothing stored; ICs are compared with a local copy of the
    stored library when there is one. `--int-times 100,300,1000` repeats every point per
    integration time (passed to the objective as `intTime`, in Tcirc; checked against the
    history record; ICs do not depend on it), `--with-t-model` (alias `--with-gh1`) adds the
    `'t'` model with the same data and ICs (`T_COMPANION`: gh_id=1 for 2, 3 for 4; not stored),
    `--family nearsph|compact|both`. Results are keyed `gh<N>_T<intTime>` with deltas
    `gh<N>_minus_gh<companion>_T<intTime>`. The `'a'` Target records twice as many images: an
    integration takes ~1.8× longer than with `'t'`/`'n'` (~175 s per 100 Tcirc at 8 threads). Never save libraries with
    intTime ≠ 100: neither the key nor the reuse check of the harness contains intTime.
  - Rows: `ghcheck_<hostname_proc>.txt` in the state directory (default
    `../results/logs/ghcheck/<mode>_gh<N>_<stamp>/`), matched by no pool glob — rows with an
    explicit alpha must not enter an alpha=2 pool. Report `report_ghcheck.{json,txt}` with the
    data change vs gh_id=0 (shift, error ratio), penalties and deltas to the reference row.

## 3o. Data symmetrisation in the sky plane (`--data-sym`, `--model-sym`, `--target-gamma`; DECISIONS 2026-11-15)

Since 2026-11-18 the sky-plane modes (`none`, `point`, `bi`) use zero spatial PSF for both
observations and orbit targets, including projected Sersic aperture masses. Their history tag
includes `_psf0` and their geometry hash changes; old 10 pc libraries are not interchangeable.
Legacy retains 0.01 kpc for reproduction; the velocity PSF is unchanged.

Velocity measurement errors are a **scoring** convention (`--velocity-errors mixture|none`).
Sky-plane modes default to `mixture`; legacy only supports `none`. `Target.velpsf` remains zero:
the observed GH/bootstrap and stored orbit coefficients are unchanged. Each aperture gets the
normalised mixture of its member stars' Gaussian errors (`prob` weights, already in internal
velocity units). This assumes the kernel is independent of intrinsic velocity within the aperture.
The forward operator scales the intrinsic spline by sqrt(Upsilon), broadens in observer units
using a zero-padded linear convolution and projects onto the observation grid, without
renormalising out-of-window flux. It is applied in the observed GH basis for solveOpt and
in the best-fit GH basis for the final penalty; aperture mass uses intrinsic coefficients.
Mock truth sampling remains intrinsic plus one measurement error. Prepare's mixture C1 truth
controls include per-aperture window loss and mass in the outer source intervals; the latter
does not estimate missing flux outside the recorded orbit library.

`_vemix1` isolates scored histories from `none`; the evaluation context includes the kernel
fingerprint, but the library key does not. A report without velocity-error metadata is `none`.
Resume mock fits only with a matching prepared manifest; use a new state directory for a
different convention. Geometry (including spatial PSF) must still match.

`run_velocity_pair.py --points-report SCAN --source-report CONTROL --state-dir NEW` compares
none/mixture at the two fixed Ba-A25-q finalists (i90/T200). CONTROL must be a psf=0 none
report with saved libraries; SCAN supplies parameters, not scores. `--build` instead of
`--source-report` explicitly builds a fresh control report and two libraries. In refit mode
there is no integration fallback. The local `velocity_pair_T200.sh` wraps these steps.

IC-noise scan (`run_datasym_compare.py --points-report R --ic-seeds 42,1-20`, DECISIONS 2026-11-18):
the frozen points of R are integrated once per seed K (`agama.setRandomSeed(K)`, `# ic_seed: K` in the
history), seed-major (all points at K before K+1), report keys `T<T>_s<K>`; `--save-orblib` is refused
(the library key does not depend on K). A failed (seed, point) goes to `entry['errors']` and the scan
continues (status `failed`). `--explicit-alpha` gives points without alpha `alpha=2.0` (the evaluation
path of the free-alpha search; checked against the module `alphah`). `--control-report report_pair.json`
(needs `--velocity-errors`): at its IC seed every point must reproduce the stored penalty exactly,
Upsilon within 1e-12 (the run value comes from the history row) and `ic_identical` with the reference
library of R, otherwise status `control_failed` and exit 1. `--summarize-seeds REPORT…` (standard
library) merges scans (restarts) into `report_icnoise.{json,txt}` in `--state-dir`: penalty/Upsilon
n, mean, std, SEM, median, q16/q84, min/max over the seeds other than the control, the control's z,
the paired difference of every two points over common seeds (compact − nearsph under its historical
key; otherwise the alphabetically later minus the earlier name, key `<A>_minus_<B>` with `minuend`,
`subtrahend`, `fraction_gt_zero`; plus its correlation and the control difference); a repeated
(point, seed) counts once (`duplicates`), with other values it is an error; `completeness` lists
missing and failed runs. Without `--ic-seeds` the driver is unchanged. Local launcher:
`results/logs/icnoise/launch_icnoise_A25q_T200.sh` (`SEEDS`, `GROUP` for restarts, `DRY_RUN=1`).

Points from local searches (`--points-localpca NAME=STATE_DIR:ID`, repeatable, DECISIONS 2026-11-28):
instead of `--points-report`/`--control-report`/`--explicit-alpha`, the point is record ID of a
`run_local_pca.py` `search_state.json` with its own (free) alpha; needs `--ic-seeds`, `--velocity-errors`,
exactly one variant and one intTime. Read-only checks before any import (dry run included): state incl,
potential `l24`, subsample seed, intTime, velocity-error mode and harness options (`--save-orblib`
ignored, Target gamma `zero` = `--data-sym` default) equal to the run's; one recorded
exp_id/GEOM_HASH/evaluation context; the record `ok` with parameters, IC seed (in `--ic-seeds`, the same
for all points), penalty, Upsilon and an existing saved library. After the harness import the module's
`EXP_ID`, `GEOM_HASH`, `EVALUATION_CONTEXT` must equal the state's (else `ConfigError` before the first
evaluation). The record is also the control: at its IC seed penalty exact, Upsilon within 1e-12, ICs
identical to its library, otherwise `control_failed`, exit 1. Local launcher (R_e 20.1′, compact and
intermediate minima): `results/logs/icnoise/launch_icnoise_re201_A25q_T200.sh` (`DRY_RUN=1`; every
run starts with seed 42; `RESUME=1 GROUP=…` skips seeds complete for all points, refuses other points).

- `--data-sym legacy` (default) is the old path, bit-identical (checked against the pre-change
  harness for gh_id 0 and 3: GH values/errors, GEOM_HASH, evaluation context, history id, key):
  doubled stars, data Target symmetry from gh_id. `--target-gamma zero` (legacy only optional,
  tag `_tg0`) sets the LOSVD Target `gamma=0`; the default `posang` keeps `gamma = posang-90`,
  which rotates the already posang-rotated stars back to east/north, i.e. applies the apertures
  47.7° off the galaxy axes (Q38).
- `--data-sym none|point|bi` (require `--model-sym t|a|n`, `--gh-id 0`, no `--no-double/--Q1`,
  Target gamma 0): u = x (major axis), w = y_, v = vl − v_sys. Admissible symmetries: point
  `(−u,−w,−v)` for any point-symmetric model; bi additionally `(−u,w,−v)` and `(u,−w,v)` for an
  axisymmetric, z-symmetric, phase-mixed model at any inclination. No copies: every star once,
  data Target `'n'`; apertures are built in the fold region (`FOLD_SECTORS`: none = 8 legacy
  sectors, point = half plane with 5 sectors, bi = quadrant with 3) from the folded coordinates
  (`fold_stars`), central aperture = first n_bin stars as in legacy, radial rings per sector with
  boundaries from the sector's own stars, a remainder < n_bin/2 merged into the previous ring
  (`partition_folded`). Without `--n-bin`, n_bin is the largest value giving `--n-apertures` (25)
  apertures (`choose_n_bin`; history tag `nbA25`, the real n_bin enters keys/metadata/context).
- Each base aperture (`sectAPP`) is represented by its mirror images (`mirror_polygons`, image-
  major order, `FOLD_IMAGES` signs); `fold_losvd` sums the images and reverses the velocity
  B-splines (k → nb−1−k, symmetric `gridv`) of images with sv = −1. The same operator folds the
  data cube (and every bootstrap cube; one deviate per real star) and, via
  `FoldedKinemDatasetGH.fold_matrix`, the orbit matrix right after `agama.orbit`; aperture masses
  of the model are folded likewise. Stored libraries hold the folded matrix.
- Identity: `DSYM_TAG = _ds<mode>v1_ms<sym>` (or `_tg0`) in history ids, `orblib_key`
  (`_dsym-v1…` marker) and the evaluation context; `DSYM_CODE` is written to the `.npz`
  (`dsym_code`, optional scalar of `orblib_storage`) and compared on local reuse together with
  `intTime` (both previously unchecked). Legacy names/contexts unchanged.
- No-orbit checks (`results/logs/ghcheck/symplan/datasym_check.log`): legacy identical; 25
  apertures with n_bin 111–118; cube masses within a few % of the star weights (B-spline/PSF
  smoothing); folded Sersic aperture masses exactly K× the base; velocity reversal exact; bi data
  identical at incl 70 and 90; at incl 90 legacy `'t'` on the doubled stars folded = 2 × the bi
  fold (4e-8), at 70 not (the inclination dependence of Q34).
- Comparison driver `run_datasym_compare.py`: variants L0t/L0a (legacy gh3/gh4), L1t/L1a (legacy,
  gamma 0), Pt/Pa, Bt/Ba (optional Nt/Na); one `agama.orbit` per point and intTime with the LOSVD
  targets of all variants (`SharedOrbits`; each variant's objective runs unchanged and must sample
  bit-identical ICs/times), history `dscmp_<hostname_proc>.txt`, report `report_dscmp.{json,txt}`.
  `--num-orbits` is a plumbing smoke test only. Cost: 8 targets (4 `'a'`) per integration.
- Geometry flags (new modes only; legacy rejects them, DECISIONS 2026-11-16): `--rings greedy`
  (default, as above) | `quantile` — every sector gets k rings of equal weight cut at the
  quantiles of its cumulative star weight; with `--n-apertures` the n−1 rings are apportioned to
  the sectors ∝ their weight (largest remainder, k ≥ 1: the count is exact) and n_bin (central
  aperture) minimises the spread of the aperture weights; with an explicit `--n-bin`, k =
  round(W/n_bin). `--r-max X|none` (default 2.1 kpc, elliptical radius; `none` = no cut). Tags
  `_rq`, `_rmax<X>`/`_rmaxnone` are appended to `DSYM_TAG` only when non-default, so default ids,
  keys and GEOM_HASH are unchanged (Ba: n_bin 113, `d16d4e9a`). Real data, bi, r_max 2.1, quantile:
  12/25/50 apertures → n_bin 246/109/57, weights 228–246 / 108–123 / 56–58 (greedy 25: 64–169);
  without the cut 3015 instead of 2882 stars, outer edge ≈3.46 kpc. The old 1000-pixel limit is
  `schwarzlib.makeGridForTargetLOSVD` (automatic uniform grid) — never called here, the harness
  passes its own non-uniform gridx/gridy.
- Driver geometry tokens: a non-legacy variant name may carry `-A<n>` (`--n-apertures`), `-q`
  (`--rings quantile`), `-R<kpc>|-Rnone` (`--r-max`), e.g. `Ba-A50-q`; duplicates of the same
  definition are rejected. The report lists rings, r_max, stars and the aperture-weight range.
  `--save-orblib` (driver): every variant is loaded with `--save-orblib` and writes its own
  `.npz` (folded matrix, shared ICs, `dsym_code`, `intTime`; own key/GEOM_HASH) into
  `--orblib-dir` through the driver's `Store`; the report records the path. Never reused there.

## 3p. Mock-data calibration (`run_mock_calibration.py`, diagnostic; DECISIONS 2026-11-17)

- Inputs: the aperture-scan report (`report_dscmp.json` with saved Ba, Ba-A12-q, Ba-A25-q, Ba-A50-q
  libraries) and, for E3, a second `run_datasym_compare.py --variants Ba-A25-q,Pa-A25-q
  --save-orblib` report. Library headers are checked (`n_bin`, `dsym_code`, `intTime`,
  `numOrbits`, GEOM_HASH in the name); the truth (A25) and cell (A50) libraries of a point must
  have identical ICs.
- Truth of a point: weights and Upsilon* of the fit of the real data with its Ba-A25-q library;
  model LOSVD in the 50 A50 cells (same orbit index). Mock: real positions/prob/errors, folded
  velocity drawn from the star's A50 cell (inverse CDF of the B-spline LOSVD on `gridv·√Υ*`,
  negative lobes clipped), times sgn(u), plus `err·N(0,1)`; seed `--seed + 1000·truth + r`.
- `observe()` repeats the harness data block (fold, paired bootstrap with numpy seed 42,
  `ghMomentsErrors`); `with_constraints()` swaps the GH constraints of the kinematic dataset
  (formulas of `KinemDatasetGH.__init__`, aperture masses kept); `fit()` repeats the Upsilon
  search of the objective (protocol 'exp': empty bracket history, 25% subsample with
  `default_rng(20261001)`, bounded Brent on [0.1, 1.6], final full solve) through
  `solve_orbit_library`, matrices as lossless float32.
- Experiments: E1 own library at 12/25/50 apertures; E2 the other family's library (D =
  P_compact − P_nearsph); E3 point fold + Pa-A25-q vs bi + Ba-A25-q of one integration (X =
  P_Pa − P_Ba; when the E3 Ba-A25-q library is bit-identical to the scan one its fits are shared).
  100 mocks per truth for 25 apertures/E3, 50 for 12/50 (the 12/50 mocks are the first 50 of
  the same catalogues).
- Steps: `--dry-run` (no AGAMA) → `--prepare` (C1 refit of the real data = report values within
  1e-6, C2 `observe(real)` bit-identical to the module GH, C3 dataset formulas, C4 sampler vs
  `agama.bsplineInterp`; observed penalties; `truth_<point>.npz`; `prepared.json`, status must
  be ok) → `--smoke` (2 mocks, 25 apertures, `fits_smoke.jsonl`) → `--shard i/K` (fits r with r %
  K = i, library-major, resumable, `fits_<i>.jsonl`) → `--summarize` (`report_mockcal.{json,txt}`,
  `mockcal.png`; p-values with the +1 correction). Launcher: local
  `results/logs/mockcal/launch_mockcal.sh` (tmux). Tests `tests/test_mock_calibration.py`.
- Caveats: E1 fits the truth's own orbits (lower bound for a perfect model); no gradients inside
  A50 cells; non-members not modelled; bootstrap seed fixed as in production.
- Re-run with psf=0 + mixture (2026-11-18): libraries of all four variants (Ba-A12-q, Ba-A25-q,
  Ba-A50-q, Pa-A25-q) from one integration per point, built by `run_datasym_compare.py
  --points-report <report_dscmp.json>` (frozen parameters, IC seed and IC-reference library of an
  earlier report instead of the search tables) with `--velocity-errors mixture --save-orblib`; one
  combined report serves as `--source-report` and `--e3-report`. `--require-psf0-mixture` refuses
  any other library. Experiment `E1N` (mixture libraries only) refits the A25 E1 mocks with a
  `none`-scored copy of the module (same matrices, catalogue, subsample seed): paired Upsilon bias.
  Every fit row carries `mode`; resume keys on (library, truth, r, mode); rows without `mode` are
  the run's mode. `--pair-report report_pair.json` adds prepare check C5 (scan Ba-A25-q matrices
  bitwise = pair library; both modes reproduce the pair P/Upsilon). `prepared.json` stores a run
  manifest (libraries + scoring, points, ICs, seeds, experiments) that shards and the summary must
  match. The summary adds the standard error of the mean, raw tail counts, paired 12/50-vs-25
  differences on common realizations, the E1N section and a completeness record (missing, failed,
  duplicated, unexpected fits; duplicates are counted once). Launcher: local
  `results/logs/mockcal/launch_mockcal_psf0_mixture.sh` (BUILD_LIBS=1 or LIBS_REPORT=…,
  STOP_AFTER_SMOKE, SHARDS×THREADS ≤ 8 cores).

## 3q. Local search in the new data scheme (`run_local_pca.py` scheme options; DECISIONS 2026-11-19)

Opt-in options of `run_local_pca.py` (without them configs, argv and saving are unchanged, old
states resume): `--data-sym/--model-sym/--target-gamma/--n-apertures/--rings/--r-max/--velocity-errors`
(passed verbatim to the harness import of the shared `run_q_profile.build_evaluator`), `--int-time T`,
`--save-all-libraries`, `--weight-temp`, `--control-report R --control-point P`. Tests:
`test_local_pca.py` (`*scheme*`, `*control*`, `*weight_temp*`), `test_q_profile.py` (`*build_evaluator*`).

- Config key `scheme` (flags, `int_time`, `save_all`, effective `velocity_errors`, `harness_args`) enters the
  identity: resume with another scheme, intTime or `weight_temp` is refused. The harness
  `EVALUATION_CONTEXT` hard-codes intTime 100, so intTime is identified only by the driver config.
- intTime: the objective is wrapped once with `functools.partial(intTime=T)`; every history block must
  record `orbitlib.intTime == T`, else the evaluation is `failed`.
- Libraries: the driver's `save_library` stores the captured *raw* `agama.orbit` matrices, but the sky-plane
  modes fold them afterwards (`fold_matrix`) and need `dsym_code` ⇒ in those modes it is never used.
  `--save-all-libraries` adds the harness `--save-orblib`: the harness writes every evaluation's library
  (folded matrix, `dsym_code`, `intTime`, `alpha`, own key/GEOM_HASH) into `--orblib-dir` before the
  Upsilon search; the record holds `library = {name, dir, size_mb, save_s, writer: harness}`.
  `--shared-orblib` is refused with it and in the sky-plane modes (not required there); a sky-plane
  search without it saves nothing. Disk: the Store reserve (`ORBLIB_RESERVE_BYTES`) stops the run (exit 75).
- After import the driver checks `DATA_SYM`, `SAVE_ORBLIB`, `POT_TAG` (and `VELOCITY_ERRORS` if given).
- `--weight-temp` replaces the PCA weight temperature 0.1 (legacy scale); `improve_rel`, `cutoff_start`
  unchanged (the absolute 0.6 cutoff never triggers at the new penalty scale).
- Control: R is a `report_pair.json`-like report (`points.<P>.params`, `fits.<mode>.penalty/upsilon`,
  `library`, `ic_seed`, `subsample_seed`, `int_time`, `geom_hash`). At config time `ic_seed` 42, the
  subsample seed and intTime must match and initial point 0 must equal P's parameters exactly (alpha 2.0
  when R has none). Before any integration the harness GEOM_HASH must equal R's. After initial evaluation
  0: penalty exactly equal, |ΔΥ| ≤ 1e-12, ICs of the saved library identical to R's library ⇒
  `state.control.status = ok`; otherwise `RunFailed` (exit 1, state kept), re-checked (not re-evaluated) on
  resume. Bit-identity needs the control's thread count (per-thread AGAMA RNG streams).
- Dry-run prints the harness flags, intTime, save mode, weight temperature and the control; the report
  adds `scheme`, `weight_temp`, `control`.
- Local launcher (fornax-dwarf, private): `results/logs/localsearch/launch_localsearch_compact_A25q_T200.sh`
  (tmux; `DRY_RUN=1`, `RESUME=1 S=<stamp>`; graceful stop via `<orblib-dir>/.storage/STOP`).

## 3r. Stepped outer aperture (`run_stepped26_benchmark.py`, local diagnostic)

The private launcher `results/logs/launch_stepped26_benchmark.sh --dry-run` checks the
source report, archive headers, real catalogue membership and observed GH constraints,
without solving, calling `agama.orbit` or creating a run directory. Without the flag it
runs two fixed points sequentially in an 8-CPU, 16-GiB scope. This is **not** `--r-max none`:
the original inner quantiles, polygons and spatial grid are frozen. Aperture 26 follows
the actual outer polygon edges and radial steps in the quadrant, mirrored with `bi`
velocity signs, on its own enclosing spatial grid. Each new star is assigned once.
Only the terminal aperture's observed GH row, errors and velocity-error mixture change
in the inner dataset. Its original intrinsic orbit matrix is still valid.

Both historical fits must replay before predicting the ring with frozen weights and
Upsilon. The subsequent joint fit uses **one** kinematic dataset (all aperture masses
and GH constraints, one shared weight vector). The two paths are (A) read the parent
and integrate for the new ring only, and (B) regenerate identical ICs and integrate
density, old apertures and ring in one call. A/B order is reversed at the second point.
The driver rejects mismatched orbit rows, matrices, frozen predictions or joint scores.
`artifacts/comparison.json` reports `orbit_s` and `same_result_wall_s` per point, seconds
saved (`B-A`) and speedup (`B/A`). Control and validation, fit stages and delta I/O are
identified separately. Old-fit replay warms the OS cache; no forced cache flush.
`process_peak_rss_kib` is the process lifetime high-water mark, not per-target memory.

Only a verified `ringdelta_*.npz` is published for each model in the new private directory:
intrinsic folded coefficients per orbit and a binding to the parent file SHA-256, IC row
order/times and target geometry. It is **not** a standalone library or storage-queue file.
Without the parent it cannot recreate the joint solve. A future standalone library would
require a new key and two-grid metadata; no replacement, migration or upload is done here.

### Local ring-only batch (path A)

`run_ringonly_local.py` and the private `results/logs/launch_ringonly_local.sh` apply
this scheme to the pinned local parent inventory. `--dry-run` verifies headers, duplicate
keys, benchmark geometry, GH rows, control deltas and space, but does not solve,
integrate or create the store. `--apply --limit 1` starts a fresh store, replays the
two joint benchmark controls using their existing deltas, then processes one new
parent. `--apply --resume` continues sequentially (also after a failed pilot).
Each new projection uses only the ring target, the parent's IC rows and times.
The inner matrices are decompressed only for the joint Upsilon search/full solve.

The tagged SQLite history has a `fits` view with numerical columns and `history`
records with input paths, checksums, timings and contributions. A successful
joint row is committed once, separately from atomic delta publication. Failed fits
leave no history row; a previously published, validated delta avoids reintegration.
The two control deltas stay in the benchmark directory. Retain it and the original
parents. The launcher does not upload, replace parents, feed other search histories
or start a halo optimization. An inventory/scheme change, corrupt delta, different
control result, concurrent writer or insufficient disk reserve stops processing.

### Superseded Sersic 16.4′ libraries (`--scheme ser0`, DECISIONS 2026-12-04)

The current harness refuses `--ser-id 0`, so `run_stepped26_ser0.py` extracts the harness
that built these libraries (`git show 10d0c4f:…orblib_exp.py`, SHA-256 pinned) into a
private temporary file and imports it with `--ser-id 0` and `AGAMA_TABLE3=py/table3.dat`.
Everything else is `run_stepped26_benchmark.py`, unedited (its SHA is pinned in the ser1
artifacts). Benchmark points: `compact`/`nearsph` of the seed-42 ser0 IC-noise report; its
libraries are replaced by SHA-identical copies under `--parents`. A library without
`alpha.npy` keeps its alpha-free key; the potential uses the harness `alphah = 2`
(`alpha_implicit` in the history). Any `sersic_re_arcmin` member is refused.
`run_ringonly_local.py --scheme ser0` (default `ser1`, unchanged) uses its own tag,
glob and store. In both schemes each parent without a joint row passes an IC gate
first (also in `--dry-run`): seed 42, rebuilt potential, resampled ICs and `Tcirc·200`
must be bitwise equal to the stored ones (≈0.4 s; a 20.1′ potential fails it).
`--old-control FILE:ID` (dry-run) replays an old 25-aperture fit exactly from a
`search_state.json` record or a `report_dscmp.json` control point.

### Velocity-error pilot on fixed ser0 models (`run_velnoise_ser0.py`, DECISIONS 2026-12-06)

Reuses the ser0 ring scheme (`run_ringonly_local.prepare`, archived harness) and, per model
of `--models ROLE=key10,...`, the parent's density/inner matrices plus its ring delta, checked
against the ring-only history row (scheme, geometry, parent/delta SHA, IC/time digest). Catalogue
`r=0` = measured velocities: its 26-aperture GH must equal the history scheme exactly and every
fit must reproduce the history penalty (1e-8) and Upsilon (1e-10), otherwise stop. Catalogue
`r>=1`: one deviate per source star, `vl + err_v*z[src]`, `z` from
`PCG64(SeedSequence([seed, r]))` in P21 row order, shared by all models; GH are rebuilt in the
historical order (25 cut-sample apertures, then terminal + ring) with the standard bootstrap
errors; Upsilon and weights are refitted (`checked_fit`). Catalogue-major, append-only
`fits.jsonl` with `manifest.json`; an existing `--output` resumes only with an equal manifest.
`summary.{json,txt}`: paired contrasts vs the first compact role, sign changes, leaders,
Upsilon shifts. `--dry-run` builds all catalogues without fits. No `agama.orbit`, no writes to
any history.
`run_velnoise_ser0_all.py` applies the same catalogues (same seed, `r=0..20`) to every row of
the ser0 ring-only history (`--expected-models 331`), model-major in order of the historical
joint penalty: each parent + ring delta is verified and read once, then fitted on all catalogues.
Every model's `r=0` fit must reproduce its history row (else stop); a failed perturbed fit is
recorded as `status: failed` (the model is then excluded from the summary) and the run goes on.
`summary.{json,txt}` (every `--summary-every` models and at the end; `--summarize DIR` any time):
best model per catalogue with its parameters and origin, best-model and best-origin counts,
best non-compact (Q >= 0.375) and best per origin minus best compact, rank of the `r=0` best,
Spearman correlation of the penalties with `r=0`.

### Regularization strength on fixed ser0 models (`run_regul_ser0.py`, DECISIONS 2026-12-08)

Measured catalogue only, same ser0 ring scheme and per-model verification as
`run_velnoise_ser0_all.py` (`all_rows`, `verify`). Selection on the joint history penalty:
`--max-delta-p D` keeps `P - P_min <= D` (`--expected-selected` must match; excluded keys and
their `delta_p` go to the manifest; nothing is deleted). `--lambdas` starts with the control 1.
lambda = 1: one full `solve_orbit_library` at the archived Upsilon (no search) with the inputs of
`mc.fit`; penalty within 1e-8, identical weights digest and 24/25th/ring aggregates, else stop.
Other lambda: `checked_fit` on a proxy whose solver multiplies every `pen_reg` by lambda, so the
25% Brent probes and the final full solve both get `xpenq = 2*lambda*N` (N of that solve; checked
per fit and recorded). The penalty never contains the regularizer. Per pair: Upsilon (+ bound flag
within xatol), penalty, `N_eff = 1/sum(w^2)`, weights digest, probes, times and signed residuals
`(model - target)` of 26 apertures x `(V, sigma, h3, h4, h5, h6, mass)`: GH from `getGHMoments`
(broadened total profile, own basis) / `ghm_err`, mass from the unbroadened LOSVD integral /
`aperture_mass_err`; the per-component sums must equal `getPenalty` (rtol 2e-6, atol 1e-8).
Per-aperture sums square and sum GH residuals in their native dtype before adding
the mass term, exactly as the archived benchmark does. Stacking float32 GH with
float64 mass first changes rounding. JSON residuals are float64 on reload, so their
recomputed sums use the decomposition tolerance; the archival control remains strict.
Apertures 1-24 unchanged, 25 terminal (+1 boundary star), 26 ring. Each pair is a separate
`pairs/<key>_lambda<l>.json`, published atomically (`os.link`, never replaced); a failed refit is
recorded with its error and not retried; resume needs an equal manifest and re-verifies every pair.
`--pilot`: best of every origin plus the selected model of largest `delta_p`, same manifest.
`--check-pilot` exits non-zero unless every pilot pair is present and ok and the cut check passes
(the private launcher's `--chain` runs preflight, pilot, this gate and the full run in sequence).
`summary.{json,txt}` + `residuals.npz`: best per lambda, rank changes, Spearman, Upsilon/N_eff
shifts, family contrasts, fixed-pair (lambda=1 bests) decomposition of the change by component,
aperture group and top cells, cut check (largest gap reduction vs D/2). No orbit integration.

### Ser1 point inclination fan

The separate local ser1 point-fan driver (`run_ser1_point_fan.py`) uses the archived
edge-on response, reprojected edge-on trajectories, and inclination-specific dynamics
on the same paired catalogues. Only the exact archive replay uses fixed Upsilon.
It validates a small native-target pilot before the full fan, stores trajectories
but no new contribution matrices, and has no scan mode. Launch, numerical gates,
resume and reporting: `results/doc/COMMAND_ser1_pointfan.md`.

`orbit_process_pool.py` provides a bounded unordered process map (`workers`) and
temporary shared NumPy buffers (`shared_matrices`). The fan keeps one spawn pool
across stages, pinned to the launcher's CPU set with BLAS/OpenMP=1 per worker.
One block owns one output row range; pilot subset rows retain archived order.
For fits, the same buffer is mapped read-only and small constraints come from
the coordinator (not rebuilt at a different affinity). Only the coordinator
publishes fits or advances a gate. Worker count is a runtime setting, not part
of the scientific key; the code digest still binds resumes.

A separate one-orbit diagnostic can tap the internal quadrature before unit
conversion, keeping ordered midpoint coordinates and native step durations.
Replay uses the same target classes and final normalization and checks archived
coefficients bit for bit, in a fresh process with integration disabled. The
private binding is built separately; this is not a fan mode or a change to AGAMA.
Reproduction and storage format: `results/logs/native13469_b90/NOTES.md`.

`run_ser1_matrixfan.py` is a separate single-parent native-only plan. It can
accumulate several viewing geometries during one edge-on integration and/or
integrate each geometry independently. It checkpoints folded matrix blocks,
not trajectories. Fits share sealed files via read-only mmap and publish signed
aperture residuals, squared components and aperture totals immediately. See
`results/doc/COMMAND_ser1_matrixfan.md` for commands and restart semantics.

The separate local inclination comparison driver reuses the completed compact
C records and the competitors' edge-on archives. Only other inclinations use
`matrix_group` with one native projection and dynamics built at that inclination.
Scientific and archive-control fits follow `score` unchanged. Preflight, restart
and the paired fixed-parent comparison: `results/doc/COMMAND_ser1_inclination5.md`.

For a local-search winner without an edge-on archive, the separate paired-check
command reads the sealed off-edge fit and builds only the missing native
edge-on library, without changing the fixed-parent archive gates. See
`results/doc/COMMAND_ser1_pair90.md` for preflight, signed contrast and resume.

The fit-only off-edge follow-up maps the local winner's sealed matrix in place
and reuses the measured fit. Reference fan observations identify the common
velocity perturbations. Command: `results/doc/COMMAND_compact10_c85_fan.md`.

For the scoped edge-on scan, the tail uses measured data only. The pilot
keeps each matrix for its complete catalogue/regularization grid and validates
the archival baseline before refitting. See `results/doc/COMMAND_ser1_c90_tail_pilot.md`.

The remaining edge-on group scan uses the same solver and catalogue IDs;
verified full fans enter the final ranking by reference. Resume validates the
published fits without retaining their residual arrays in memory. Command:
`results/doc/COMMAND_ser1_c90_group1.md`.

The separate local parametric-bootstrap pilot samples the intrinsic stepped
LOSVD of each generating fit and adds one measurement error per star. Unlike
the velocity-perturbation fan, it resamples the latent velocities, not the
measured ones. It replays measured controls and refits shared mock catalogues
on fixed native matrices. See `results/doc/COMMAND_ser1_paramboot.md`.

The local C90 regularization extension verifies the sealed stage-6a scan
and reuses its fit worker without editing the hashed driver. Only new
strengths are written to the stage-6b directory. Predictive comparisons
use the same complete training cases across strengths and exclude the
training draw from scoring. See `results/doc/COMMAND_ser1_stage6b.md`.

Stage 6c applies the full-covariance fit worker to the measured C90
constraints, not mock draws. It verifies the earlier full fits and archive
controls, then shares a batch of fixed libraries across the additional
strengths. See `results/doc/COMMAND_ser1_stage6c.md`.

The local Stage 6s launcher replays the measured controls on each native
matrix and retains final weights for paired velocity perturbations under
the same fixed GH blocks. The subsequent PM projections use measured
solutions only. The v2 driver records archive differences in the measured
checkpoint and log, then collects them in `control_mismatches.tsv` after
LOS. Differences do not interrupt valid solves. `REVIEW` flags numerical
outliers or changes to the measured ranking checks. PM always binds to
the saved replay weights. No separate pilot. See `results/doc/COMMAND_ser1_stage6s.md`.

The fit-only inclination extension reuses the same covariance transform
but selects the native worker view and aperture targets for each angle.
It checks the sealed C matrices and compares only exact-coordinate matches
to the archived C90 summary. See `results/doc/COMMAND_ser1_covfit_incl.md`.

The separate reciprocal check builds missing counterparts with `matrix90`
for a new edge-on halo and `matrix_group` for a new off-edge halo. It reuses
the inclination-specific covariance worker and checks archived fits before
any orbit integration. See `results/doc/COMMAND_ser1_covpair.md`.

Stage 6d masks the requested GH blocks in both the linear constraints and
the outer Upsilon score, retaining all aperture masses. The omitted GH
predictions are scored after fitting and never select the winning halo.
See `results/doc/COMMAND_ser1_stage6d.md`.

Stage 6f draws fresh velocities from stored stage-5 profiles. Only the
observational stepped-26 projector is needed at run time. It replays
measured and archived GH controls before projecting fresh catalogues.
No orbit libraries or dynamical solves. See `results/doc/COMMAND_ser1_stage6f.md`.

Stage 6g replays the final full solve at the stored stage-6c Upsilon and
checks weights and residuals before saving intrinsic profiles. It then
reuses stage-6f sampling and projection with identical random streams and
reports paired transitions. See `results/doc/COMMAND_ser1_stage6g.md`.

Stage 6m reuses the archived C90 full fits for new generators and the
stage-6a fit worker on fresh catalogues. It fixes the Q strata before
sampling, separates generators from the main comparison grid, and
rescores alternative grids without refitting. Recovery and held-out
comparisons are paired. See `results/doc/COMMAND_ser1_stage6m.md`.

Stage 6o is a separate local driver: new native C90 matrices, no measured
halo selection, synthetic velocity template and photometry-only generator
weights. `plan` is read-only; `pilot` and `run` integrate orbits. The pilot
is a required subset of the full design. See `results/doc/COMMAND_ser1_stage6o.md`.

## 4. Editing rules

- `bounds_original` is defined **twice** in the script — change both or neither. Experimental rho0
  floor: 3 since 2026-11-27 (Q41), 1 since 2026-11-29 (production 10); states made with an older floor
  cannot be resumed (stored `bounds` differ), only imported as free-alpha priors (with `--prior-control`,
  the harness sha changed).
- Keep diffs surgical; no refactoring of neighbouring code.
- Document new behaviour **here**, not in `AGENTS.md`.

## 5. Verification (safe, no AGAMA, no cloud)

```bash
cd tests && ../.venv-ai/bin/python -m pytest -q test_orblib_q1.py \
    test_orblib_storage.py test_single_model.py test_launch_tycho.py test_q_profile.py \
    test_local_pca.py test_rh_profile.py test_incl_fan.py test_ghid_check.py test_datasym.py test_datasym_compare.py \
    --rootdir=. --import-mode=importlib -p no:cacheprovider
cd .. && python3 -m py_compile py/Fornax_P21_PCA_w3Sersic_orblib_exp.py \
    py/orblib_storage.py py/run_single_model.py py/run_q_profile.py py/run_local_pca.py py/run_rh_profile.py \
    py/run_incl_fan.py tests/test_orblib_q1.py
bash -n py/launch_orblib_exp.sh && bash -n py/launch_single_model.sh \
    && bash -n py/launch_multi_model.sh && bash -n py/launch_tycho.sh && git diff --check
```

Do not run `python -m pytest` from the repo root: local `py/` shadows pytest's
`py` module. Launcher and helper `--help` are side-effect free.
