# Repository Cleanup & Restructuring — 2026-12-01

Branch: `cleanup/full-repository-audit-2026-12-01`
HEAD before cleanup: `08fb29284c1c03585201db8d3fb4d0e497347c1d`
HEAD after cleanup: `08fb29284c1c03585201db8d3fb4d0e497347c1d` (unchanged — no commit, no push, no branch switch)
Working tree after cleanup: 9 modified files + 3 untracked files, all pre-existing work from the V3 restoration task, plus this cleanup's `.gitignore` edit.

## 1. Method

Every directory was walked recursively (`find`, `du`, `git ls-files`, `git check-ignore`),
every deletion candidate was grepped for references across `src/`, `scripts/`, `backend/`,
`frontend/`, `tests/`, `docs/`, `README.md` and configuration before it was removed, and
`git ls-files` was used to prove that no tracked file was deleted. Nothing was removed
because it was large, old or merely untracked. Every file that could not be classified with
certainty was retained and is listed in §6.

## 2. Inventory before cleanup

| Path | Files | Size | Notes |
|---|---:|---:|---|
| `Datasets/` | 53 | 20 GB | source archives, V3 partitions, sequence arrays, metadata, scaler/medians/features |
| `Models/lstm_world_model_v3_gpu_run2/` | 66 | 237 MB | V3 checkpoint, config, 17 evidence directories |
| `src/` | 20 | 124 KB | research package |
| `scripts/` | 29 | 328 KB | pipeline / training / evaluation / diagnostics / streaming / legacy |
| `backend/` | 40 | 416 KB | FastAPI app + tests |
| `frontend/` | 5 257 | 91 MB | React console (`node_modules` dominates) |
| `reports/` | 27 | 11 MB | research and analyst reports |
| `tests/` | 4 | 32 KB | metrics / streaming / manual V3 end-to-end |
| `var/` | 6 | 2.6 MB | git-ignored runtime state (SQLite DB, uploads, generated review) |
| `.venv/` | — | ~1.2 GB | local Python environment |
| Root files | 13 | ~290 KB | 6 docs/reports, 5 audit CSVs/TXT, `RUN.txt`, `requirements.txt` |
| Total tree | — | 21 758 945 176 B | |

Root clutter at that point: five audit ledgers (`AUDIT_ARTIFACT_DETAILS.txt`,
`SentinelX-file-inventory.csv`, `quarantine-audit.csv`, `quarantine-reference-audit.csv`,
`quarantine-remaining-audit.csv`), 20 `__pycache__` directories (114 `.pyc`), two pytest
caches, a TypeScript build-info file, a chat-attachment scratch directory, two stale
agent logs, one abandoned model-experiment output directory and four empty directories.

## 3. Deleted (11 items, all verified untracked and unreferenced)

| Path | Size | Reason |
|---|---:|---|
| 20 × `__pycache__/` (114 `.pyc`) | ~1.4 MB | Byte-compiled caches; recreated by the interpreter; git-ignored. |
| `.pytest_cache/`, `backend/.pytest_cache/` | ~60 KB | pytest run state only; recreated on the next run. |
| `frontend/tsconfig.tsbuildinfo` | 961 B | `tsc` incremental cache; recreated by `npm run build`. |
| `.cloud-attachments/` (1 `.webp` + `.gitignore`) | 60 350 B | Chat-panel scratch upload; ignored by its own `.gitignore`; no project reference. |
| `logs/agent_backend.log` | 517 B | Content read first: startup banner + `WinError 10048` bind failure transcript. No evidence value. |
| `logs/agent_vite.log` | 228 B | Content read first: Vite dev-server banner only. |
| `Datasets/Browse CIC-IDS-2017.mht` | 2 108 B | A saved browser page, not dataset content; zero references in code, scripts, docs or config. |
| `Models/lstm_world_model_v3_gpu_run2/multi_step_forecasting_v3/` | 1 KB (1 CSV, 4 data rows) | Abandoned pre-fix run. Its 4 rows are byte-identical to the first 4 rows of `multi_step_forecasting_v3_fixed/multi_step_metrics.csv`; `scripts/evaluation/46_multi_step_forecasting_v3.py` writes to `_fixed` (`OUTPUT_DIR`, line 24) and `backend/app/services/artifacts.py` registers `_fixed`. |
| Empty `artifacts/` | 0 | No `.gitkeep`, no output dir required; grep for an `artifacts/` path in `src/`, `scripts/`, `backend/`, `tests/` returns only JSON field names, never a path. |
| Empty `artifacts/models/`, `artifacts/preprocessors/` | 0 | Same. |
| Empty `scripts/analysis/` | 0 | Untracked empty directory; no script or doc refers to it. |

Nothing in `Datasets/`, `Models/`, `reports/`, `var/` or `.git/` was deleted except the two
items named above.

## 4. Moved

| From | To | Why |
|---|---|---|
| `AUDIT_ARTIFACT_DETAILS.txt` | `reports/audit-history/` | 186 KB per-file audit dump; unique local evidence, but root clutter. |
| `SentinelX-file-inventory.csv` | `reports/audit-history/` | 52 KB inventory snapshot of the pre-cleanup tree. |
| `quarantine-audit.csv` | `reports/audit-history/` | Ledger of the V1/V2 quarantine (`~30 GB` recorded); the only record of what the earlier retirement removed. |
| `quarantine-reference-audit.csv` | `reports/audit-history/` | Reference ledger used to justify that retirement. |
| `quarantine-remaining-audit.csv` | `reports/audit-history/` | Remaining-candidate ledger. |

No code, script, test, config or document referenced any of these five files, so the move
could not break a path. `reports/audit-history/` was added to `.gitignore` because these are
local, regenerable audit records rather than product source.

## 5. Duplicates identified

| Pair | Finding | Action |
|---|---|---|
| `Datasets/archive.zip` ↔ `Datasets/archive/` | 10 entries; every uncompressed size matches. MD5 verified for `02-14-2018.csv` (`e69ce10d…`) and for `03-02-2018.csv` (`bfde2b2b…`, the one file whose extracted mtime is newer): extracted file and archive member are identical. | **Both retained.** The zip is the original source archive; the directory is what the pipeline reads. Removing either is prohibited by the protection rules. |
| `Datasets/archive1.zip` ↔ `Datasets/archive1/` | 13 entries, 122 260 500 B uncompressed, names and sizes match one-to-one with the 13 parquet files. | **Both retained**, same reasoning. |
| `Models/.../multi_step_forecasting_v3/` ↔ `..._fixed/` | Strict subset (horizon 1 only), identical values. | The partial one was **deleted** (§3); `_fixed` retained. |
| `Models/.../shap_explainability_v1|v2|v3/` | Successive SHAP runs; v3 contains `stability_comparison_v2_v3.csv`. | **All retained** — SHAP evidence is protected. |
| `reports/streaming_replay_v1/` ↔ `reports/streaming_representative_replay_v1/` | Different sizes (381 KB vs 3.9 MB), different sample sets. | Not duplicates; retained. |
| 5 × empty `src/sentinelx/**/__init__.py` | Identical empty files (MD5 `d41d8cd9…`). | Intentional package markers; retained. |

No other byte-identical files exist outside `Datasets/`, `Models/` and `.venv/`
(MD5 grouping over every non-ignored file under 3 MB returned only the `__init__.py` set).

## 6. Retained although obsolete or ambiguous

| Item | Why retained |
|---|---|
| `Models/.../shap_explainability_v1/` (716 KB) | Superseded by v2/v3 but explicitly protected ("existing SHAP results"). Only reference is the audit dump. |
| `Models/.../multi_step_forecasting_v3_fixed/` | Active evidence: API artifact registry + `reports/sentinelx_v3_forecasting_analysis_report.md`. |
| `Datasets/sentinelx_expanded_chronological_v1.csv` (6.9 GB) | Explicitly protected; input of the state builder. |
| `Datasets/sentinelx_expanded_observed_aggregates_v1.csv` (729 MB) | Explicitly protected. |
| `Datasets/archive/` + `archive.zip`, `archive1/` + `archive1.zip` | ~1.82 GB of duplicated bytes, but source data and provenance — protected. |
| `scripts/legacy/` (7 scripts) | Tracked, retired-by-directory-name pipeline stages that produced retained evidence; deleting them removes reproducibility context. |
| `experiments/run_experiment.py` | Referenced by `README.md` and `backend/app/services/system.py`. |
| `SENTINELX_FINAL_IMPLEMENTATION_REPORT.md`, `SENTINELX_PREDICTION_ALERT_IMPLEMENTATION_REPORT.md` | Unique experimental/implementation evidence; listed in `README.md`. |
| `frontend/dist/` (749 KB) | **Not** a disposable build output: `backend/app/main.py:107-110` mounts it at `/` when present. Rebuilt during verification instead of deleted. |
| `var/` (DB, `-shm`, `-wal`, uploads, generated SOC review) | Application database and runtime state — protected. |
| `logs/` (empty directory) | Left in place as the documented redirect target for operator-started processes. |
| `RUN.txt` (untracked) | Protected by instruction; untouched. |
| `.freebuff/project-id` | Tool workspace marker; not project content. |
| `.venv/` | The working environment; not repository content. |

## 7. Disk space reclaimed

21 758 945 176 B → 21 757 513 257 B = **1 431 919 B (≈1.37 MiB)**.

The number is small on purpose: 20 GB of `Datasets/` and 237 MB of `Models/` are protected
evidence, and the largest remaining duplicate pair (~1.8 GB of zips) is explicitly
preserved. `frontend/dist` was rebuilt rather than removed, and `.venv/` is unchanged.

## 8. Final structure

```
SentinelX/
├── README.md  FEATURE_STATUS.md  VERIFICATION_REPORT.md  RUN.txt  requirements.txt  .gitignore
├── SENTINELX_FINAL_IMPLEMENTATION_REPORT.md  SENTINELX_PREDICTION_ALERT_IMPLEMENTATION_REPORT.md
├── src/sentinelx/{data,features,models,training,inference,evaluation,explainability,utils}
├── scripts/{pipeline,training,evaluation,diagnostics,streaming,legacy}
├── experiments/run_experiment.py
├── backend/{app,tests,requirements*.txt,pytest.ini}
├── frontend/{src,dist,public assets,vite/tsconfig}
├── tests/
├── Datasets/            archives, V3 partitions, sequences, metadata, scaler/medians/features, diagnostics
├── Models/lstm_world_model_v3_gpu_run2/   checkpoint, config, 17 evidence directories
├── reports/             research reports + audit-history/ (git-ignored)
├── docs/                maintenance notes (this file)
├── logs/                empty; operator log target
└── var/                 git-ignored runtime state
```

No directory was created that does not hold content (`docs/` now holds this file), and no
file was relocated across packages, so imports, script paths and dataset paths are
untouched.

## 9. Protected assets verified present

| Asset | Size | Check |
|---|---:|---|
| `Models/lstm_world_model_v3_gpu_run2/best_model.pt` | 2 419 810 B | present, mtime 2026-11-08 12:18 |
| `Models/.../config.json` | 654 B | `sequence_length 10`, `input_features 209`, 197 389 train / 50 870 validation samples |
| `Datasets/sentinelx_model_features_v3.json` | 5 184 B | parsed: 209 features |
| `Datasets/sentinelx_standard_scaler_v3.joblib` | 5 583 B | present |
| `Datasets/sentinelx_train_medians_v3.npz` | 21 426 B | present |
| `Datasets/sentinelx_{train,validation,test}_{X,y}_seq10_v3.npy` | 1.65 GB / 165 MB / 425 MB / 42.5 MB / 262 MB / 26 MB | present |
| `Datasets/sentinelx_*_metadata_seq10_v3.csv` | 9.9 MB / 2.6 MB / 1.5 MB | present |
| `Datasets/sentinelx_expanded_{train,validation,test}_preprocessed_v3.csv` | 463 MB / 120 MB / 74 MB | present |
| `Datasets/sentinelx_expanded_{chronological,observed_aggregates,states}_v1.csv` | 6.9 GB / 729 MB / 752 MB | present |
| `Datasets/archive/` (10 files), `archive1/` (13 files) + both zips | 6.9 GB / 122 MB | present, extraction MD5-verified by sample |
| `Models/.../{shap_explainability_v1,v2,v3,explainable_triage_v2,explanation_validation_v1,historical_replay_v1,integrated_triage_v1,mitre_attack_mapping_v1,multi_step_feature_analysis_v1,multi_step_forecasting_v3_fixed,test_anomaly_evaluation,test_evaluation,triage_engine_v1,validation_anomaly_analysis,validation_attack_diagnostics_v1}` | 237 MB total | present |
| `src/sentinelx/features/sequences.py` | 9 642 B | sha256 `25934c90…c2f5f3` unchanged |
| `scripts/pipeline/68_generate_lstm_sequences_v3.py` | 17 795 B | sha256 `ec3ab983…57c49f` unchanged |

## 10. Verification after cleanup

| Check | Command | Result |
|---|---|---|
| Research tests | `PYTHONPATH=src .venv/Scripts/python.exe -m pytest tests -o addopts="" -q` | **42 passed**, exit 0 |
| Backend tests | `cd backend && ../.venv/Scripts/python.exe -m pytest tests -o addopts="" -q` | **57 passed, 1 warning**, exit 0 |
| Syntax check | `python -m py_compile` on `sequences.py`, scripts 66/68/46/69b, `artifacts.py`, `conftest.py` | exit 0 |
| Frontend typecheck | `npm run typecheck` | exit 0 |
| Frontend build | `npm run build` | exit 0, `dist/` regenerated (739 kB JS, 22.6 kB CSS) |
| API smoke, fresh process on :8011/:8012/:8013 | `GET /api/health`, `/api/docs`, `/api/datasets`, `/api/replay/meta`, `/api/models` | all **200**; replay `available: true` over `historical_replay_v1/replay_arrays.npz` + `sentinelx_test_X_seq10_v3.npy`; `active_run_id = lstm_world_model_v3_gpu_run2` |
| Feature contract | parse `sentinelx_model_features_v3.json` | 209 features (unchanged, no V1/V2 substitution) |
| Broken references | grep for every deleted/moved name in `src`, `scripts`, `backend`, `frontend`, `tests`, docs | only audit-ledger self-references; no code hit |

Test servers started for the smoke check were stopped by PID and their ports are free.
The pre-existing backend on `127.0.0.1:8000` (PID 14460) was never touched.

Not executed: anything requiring `torch`, `scikit-learn`, `joblib` or `shap` — those
packages are still absent from `.venv`, so scripts 21–24, 28–29, 31–32, 39–40, 46–47, 53
and live inference remain unrunnable in this environment. The Replay console UI was not
opened in a browser.

## 11. Remaining issues

1. **Missing ML dependencies** (`torch`, `scikit-learn`, `joblib`, `shap`) block training,
   evaluation, SHAP and live inference. `pip install -r requirements.txt` restores them;
   no configuration was changed here.
2. **~1.8 GB of duplicated archive bytes** (`archive.zip`, `archive1.zip` next to their
   extracted directories) remain by design. If the owner confirms the zips may live outside
   the repository, that is the single largest reclaimable item.
3. `scripts/pipeline/66_preprocess_expanded_states_v3.py` still uses CRLF with a leading
   blank line (works, but unusual for the rest of the tree).
4. `logs/` is empty; nothing in the application writes files there (logging goes to stdout).

No commit, push, merge, reset or branch switch was performed at any point.
