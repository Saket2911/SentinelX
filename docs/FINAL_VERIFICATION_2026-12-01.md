# SentinelX — Final End-to-End Verification (2026-12-01)

Branch `cleanup/full-repository-audit-2026-12-01`, base commit `08fb29284c1c03585201db8d3fb4d0e497347c1d`.
This report separates four things: results that were already recorded, results
reproduced in this session, checks executed for the first time, and the
environment limits that remain.

## 1. Environment

| | Windows `.venv` | WSL Ubuntu `~/sxvenv` |
|---|---|---|
| Python | 3.12.7 | 3.14.4 |
| numpy / pandas | 2.5.5 / 3.1.1 | 2.5.5 / 3.1.2 |
| scikit-learn / joblib / shap | 1.9.1 / 1.6.0 / 0.54.1 | 1.9.1 / 1.6.0 / 0.54.1 |
| torch | 2.15.0 **installed but not importable** | 2.15.0+cpu, importable |
| CUDA | `torch.cuda.is_available() == False` | `False` |

GPU: GeForce GTX 1050, 3 GB, driver 457.49 (CUDA 11.1). Current PyTorch CUDA
wheels need a 525+ driver, so no CUDA build was installed; everything ML runs on
CPU.

**Windows blocker (precise):** Windows Application Control ("Smart App Control",
`HKLM\SYSTEM\CurrentControlSet\Control\CI\Policy` → `VerifiedAndReputablePolicyState = 1`,
`SecurityServicesRunning = 2`) blocks the compiled extension:

```
OSError: [WinError 4551] An Application Control policy has blocked this file.
Error loading "...\.venv\Lib\site-packages\torch\lib\torch_python.dll"
```

This is a machine security policy, not a dependency problem. It was **not**
disabled or bypassed. The ML stack was therefore set up in an isolated WSL venv
(`~/sxvenv`, CPU wheels from `download.pytorch.org/whl/cpu`); the Windows venv is
still the environment for the API, tests and tooling, and it now probes torch by
actually importing it, so the API reports the real reason instead of claiming
torch works.

## 2. Model loading and inference (newly executed)

`Models/lstm_world_model_v3_gpu_run2/best_model.pt` loaded through
`sentinelx.inference.world_model.load_world_model` (strict `load_state_dict`):

- parameters 200,529; sequence length 10; 209 features; dropout 0.2; load 1.16 s
- contract checks all true: checkpoint names == `sentinelx_model_features_v3.json`
  == preprocessor feature order (209 each); scaler `n_features_in_ = 209`
- test arrays: `X (31406, 10, 209)`, `y (31406, 209)`, metadata 31,406 rows
- 2 replay segments, 1 segment break, 0 non-consecutive targets inside a segment
- first 1,024 test sequences: output `(1024, 209)`, all finite (−1.1886 … 1.5289),
  0.12 s on CPU
- MAE 0.2894 vs persistence 0.3175 on that subset (8.85 % better) — a subset, not
  a replacement for the recorded full-test 0.3206

## 3. Pipeline and evaluation reproduction

All scripts ran on CPU in WSL with `SENTINELX_OUTPUT_DIR` pointing at
`var/scratch/out/...`; **no existing artifact under `Models/` was written to**.

| Script | Result | Comparison with stored evidence |
|---|---|---|
| 22 test evaluation | exit 0 | `feature_wise_errors.csv` identical columns/rows, max numeric diff 5.0e-4 (percent column rounding), other columns 1.2e-7; JSON differs only in device/path/seconds |
| 23 validation anomalies | exit 0 | `validation_anomaly_scores.csv` and `anomaly_score_distribution.csv` **bit-identical**; summary differs only in `evaluation_seconds` |
| 24 test anomalies | exit 0 | scores and distribution **bit-identical**; frozen threshold 1.88139677 reused, not recalibrated |
| 46 multi-step (1/2/5/10/30 s) | exit 0 | `multi_step_metrics.csv` **bit-identical**; report text now matches the stored report except checkpoint path and runtime |
| 29 historical replay | exit 0 | `test_replay.csv` **identical**; `replay_arrays.npz` arrays equal |
| 28 triage engine | exit 0 | `test_triage.csv`, `validation_triage.csv` **identical** |
| 39 SHAP v2 | exit 0 | all CSVs **identical**, `shap_values.npz` arrays equal, `summary.json` equal |
| 40 SHAP v3 | exit 0 | all CSVs **identical**, `shap_values.npz` arrays equal, `summary.json` equal |

The float-level differences in script 22 are consistent with a CUDA (float32
batched) run versus a CPU run; the digit-identical outputs everywhere else show
the pipeline is reproducible.

Data generation itself was verified earlier in this branch: regenerating the V3
sequence arrays from the preprocessed partitions recreated X and y bit-for-bit
(max abs diff 0.0), with 197,389 / 50,870 / 31,406 sequences and zero
cross-segment windows.

## 4. SHAP and ATT&CK verification

- SHAP explains the V3 checkpoint (epoch 11), 209 inputs, 10-step sequences,
  32 benign / 32 bot explanations, 100 nsamples, GradientExplainer.
- Re-running both SHAP scripts reproduced the stored `.npz` values exactly.
- ATT&CK mapping artifact: 17 labels, audit `passed`, statuses separate
  `UNMAPPED` and `UNMAPPED_REQUIRES_PROTOCOL_EVIDENCE` from mapped techniques;
  `Bot` is deliberately *not* mapped ("insufficient evidence"), so the API
  returns an empty MITRE list for a Bot event instead of inventing a technique.

## 5. Backend

- `pytest backend/tests` → **60 passed** (was 57; 3 regression tests added).
- 37 routes; fresh server on `127.0.0.1:8014` served every checked endpoint 200
  with real bodies (`/api/health`, `/api/dashboard`, `/api/datasets`,
  `/api/replay/meta`, `/api/replay/state`, `/api/predictions/summary`,
  `/api/explainability`, `/api/events`, `/api/timeline`, `/api/models/...`).
- Defects found and fixed while verifying (see §7).

## 6. Frontend

- `npm run typecheck` → 0; `npm run build` → 0 (739 kB JS, 22.6 kB CSS).
- Opened in the browser (served by the API at `http://127.0.0.1:8014`):
  dashboard, network playback, predictions, explainability, threat triage,
  model management, dataset management, timeline.
- Console: no errors, no warnings. Network: all XHR 200.
- Dashboard shows recorded values (31,406 states, 11,189 benign-labelled,
  20,217 attack-labelled, 1 review candidate, 1 playback alert, MAE 0.3206,
  2 segments, 10/10 dataset artifacts).
- Playback verified live: 10× play advanced 1 → 113, Fast Forward moved
  200 → 230, the timeline slider jumped to step 16,208, the persisted alert fired
  (score 1.9578 > threshold 1.8814), the segment tag switched at the 581/582
  boundary, and the residual banner now shows 1.9578 ("Review Required").
- Deep links and refreshes (`/replay`, `/threats`) now load the SPA instead of
  returning 404.

## 7. Defects fixed in this session

| Area | Defect | Fix |
|---|---|---|
| 7 pipeline/diagnostic scripts | hard-coded `/mnt/f/...` or `F:\...` roots | `Path(__file__).resolve().parents[2]` resolution |
| 10 evidence scripts | always wrote into `Models/…` | optional `SENTINELX_OUTPUT_DIR`, default unchanged |
| script 46 | report text duplicated a line and lost two methodology lines | restored with the recorded origin count |
| `backend/app/services/inference.py`, `system.py` | `find_spec` reported torch as available although it cannot import | real import probe, cached, error surfaced in `reasons` |
| `backend/app/services/playback.py` | per-state residual always `null` for the recorded table (`Prediction MAE (model space)`) | accept the recorded column name |
| `backend/app/services/events.py` | timeline phase `observations` counted every earlier row with the same label | count the contiguous run |
| `backend/app/services/predictions.py` | metric rendered `9.99%%` | display without the duplicate unit |
| `backend/app/main.py` | deep links / refresh on SPA routes returned 404 | SPA fallback for non-API, suffix-less paths |

Regression tests added: torch-probe failure, suffixed replay residual column,
SPA deep links + API/asset 404 behaviour, and per-phase observation counts.

## 8. Previously established results (unchanged)

Recorded test metrics (LSTM MAE 0.3206 vs persistence 0.3562, Huber 0.1207,
threshold 1.88139677 from the benign validation 99th percentile), the SHAP
evidence, the multi-step table and the replay table are all still the original
artifacts; nothing in `Datasets/` or `Models/` was rewritten.

## 9. Remaining blockers

1. **Windows torch** cannot import because of the Application Control policy
   (WinError 4551). ML runs use WSL; the API reports `torch_available: false`
   with that exact reason.
2. **CUDA is unusable**: driver 457.49 exposes CUDA 11.1, current PyTorch CUDA
   wheels need 525+. Training/inference here is CPU-only (the WSL VM also has
   3 GB RAM and no GPU passthrough).
3. `pip install -r requirements.txt` on this Windows machine installs torch
   successfully but it will remain unimportable while Smart App Control is on;
   disabling that policy is a machine-wide security change and was not done.
4. `tests/test_v3_edge_cases.py` and `tests/test_v3_integration.py` remain manual
   scripts (excluded from collection) as documented in `conftest.py`.
