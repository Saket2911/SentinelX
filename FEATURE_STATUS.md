# SentinelX — Feature Status

Legend: **Implemented** = works end-to-end with the artifacts present ·
**Conditional** = implemented, requires an artifact/credential not in this
checkout · **Planned** = not implemented and not claimed.

## Application

| Feature | Status | Notes |
| --- | --- | --- |
| SOC dashboard | Implemented | Posture, metrics, residual activity, model health, dataset readiness, recent candidates, limits |
| Network monitoring | Implemented | State-plane metrics, protocol/port panel and activity series from the local captures and state artifacts |
| Network state playback | Implemented | Play/pause, 1x-10x speed with fast forward, first/previous/next/last, timeline slider, step and timestamp, per-state contributors and full 209-feature table; `replay_arrays.npz` + `sentinelx_test_X_seq10_v3.npy` present locally (git-ignored), verified via `/api/replay/*` |
| Feature explorer | Implemented | Feature picker, actual vs predicted, signed/absolute residuals, largest errors, contributor ranking; replay arrays present locally (git-ignored) |
| Predictive intelligence | Implemented | Recorded metrics, multi-step table, calibration; actual-vs-predicted needs the replay table |
| Threat triage | Implemented | Threshold candidates from the replay/triage CSV, which is present locally; the frozen-threshold recall caveat is still shown |
| Analyst workflow | Implemented | Status, assignee, notes, append-only history in SQLite |
| Attack timeline | Implemented | Label phases and 5-min residual buckets from the replay table, which is present locally (git-ignored) |
| Explainability centre | Implemented | Method/global/temporal from the SHAP summary + CSVs, local view from `shap_values.npz`; `/api/explainability` reports available with the artifacts present |
| Research workflow coverage | Implemented | Overview→SOC Dashboard, Historical Replay→Network State Playback, Threat Triage→Threat Triage, Feature Explorer→Feature Explorer, SHAP→Explainability, Model & Dataset→Models/Datasets |
| Model management | Implemented | Registry, integrity checks, comparison, guarded activation; activation requires a checkpoint |
| Dataset management | Implemented | Artifact checklist, label coverage, upload + validation against the feature contract |
| Reports | Implemented | Markdown + JSON generation, preview, download |
| Settings | Implemented | Preferences, threshold provenance, deployment health, capability matrix |
| API documentation | Implemented | `/api/docs` (OpenAPI) |
| Write access control | Implemented | Optional `X-API-Key` via `SENTINELX_API_KEY` |

## Machine learning

| Feature | Status | Notes |
| --- | --- | --- |
| LSTM world model (V3) | Implemented | Unchanged architecture; 209/128/1/0.2, sequence 10 |
| V3 sequence generation | Implemented | `scripts/pipeline/68_generate_lstm_sequences_v3.py` rebuilds all six `*_seq10_v3.npy` arrays and the three metadata CSVs; verified bit-for-bit against the existing artifacts |
| One-step forecasting | Conditional | Needs checkpoint + preprocessing artifacts at runtime |
| Recursive multi-step evaluation | Implemented | `forecast_metrics.multi_step_*`, plus recorded report parsing |
| Persistence baseline | Implemented | NumPy baseline + recorded numbers surfaced in the UI |
| Residual anomaly scoring | Implemented | Mean absolute residual, benign p99 calibration, priority bands |
| Detection operating point | Implemented (descriptive) | Confusion matrix helper; UI shows the poor recall explicitly |
| SHAP explanations | Conditional | Recorded summaries parsed; tables/npz needed for charts/local view |
| Controlled experiments | Implemented | Variants, LR schedule, clipping, early stopping, guardrails, CLI |
| Promotion guardrail | Implemented | Validation-only, margin-based, blocks test-partition use |
| Live telemetry | **Planned** | No packet capture, no Zeek, no claim of real-time monitoring |
| Streaming inference | Implemented (library) | `SentinelXStreamingPredictor` on pre-aggregated states; not exposed as a UI feed |

## Quality and testing

| Item | Status | Notes |
| --- | --- | --- |
| Backend tests | Implemented | 24 pytest tests: contracts, availability semantics, workflow, reports, guards |
| Metrics tests | Implemented | 21 tests for forecast metrics and promotion guardrails |
| Existing tests | Preserved | Streaming (unit) and SHAP helper tests still pass; V3 end-to-end scripts need local artifacts |
| Frontend type-check + build | Implemented | `npm run build` succeeds |
| Structured logging | Implemented | Request log with method/path/status/duration |
| Error handling | Implemented | Typed handlers for artifact, not-found, validation and inference failures |
| Documentation | Implemented | README, audit, verification report, this checklist |

## Known incomplete items

1. Live/PCAP/Zeek ingestion — planned only.
2. Row-level UI pages need research CSVs that are git-ignored; every such page
   shows the exact missing paths.
3. Local SHAP view needs `shap_values.npz`.
4. Model activation and prediction endpoints need `best_model.pt` + frozen
   preprocessing artifacts.
5. No new performance numbers are claimed: the experiment harness is ready but
   was not run here (no dataset arrays, no GPU).
