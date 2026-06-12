# Stereo Terrain Mapping + Pathfinding Project Plan

## 1) Project Goal
Build an end-to-end pipeline that:
- takes stereo satellite imagery of Mars/Moon terrain,
- reconstructs 3D terrain maps (DEM/mesh),
- generates navigable map representations,
- runs pathfinding/nextbot-like agents on that terrain,
- tracks progress and decisions in this document.

---

## 2) Scope
### In Scope
- Stereo image preprocessing and calibration workflow.
- 3D reconstruction from stereo pairs.
- Terrain products: point cloud, DEM, mesh, slope/cost maps.
- Pathfinding on terrain graphs/grids.
- Agent simulation (nextbot-style behavior) over terrain.
- Reproducible experiments with metrics.

### Out of Scope (for initial bootstrap)
- Real-time planetary-scale rendering.
- Full rover-grade autonomy stack.
- Production cloud deployment.

---

## 3) Success Criteria
- Reconstruct valid 3D terrain from at least one Mars dataset and one Moon dataset.
- Export a navigation-ready cost map with slope and obstacle constraints.
- Run at least 3 pathfinding methods and compare results.
- Simulate at least one pursuing/chasing nextbot-like scenario on generated terrain.
- Maintain this file as a live tracker with dated updates.

---

## 4) Proposed Tech Stack (Initial)
- Language: Python 3.11+
- Core libs: `numpy`, `scipy`, `opencv-python`, `rasterio`, `pyproj`, `networkx`
- 3D/point cloud: `open3d` (or `pcl` later if needed)
- Visualization: `matplotlib`, `plotly` (optional), `pyvista` (optional)
- Testing: `pytest`
- Packaging/env: `uv` or `poetry` (decide in Phase 0)

---

## 5) Data Plan
Potential sources (to finalize in Phase 1):
- Mars: HiRISE / CTX stereo products.
- Moon: LROC NAC/WAC stereo products.
- Reference: NASA HiRISE Dataset (DOI: https://doi.org/10.5281/zenodo.2538136)
- Current focus: HiRISE (Mars) only; Moon dataset deferred.

Dataset checklist:
- [ ] Source URL recorded.
- [ ] License/usage confirmed.
- [ ] Sensor metadata available.
- [ ] Ground truth/reference elevation (if available).
- [ ] Small sample subset prepared for quick iteration.

---

## 6) Work Breakdown Structure (WBS)

## Phase 0 - Bootstrap & Repo Setup
Status: `IN_PROGRESS`

Tasks:
- [ ] Initialize repo structure.
- [ ] Choose environment manager (`uv` recommended).
- [ ] Add base `README.md` and `requirements`/`pyproject`.
- [ ] Add lint/test tooling.
- [ ] Add initial CI workflow (test + lint).

Deliverables:
- [ ] Runnable local environment.
- [ ] Standardized project layout.

Acceptance:
- [ ] `pytest` runs.
- [ ] Lint passes.

---

## Phase 1 - Data Acquisition & Preprocessing
Status: `IN_PROGRESS`

Tasks:
- [ ] Select initial Mars + Moon stereo datasets.
- [ ] Build ingestion script (`src/data/ingest.py`).
- [ ] Normalize image formats and metadata.
- [ ] Camera model parsing/calibration loader.
- [ ] Tile/crop pipeline for manageable processing units.

Deliverables:
- [ ] Versioned raw/processed data manifest.
- [ ] Reproducible preprocessing command.

Acceptance:
- [ ] Can load stereo pair + metadata with one command.

---

## Phase 2 - Stereo Reconstruction -> 3D Terrain
Status: `TODO`

Tasks:
- [ ] Stereo rectification.
- [ ] Disparity estimation (start with SGBM baseline).
- [ ] Disparity filtering/post-processing.
- [ ] Depth conversion + point cloud generation.
- [ ] DEM generation from point cloud.
- [ ] Mesh generation (optional in v1, required before v2).

Deliverables:
- [ ] Point cloud output (`.ply`).
- [ ] DEM raster output (`.tif`/`.npy`).
- [ ] Quality report (coverage, noise, invalid ratio).

Acceptance:
- [ ] Terrain visually coherent.
- [ ] Quantitative metrics recorded for at least 1 dataset.

---

## Phase 3 - Traversability & Map Representation
Status: `TODO`

Tasks:
- [ ] Compute slope, roughness, elevation variance maps.
- [ ] Define terrain cost function:
  - elevation penalty
  - slope penalty
  - obstacle mask penalty
- [ ] Build graph/grid representation.
- [ ] Export nav-ready map artifact.

Deliverables:
- [ ] Cost map + obstacle map.
- [ ] Graph/grid serialization for planners.

Acceptance:
- [ ] Known safe path and known blocked path both behave correctly.

---

## Phase 4 - Pathfinding Algorithms
Status: `TODO`

Tasks:
- [ ] Implement A* baseline.
- [ ] Implement Dijkstra baseline.
- [ ] Implement one advanced planner (Theta*, D* Lite, or Hybrid A*).
- [ ] Benchmark planners on same scenarios.
- [ ] Add visualization of explored nodes + final path.

Deliverables:
- [ ] Planner module with unified interface.
- [ ] Benchmark table (runtime, path length, energy/cost).

Acceptance:
- [ ] Reproducible planner comparison from CLI.

---

## Phase 5 - Nextbot-style Agent Simulation
Status: `TODO`

Tasks:
- [ ] Define agent state model (position, heading, speed).
- [ ] Implement pursue/evade behavior loop.
- [ ] Couple planner output to agent controller.
- [ ] Add dynamic replanning trigger conditions.
- [ ] Simulate multi-agent scenario (optional stretch).

Deliverables:
- [ ] Agent simulation demo script.
- [ ] Recorded scenario results.

Acceptance:
- [ ] Agent successfully navigates terrain to target under constraints.

---

## Phase 6 - Evaluation, Documentation, and Demo
Status: `TODO`

Tasks:
- [ ] Consolidate metrics across datasets.
- [ ] Error analysis and failure case catalog.
- [ ] Prepare final architecture diagram.
- [ ] Create demo notebook or CLI workflow.
- [ ] Write final report.

Deliverables:
- [ ] Reproducible demo.
- [ ] Final write-up and known limitations.

Acceptance:
- [ ] New contributor can run end-to-end with docs only.

---

## 7) Suggested Repository Layout
```text
.
├─ plan.md
├─ README.md
├─ pyproject.toml
├─ data/
│  ├─ raw/
│  ├─ interim/
│  └─ processed/
├─ src/
│  ├─ data/
│  ├─ stereo/
│  ├─ terrain/
│  ├─ planning/
│  ├─ agents/
│  └─ viz/
├─ notebooks/
├─ tests/
└─ scripts/
```

---

## 8) Milestones
- M1: Repo + env + sample data loader complete.
- M2: Stereo-to-DEM pipeline working on 1 dataset.
- M3: Traversability map + A* path demo complete.
- M4: Multi-planner benchmark complete.
- M5: Nextbot-style pursuit demo complete.
- M6: Final report + reproducibility pass complete.

---

## 9) Risks & Mitigations
- Risk: Incomplete camera metadata.
  - Mitigation: Start with datasets with known stereo geometry; document assumptions.
- Risk: Noisy disparity on low-texture terrain.
  - Mitigation: Multi-scale filtering + confidence masks.
- Risk: Performance bottlenecks on large rasters.
  - Mitigation: Tile processing + cached intermediates.
- Risk: Planner unrealistic on steep/unsafe terrain.
  - Mitigation: Strong traversability model with hard constraints.

---

## 10) Progress Tracker
Use this section as the live tracker.

### Current Phase
- Active phase: `Phase 2 - Stereo Reconstruction -> 3D Terrain`
- Overall completion: `45%`

### Task Board
| ID | Task | Owner | Status | Start | Due | Notes |
|---|---|---|---|---|---|---|
| P0-1 | Create repo structure | Codex | DONE | 2026-02-25 | - | Initial folders and starter modules added. |
| P0-2 | Setup Python env/tooling | Codex | IN_PROGRESS | 2026-02-25 | - | `pyproject.toml` + bootstrap script added; local deps not installed yet. |
| P0-3 | Add CI + tests skeleton | Codex | DONE | 2026-02-25 | - | GitHub Actions CI and initial CLI test added. |
| P1-1 | Add first Mars dataset to manifest | Codex | DONE | 2026-02-25 | - | HiRISE map-proj-v3 added with DOI and local paths. |
| P1-2 | Implement HiRISE ingestion parser | Codex | DONE | 2026-02-25 | - | `narva ingest-hirise` generates `data/interim/hirise_index.csv`. |
| P1-3 | Implement HiRISE preprocessing/normalization | Codex | DONE | 2026-02-25 | - | `narva preprocess-hirise` generates processed manifest + summary JSON. |
| P1-4 | Implement split/prepare pipeline for model-ready data | Codex | DONE | 2026-02-25 | - | `narva prepare-hirise` generates train/val/test CSVs + prepared images. |
| P1-5 | Setup exploration notebooks | Codex | DONE | 2026-02-25 | - | Added dataset overview and split quality notebooks. |
| P2-1 | Build proxy stereo candidate selector | Codex | DONE | 2026-02-25 | - | `narva stereo-select-proxy` writes candidate pairs CSV. |
| P2-2 | Implement SGBM baseline disparity pipeline | Codex | DONE | 2026-02-25 | - | `narva stereo-baseline` writes disparity `.npy`, preview images, and stats. |
| P2-3 | Add stereo baseline evaluation notebook | Codex | DONE | 2026-02-25 | - | `03_stereo_baseline_eval.ipynb` created for pair/disparity analysis. |

Status options: `TODO`, `IN_PROGRESS`, `BLOCKED`, `DONE`

### Weekly Log
| Date | What Changed | Result | Blockers | Next |
|---|---|---|---|---|
| 2026-02-25 | Added stereo proxy pair selection, baseline disparity CLI flow, depth preview helper, tests, and eval notebook. | Phase 2 scaffold is runnable with smoke outputs and summary metrics. | HiRISE pairs are proxy augmentations, not calibrated stereo geometry yet. | Integrate real stereo geometry/camera metadata and rectification stage. |
| 2026-02-25 | Added exploration notebooks for dataset overview and split quality checks. | Notebook workflow now available for iterative data analysis. | None. | Use notebooks to pick stereo subsets for Phase 2 experiments. |
| 2026-02-25 | Added `prepare-hirise` split/export pipeline with deterministic stratified split and summary output. | Smoke run created 120 prepared samples with split manifests and summary stats. | Local `pytest` still unavailable until dependencies are installed. | Start stereo pair selection and baseline reconstruction config for Phase 2. |
| 2026-02-25 | Added preprocessing pipeline for HiRISE index to normalized training manifest and class stats summary. | `data/processed/hirise_manifest.csv` and summary JSON generated (73,031 rows kept). | Local `pytest` still unavailable until dependencies are installed. | Start image transform module (resize/format checks) for model-ready batches. |
| 2026-02-25 | Implemented HiRISE ingestion module + CLI command; generated index CSV from local dataset. | 73,031 records indexed with zero missing images in current extract. | Local `pytest` still unavailable until dependencies are installed. | Install deps and run full test suite; start preprocessing transforms. |
| 2026-02-25 | Scoped active dataset work to HiRISE-only for now. | Manifest now tracks only Mars HiRISE dataset. | Moon coverage deferred by choice. | Continue Phase 1 ingestion/preprocessing using HiRISE. |
| 2026-02-25 | Extracted `downloads/hirise-map-proj-v3.zip` into `data/raw/hirise-map-proj-v3` and updated manifest reference. | Mars dataset is locally available and registered for ingestion checks. | None. | Implement ingestion parser for HiRISE entries. |
| 2026-02-25 | Added project scaffold: `pyproject.toml`, `README.md`, package modules, CLI, manifest, tests, CI, bootstrap script. | Phase 0 partially complete with runnable skeleton. | Local env lacks `pytest` until dependencies are installed. | Run `scripts/bootstrap.sh` to install deps and execute tests. |
| 2026-02-25 | Bootstrapped `plan.md` with phased roadmap and tracker. | Plan baseline ready. | None. | Start Phase 0 tasks. |

### Decision Log
| Date | Decision | Why | Impact |
|---|---|---|---|
| 2026-02-25 | Use `src/` package layout with CLI entrypoint (`narva`). | Keeps modules organized and reproducible via commands/tests. | Faster iteration on stereo, terrain, planner modules. |
| 2026-02-25 | Use phased plan with measurable acceptance criteria. | Keep execution objective and trackable. | Easier progress tracking and handoff. |

---

## 11) Definition of Done (Per Task)
- [ ] Code committed.
- [ ] Tests added/updated.
- [ ] Docs updated.
- [ ] Artifacts reproducible from commands.
- [ ] Tracker tables in this file updated.

---

## 12) Immediate Next Actions
- [ ] Finalize package manager (`uv` recommended).
- [ ] Create repository skeleton from Section 7.
- [ ] Add minimal CLI entrypoint for data ingestion.
- [ ] Build ingestion parser for HiRISE manifest entries.

---

## 13) References
- NASA HiRISE Dataset: https://doi.org/10.5281/zenodo.2538136
