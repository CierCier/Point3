Pathfinding using Orbital Stereo Images

A Modular Research Pipeline for Planetary Terrain Analysis and Path Planning

1. Abstract

Narva P3 is an offline, batch-oriented research pipeline designed for high-resolution planetary terrain analysis. Unlike traditional monolithic geospatial suites or heavy workflow engines, Narva P3 utilizes a "thin" CLI control plane that acts as a command router for independent package modules. This architecture minimizes the operational overhead of long-lived daemons or complex schedulers, allowing researchers to manage high-volume HiRISE data through transparent, deterministic transformations.

The system facilitates a complete end-to-end data lifecycle: from the ingestion of raw HiRISE products (JP2/LBL) and manifest registration to the generation of interactive 3D path visualizations. Strategically, the pipeline follows an "artifact-centric" philosophy, where stages are loosely coupled by durable files on disk (CSV, JSON, .npy, and PNG). This structure ensures that every phase—from dataset curation to stereo-to-planning—is independently testable and inspectable. By treating these artifacts as the primary interface, Narva P3 eliminates the risks of "hidden state," providing a robust foundation for iterative planetary exploration research. This modularity was specifically engineered to address the inherent friction in transforming raw, unrectified planetary imagery into actionable navigation products.

2. Problem Statement

Transforming raw, unrectified planetary imagery into navigable terrain maps for autonomous research presents significant technical friction. HiRISE data, while detail-rich, typically arrives as unscaled JP2 imagery accompanied by complex label text. There is a critical gap between these raw inputs and the "actionable navigation cost maps" required for autonomous pathfinding. Historically, the lack of a standardized, testable workflow for HiRISE data has hampered research velocity, as researchers often struggle with "hidden state" in opaque, monolithic systems.

To eliminate these risks, Narva P3 formalizes the data transformation process through a series of discrete, verifiable stages. A core component of this operational transparency is the manifest-driven path resolution logic; by deriving the repo_root from the manifest's parent directory, the CLI manages complex pathing requirements without the need for an external database. This approach bridges the gap between raw planetary products and validated research artifacts, allowing for rapid iteration on navigation heuristics and terrain modeling. These operational challenges necessitated a system built around clear, strategic architectural objectives.

3. System Objectives

A "research-first" architecture prioritizes technical transparency and iteration speed over the high-concurrency requirements of production API servers. Narva P3 is governed by three primary strategic objectives:

1. Stage-Based Uncertainty Reduction: Each stage of the pipeline is designed to narrow the scope of data through validation. Ingestion converts raw labels into a validated index; preprocessing filters missing image products; and stereo preparation reduces raw geospatial products to shared overlap crops. This ensures downstream modules operate only on high-quality, verified inputs.
2. Human Inspectability: To facilitate rapid debugging, the system treats human-readable previews as first-class citizens. Nearly every dense numerical output (.npy) is paired with a corresponding .png preview or a summary .json file, allowing researchers to visually verify the integrity of the data at every module boundary.
3. Modular Velocity: The architecture prioritizes "simple baselines" over "physically exact models." By using relative inverse disparity as a proxy for terrain shape, the system enables immediate research on pathfinding and visualization logic without waiting for the implementation of geodetically rigorous camera-model rectification.

These high-level objectives are realized through a multi-disciplinary set of algorithms and geospatial logic.

4. Algorithmic Description and Methodology

Narva P3 integrates computer vision, geospatial analysis, and grid-based search to transform 2D imagery into 3D navigation routes.

* Stereo Baseline (SGBM): The pipeline utilizes OpenCV’s StereoSGBM (Semi-Global Block Matching) to estimate disparity.
  * Precision Handling: Images are contrast-stretched to 8-bit grayscale. Because OpenCV returns fixed-point disparity scaled by 16, the system explicitly converts these values to float units before downstream analysis.
  * Validity Constraint: Disparity is considered valid only when it is greater than the minDisparity threshold, ensuring that noise is excluded from the terrain model.
* Terrain-Lite Derivatives: This module derives navigation-friendly products from relative inverse disparity.
  * Heuristic Slope: "Slope" is calculated as the gradient magnitude of the relative depth field in physical pixel units. This is a navigation heuristic rather than a geodetic measurement.
  * Morphological Refinement: To ensure connectivity for pathfinding, the system performs morphological closing on the valid mask to fill small holes and smooth artifacts.
* Path Planning (A*): Route planning is executed on an 8-connected grid using a Euclidean distance heuristic.
  * Bridge-Aware Model: The planner can traverse small gaps in data coverage by applying an Euclidean distance transform to the invalid mask.
  * Bridge Penalty Logic: To discourage deep incursions into invalid regions, the planner applies a quadratic cost penalty (distance^2) to cells within the allowed bridge_gap_distance, ensuring paths favor valid data whenever possible.

These algorithms are executed within a structured data flow that ensures deterministic results.

5. Data Flow and Execution Graph

The Narva P3 lifecycle is organized into two primary runtime branches, managed by the CLI as a command router.

* Branch A: Dataset Curation (Building a Cleaned Inventory)
  * Input Stage: Raw data is registered via data/manifest.json. The ingest command maps raw label text to a machine-readable CSV, resolving the repo_root from the manifest's location.
  * Intermediate Processing: preprocess normalizes the index (e.g., standardizing class names like "dark dune" to "dark_dune") and filters missing files.
  * Output Synthesis: prepare performs deterministic class-stratified splitting to create train/val/test datasets for machine learning applications.
* Branch B: Stereo-to-Planning (Generating Terrain and Routes)
  * Stereo Selection and Preparation: The system selects candidates based on convergence angles and geographic overlap. For official pairs, the stereo-prepare-official module performs a critical geospatial validation, ensuring that left/right rasters share a matching CRS and have pixel resolutions that align within a 1e-6 tolerance.
  * Orchestration: The scripts/preprocess_official_terrain.py acts as a shell-style Python orchestrator, automating the transition from stereo-select to terrain-lite.
  * Terrain and Path Synthesis: Disparity is converted to relative depth and slope. The plan-astar stage then generates navigation paths, while view-terrain provides a 3D interactive render.

This abstract data flow is concretized through the generation of durable artifacts that serve as module interfaces.

6. Output Artifact Snippets and Validation

The "artifact-centric" model ensures that every stage is testable at the file boundary. A critical architectural distinction exists here: the Planner is strict, utilizing explicit traversability rules and cost penalties, whereas the Viewer is permissive, using blurred masks to fill invalid gaps for a continuous, aesthetically coherent 3D surface.

Artifact Type	Primary Role	Contents/Examples
CSV	Tabular Metadata	Dataset indices, split manifests, stereo candidate lists.
JSON	Nested Metadata	Stage summaries, per-pair preparation stats, path coordinates.
NumPy (.npy)	Dense Numeric Arrays	Disparity fields, relative depth, slope, cost-maps.
PNG	Previews & Masks	Prepared texture crops (for viz), masked inputs (for disparity), valid masks.

The system uses these artifacts for local validation; for example, the planner checks the terrain summary JSON and the morphologically closed mask PNG before execution to ensure the terrain is suitable for a grid-search.

7. Conclusion and Technical Roadmap

Narva P3 provides a robust, modular baseline for planetary research, successfully bridging the gap between raw satellite products and interactive navigation analysis. By prioritizing a "stage-driven" architecture and artifact-based interfaces, the system remains highly testable and extensible.

Robustness vs. Limitations The system is highly effective for rapid iteration, but its current reliance on "relative depth" and "proxy pairs" serves as a functional placeholder. While the "Terrain-Lite" products provide an immediate surface for navigation, they lack the geodetic rigor of a full Digital Elevation Model (DEM) and do not yet account for ortho-rectification seams.

Technical Roadmap The architectural plan includes specific transition points for future high-fidelity research:

* Metric Depth & Rectification: Implementation of stereo/rectify.py to move from relative shape to physically accurate metric depth via camera-model-based rectification.
* Agent Simulation: Development of the agents/ namespace to support pursuit/evade loops and motion policies within the generated cost maps.
* Cross-Body Expansion: Extending the ingestion and product-fetching modules to support the Moon via LROC (Lunar Reconnaissance Orbiter Camera) data.

This modular foundation ensures that as physically exact models are integrated, the core pipeline, CLI control plane, and visualization tools remain stable and ready for the next generation of planetary exploration.

