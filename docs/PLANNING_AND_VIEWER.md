# Planning And Viewer

## Overview

After terrain-lite creates a cost map and valid mask, Narva P3 uses A* to plan routes and a custom interactive viewer to inspect terrain and paths.

This part of the system has two layers:

1. planning logic in `src/narva_p3/planning/astar.py`,
2. rendering and interaction logic in `src/narva_p3/viz/terrain_viewer.py`.

## 1. Planner inputs and outputs

Command:

- `narva plan-astar`

Primary input:

- terrain summary JSON from `terrain-lite`

From that summary, the planner loads:

- `cost_npy`
- `valid_mask_png`

Outputs:

- `path.npy`
- `path.json`
- `path_preview.png`
- `summary.json`

## 2. Traversability model

### Base valid mask

The terrain summary provides a binary mask image. Planner logic converts it into:

```python
valid = valid_mask_image > 0
```

### Bridge-aware traversable mask

The planner can expand the traversable region into nearby invalid gaps.

Function:

```python
build_traversable_mask(valid_mask, bridge_gap_distance)
```

Algorithm:

1. invert the valid mask into an invalid mask,
2. compute an Euclidean distance transform over invalid space,
3. declare cells traversable if they are either originally valid or within `bridge_gap_distance` of valid terrain.

Pseudocode:

```python
invalid = ~valid
gap_distance = distance_transform(invalid)
traversable = valid or (gap_distance <= bridge_gap_distance)
```

### Principle of bridging

This lets the planner cross small holes or cracks in data coverage without opening the entire invalid region.

It is not obstacle reasoning in a robotics sense. It is a continuity heuristic for sparse terrain products.

## 3. Start/goal snapping

If `snap_to_valid` is enabled, start and goal are snapped to the nearest traversable cell.

Function:

```python
_nearest_traversable(point, traversable_mask, max_distance=None)
```

Behavior:

- if the point is already traversable, keep it,
- otherwise find the nearest traversable cell by squared Euclidean distance,
- optionally reject the snap if it exceeds `max_snap_distance`.

This is how the planner handles user-specified points that land on invalid terrain.

## 4. A* search model

### Neighbor topology

The planner uses an 8-connected grid.

Neighbors:

- orthogonal moves cost `1.0`,
- diagonal moves cost `1.41421356237`.

### Heuristic

The A* heuristic is Euclidean distance:

```python
def _heuristic(a, b):
    return hypot(a.row - b.row, a.col - b.col)
```

### Step cost

The accumulated move cost is:

```python
tentative_g = current_g + step_length * (1.0 + neighbor_cost)
```

Interpretation:

- every step has base travel effort `1.0`,
- terrain adds a multiplicative penalty via `neighbor_cost`,
- diagonals naturally cost more than axial steps.

## 5. Bridge penalty model

Cell cost function:

```python
if valid_mask[point] or bridge_gap_distance <= 0:
    return base_cost

gap_ratio = gap_distance[point] / bridge_gap_distance
return base_cost + bridge_cost * (0.5 + gap_ratio * gap_ratio)
```

### Meaning

- valid cells pay only their terrain cost,
- bridged cells pay extra,
- deeper incursions into invalid space become increasingly expensive,
- the quadratic term discourages using the center of large gaps.

This is the core planning principle in Narva P3 today.

## 6. Planner output artifacts

### `path.npy`

- raw NumPy array of path grid coordinates.

### `path.json`

Structure:

```json
{
  "points": [[r, c], [r, c]],
  "start": [r, c],
  "goal": [r, c]
}
```

### `path_preview.png`

Render rules:

- base image is a Cividis colormap over cost,
- invalid cells are painted black,
- path points are yellow,
- start is green,
- goal is red.

### `summary.json`

Contains:

- original start/goal,
- resolved start/goal,
- bridge parameters,
- visited node count,
- path point count,
- path length,
- path cost,
- output artifact paths.

## 7. Planner pseudocode

```python
terrain = load_summary(terrain_summary_json)
cost = np.load(terrain["cost_npy"])
valid = read_mask(terrain["valid_mask_png"]) > 0
traversable, gap_distance = build_traversable_mask(valid, bridge_gap_distance)

start = snap_if_needed(start)
goal = snap_if_needed(goal)

open_heap.push(start)
g_score[start] = 0

while open_heap:
    current = pop_lowest_f_score()
    if current == goal:
        return reconstruct_path()

    for neighbor in eight_connected_neighbors(current):
        if not traversable[neighbor]:
            continue
        move_cost = step_length * (1 + cell_cost(neighbor))
        relax_edge_if_better()
```

## 8. Viewer purpose

Command:

- `narva view-terrain`

The viewer is not a static plotting function. It is an interactive pseudo-3D terrain inspection tool that can:

- render a sampled height field,
- show grayscale texture or cost-coloring,
- overlay a path,
- let the user pick start and goal points interactively,
- invoke the planner from inside the viewer.

## 9. Viewer data preparation

Primary function:

```python
load_terrain_render_data(terrain_summary_json, path_json=None, sample_step=4, height_scale=10.0)
```

### Loaded sources

- `depth.npy`
- `cost.npy`
- `valid_mask.png`
- texture path resolved from pair metadata JSON

### Texture lookup rule

The viewer tries `prepared_left_texture_path` first, then falls back to `prepared_left_path`.

### Continuous height-map generation

The viewer does not render raw sparse depth directly. It smooths and fills missing regions.

Algorithm:

1. normalize valid depth to `[0, 1]`,
2. blur both mask and normalized depth,
3. fill invalid zones by dividing blurred depth by blurred mask,
4. blend valid cells with filled invalid estimates,
5. smooth again.

Pseudocode:

```python
norm[valid] = normalize(depth[valid])
blurred_mask = gaussian_blur(valid)
blurred_norm = gaussian_blur(norm)
filled = blurred_norm / (blurred_mask + 1e-6)
terrain = where(valid, norm, filled)
terrain = gaussian_blur(terrain)
```

### Why this exists

The terrain viewer needs a continuous surface to look coherent. The planner, by contrast, uses the explicit valid/bridge logic.

## 10. Resolution reduction and scaling

Viewer preparation reduces the full terrain to a render grid:

- `grid_h = max(32, full_h // sample_step)`
- `grid_w = max(32, full_w // sample_step)`

Texture is then upsampled to `grid * 4` for smoother appearance.

Height values are finally scaled by `height_scale`.

## 11. Path overlay in viewer

If a `path.json` is provided:

1. path points are mapped from full-resolution terrain coordinates to viewer grid coordinates,
2. a binary `path_mask` is created,
3. the renderer highlights nearby path cells in cyan.

## 12. Rendering engine

The viewer combines:

- `pygame` for windowing and input,
- `moderngl` for presenting the final frame as a textured fullscreen quad,
- `numba` for the terrain-column renderer.

The heavy render loop is `_render_voxel_space_numba(...)`.

### Rendering idea

The renderer performs a column-wise forward sampling over the height map, projecting terrain heights onto the screen using a pseudo-voxel-space method.

This is not a triangle mesh renderer. It is a custom height-field projection approach.

## 13. Picking and interactive path planning

The viewer supports a path-selection mode toggled with `P`.

Workflow:

1. user clicks once to set start,
2. user clicks again to set goal,
3. screen-space click is projected into terrain space with `_pick_terrain`,
4. point is snapped to a nearby valid preview cell,
5. preview-grid coordinate is converted back to full-resolution terrain coordinates,
6. `plan_astar_on_terrain(...)` is called,
7. returned path is loaded and overlaid immediately.

This creates a full inspect-plan-inspect loop inside the viewer.

## 14. Viewer controls

Implemented controls:

- `Esc`: quit
- `Tab`: toggle between texture view and cost-map view
- `R`: resume auto orbit
- `P`: toggle interactive path-selection mode
- mouse wheel: zoom
- middle mouse or `Alt + left mouse`: orbit/pan interaction
- `Shift` while panning: lateral target translation

## 15. Shared principle between planner and viewer

The planner is strict about traversability and explicit cost.

The viewer is permissive about surface continuity and aesthetics.

That distinction is intentional:

- planning should avoid being fooled by filled-in display geometry,
- visualization should avoid looking fragmented because of sparse invalid regions.

## Practical summary

The planning and viewer subsystem turns terrain-lite outputs into two complementary products:

- a quantitative route computed over explicit traversability rules,
- an interactive visual scene for human inspection and ad hoc replanning.
