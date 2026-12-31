# How a pair of scissors changed the grasp score

[Next experiment with grip depth](GOLF.md) · [Watch the experiment](https://github.com/yusenthebot/GraspByCode/raw/refs/heads/main/docs/demo/one-score.mp4) · [Readable controller](one_readable.py) · [Compact controller](one.py) · [Standalone search](one_kernel.py)

I first tried maximizing the smaller of the two contact counts.
The robot could lift the scissors, but it sometimes held them by the blade.
In one wrist scan, the blade offered at least 50 points per finger and the handle only 33.
Counting points alone favored the blade.

The missing measurement was how far each contact sat from the center of the observed shape.
I paired **each finger's own distance with its own support** before comparing the two sides.

| Candidate in `handle-8` | Points per finger | Distances in mm | Higher cost |
| --- | --- | --- | ---: |
| Blade | 56, 50 | 49.01, 49.42 | 47.89 |
| Handle | 89, 33 | 34.83, 21.30 | 13.48 |

The old choice pressed on the blade for 2.86 seconds in simulation.
The new choice moved to the handle.
The right side of the film illustrates this separate tool trial while the left shows one continuous 15-object run.

## The 24 bytes

For each feasible candidate, minimize the larger of the two values of `r² / (n + 1)`.
Doubling the distance requires four times the support, measured as `n + 1`, to keep that side's cost constant.
The worse side sets the pair's cost.

```python
s=lambda n,r:min(r*r/~n)
```

Use a two-element **signed integer** NumPy array for `n` and a two-element float array for `r`.
Signed integers obey `~n == -(n+1)` elementwise.
Maximizing the short score therefore gives the same order as minimizing `max(r*r/(n+1))`.
The assignment counts toward the 24 bytes and the line ending does not.

```python
import numpy as np
from sim.one import s

blade = s(np.array([56, 50]), np.array([49.01, 49.42]))
handle = s(np.array([89, 33]), np.array([34.83, 21.30]))
assert handle > blade
```

The [candidate generator](one_readable.py#L317) receives one segmented point cloud in meters.
It centers the search on the horizontal mean weighted by height cubed, samples 45 orientations and splits each strip at finger-sized gaps.
It counts points in a 6 × 20 mm band at each endpoint above 68% of the 98th-percentile height.
The point count estimates support and depends on sampling density, occlusion and viewpoint.
The height-weighted center approximates the distribution of visible material.

The [planner](one_readable.py#L399) checks the top candidates for reach, clearance and a path to the bin.
It uses noisy wrist depth, robot state and a calibrated workcell.
Only the evaluator can match the chosen pixels to object identities.
Neither the 992-byte search nor the 8,717-byte controller needs object names.
These UTF-8 source sizes include the score and exclude dependencies, the simulator, assets and rendering.

## What changed during Heuristic Learning

I tested 12 formulas, then 8 refinements, on the same 48 starting configurations per formula.
The [960 outcomes](results/search.csv) come from offline simulation.
The selected policy stays fixed during execution.

- In the CSV, `l` and `r` are left and right counts, `w` is half the width, `u` and `j` locate the grasp midpoint in rotated coordinates, and `d` is its distance to the center.
  The final Python score instead uses the vectors `n` and `r`.
- A cell is 1 for a clean first placement, 0 for a miss and -1 for any detected blade contact on a tool trial.
  The 48 starts include cases originally named `unseen` that became development data for this search.
- Rule 4 scored 45/48 but got 14/15 in the dynamic scene.
  Rule 13 scored 42/48 and completed the dynamic scene with 15 closures and zero replans.
  It used a short expression and had no blade contacts in 12 tool trials, down from three with rule 2.
  Several alternatives also solved the demo.

## Separate tests

After picking rule 13, I ran [120 single-object trials](results/fresh.csv) with no further edits.

| Trial group | First try | In bin after retries |
| --- | ---: | ---: |
| Six new rigid families with 12 variants each | 71/72 | 71/72 |
| Hinged scissors and a knife, 12 poses each | 23/24 | 23/24 |
| Flexible ribbons and tissues, 12 poses each | 23/24 | 24/24 |
| **Total** | **117/120** | **118/120** |

A triangular frame, scissors and a ribbon missed the first try.
The ribbon recovered.
An earlier distance-normalized controller scored 70/72 first tries and 72/72 final placements on the same rigid set.
The new score gained one first try and lost one final placement.
No finger pressure on a blade was detected in the 24 new tool trials.
That simulation diagnostic cannot establish safe handling on hardware.

## Reproduce the runs

Install the [simulation dependencies](../README.md#run-the-demo) and work from the repo root.
Skip the first two commands if you already ran the demo.
Choose fresh output directories when repeating a run.

```sh
PY=.venv-sim/bin/python
"$PY" -m sim.trials sim.one sim-runs/one film --record
"$PY" -m sim.verify sim-runs/one/film
"$PY" -m sim.trials sim.one sim-runs/tool handle-8 --record
"$PY" -m sim.blade sim-runs/tool/handle-8
"$PY" -m sim.trials sim.one sim-runs/tests fresh --workers 3
```

`film` uses the [15-object launch schedule](reel.py).
`fresh` expands to [120 trials](fresh.py) and accepts individual keys such as `fresh-63`.
`--record` saves state, command and depth data for later checks.
Omit it when only scores are needed.
The [first-try criteria](README.md#what-counts-as-a-first-try) require a lift, sustained bilateral contact, deliberate release and stable placement.

The [demo record](results/one.json) includes hashes for the policy, simulation states and [MP4](../docs/demo/one-score.mp4).
The 140.8-second solve used 140,800 physics steps with 12 launch impulses, no welds and no motion-capture constraints.
The video plays at 4× with graphics added in post.
The public command recreates the simulated motion using the included model.
The higher-detail Blender camera and arm appearance assets stay outside the repository.
Renderer and GPU differences can change depth measurements and subsequent actions.

## Inspect the source

```sh
uv pip install --python .venv-sim/bin/python -r sim/requirements-dev.txt
.venv-sim/bin/python -m sim.build_one
.venv-sim/bin/python -m pytest -q sim
```

The [build](build_one.py) combines the [readable controller](one_readable.py) with the hand-golfed [candidate generator](one_kernel.py) and checks all 8,717 bytes.
For the compact build, edit the search in `one_kernel.py`.
For the readable implementation, edit `candidates` in `one_readable.py`.
[Tests](test_one.py) compare the two searches, exercise the scissors case and check the release hashes.
