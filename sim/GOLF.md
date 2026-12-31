# How deep can the fingers go?

[Watch the demo](https://github.com/yusenthebot/GraspByCode/raw/refs/heads/main/docs/demo/grasp-cost.mp4) · [Opening Python](on_screen.py) · [Readable policy](golf_readable.py#L327) · [Paired results](results/golf.csv)

The [previous score](ONE.md) favored well-supported contacts near the center.
On an impeller in `reserve-47`, the fingers could reach just 6.1 mm below the top.
They closed to a gap of 0.4 mm and lifted nothing.
On the same depth scan, another contact pair offered 16.2 mm of reach.
The fingers closed around 28.35 mm of material and delivered the part on the first try.

That failure suggested one change to try across all shapes.
Give a grip credit for how far the fingers can reach, with a limit on the credit.

## From pixels to a pinch

1. Project the segmented wrist depth points onto 90 axes over a half turn.
   Start at the minimum-area bounding rectangle and visit every other direction.
2. In each of those 45 directions, look for a strip of points between two gaps the jaws could enter.
   Estimate the lowest fingertip height that clears nearby geometry.
3. Score each side by its squared distance from the center divided by its local support count plus one.
   Keep the worse of the two costs.
4. Shortlist the 48 lowest costs, discard nonpositive depths and divide each remaining cost by usable depth.
   Try the lowest result first, breaking ties by the original cost and then search order.

The same [kernel](golf_kernel.py) sees a point cloud for every shape.
Object names, contact forces and simulator poses are unavailable to the search.

```python
q = -min((r*r+j*j)/~n)
d = min(h/2,h-t)
cost = q/d
```

`r` holds both contact positions along the closing axis and `j` is the perpendicular offset.
Both are in millimeters relative to a center weighted by height cubed.
`n` holds signed NumPy point counts, so `~n` is `-(n+1)` and `q` is the larger positive cost.
`h` is the 98th percentile of point heights and `t` is the planned fingertip height, both in meters.
Doubling the available reach halves the cost until the fingers reach half the object's height.
The 6.1 and 16.2 mm measurements above are uncapped reach, `h-t`.

## What the byte counts include

| Size | Scope |
| ---: | --- |
| 20 B | `-min((r*r+j*j)/~n)/d` in ASCII. This combines the two ranking steps and assumes the variables are already computed. |
| 824 B | [Standalone NumPy grasp kernel](golf_kernel.py) including projection, contact search, depth estimation, filtering and ranking. |
| 7.94 KB | [Full simulation policy](golf.py), 7,940 Python source bytes from wrist observations to motor commands, including the kernel logic. |

The actual code keeps `q` and `d` separate to preserve the shortlist.
The [opening code](on_screen.py) shows the axis search and ranking as two executable functions.
The policy count excludes the simulator, third-party libraries and robot assets.
The [377 KB](../docs/heuristic-learning.md) figure measures growth in a separate hardware codebase.
The previous 24 B figure counted a named lambda, including its signature.
The new 20 B figure counts the cost expression alone.

## How the rule was selected

I tested six ways to weight depth on the same 48 development starts and one 15-object demo.
Each number counts first-try placements.

| Depth weight | Development | Demo |
| --- | ---: | ---: |
| Previous score, no depth term | 42/48 | 15/15 |
| `h-t`, `(h-t)**2`, `h/t` | 45/48 each | 14/15 each |
| `(h-t)**.5`, `max(h-t,h/2)`, `min(h/2,h-t)` | 45/48 each | 15/15 each |

The last three tied again on 164 additional development examples.
I chose `min(h/2,h-t)` because the cap has a simple physical interpretation.
The demo helped choose the rule and is excluded from the test totals.
The left side of the video shows one continuous simulation at 4× speed.
The right side includes separate experiments.

## Paired tests

Both policies saw the same scenes, start poses, noise settings and seeds.
The first three rows cover 166 scenes and 208 objects.

| First-try placements | [Earlier policy](one.py) | [Depth-aware policy](golf.py) |
| --- | ---: | ---: |
| Eight new shape families, 16 variants each | 127/128 | 126/128 |
| New poses for scissors, knives and flexible objects | 30/32 | 31/32 |
| Six scenes with three initial objects and five arrivals each | 48/48 | 48/48 |
| **Total** | **205/208** | **205/208** |
| Separate height test, three heights per setting | 215/216 | 213/216 |

The new policy tied overall and lost two first-try placements on medium-height yokes in the separate test.
These simulation results do not establish a general improvement or hardware performance.

The [evaluator](audit.py) checks the first closure for a lift over 75 mm, two-finger support on at least 99% of samples through release, no gap over 5 ms and contact on the final sample.
The object must be released over the bin and stay inside with less than 4 mm of drift over the final half second.
Crystal14 needed a second try and a flexible ribbon took three.
Padlock11 ended inside but lost two-finger support for 137 ms.
That gives **207/208** qualifying transfers with retries and **208/208** final positions inside the bin.

## Reproduce the experiment

From the repository root, use Python 3.12 and a working [OpenGL context](README.md#run-and-check-one-trial).
Use a fresh output directory for each run.

```sh
uv venv --python 3.12 .venv-sim
PY=.venv-sim/bin/python
uv pip install --python "$PY" -r sim/requirements-dev.txt
"$PY" -m sim.build_golf
"$PY" -m pytest -q sim
"$PY" -m sim.trials sim.golf sim-runs/demo film --record
"$PY" -m sim.verify sim-runs/demo/film
```

The build command checks that the readable source produces both compact files byte for byte.
The verifier integrates the recorded actuator commands and launch forces in MuJoCo.
The [reference run](results/golf.json) has 140,800 physics steps and 12 launches.
The local OpenGL driver reported missing `ARB_clip_control`, which can affect depth precision across machines.

```sh
for policy in sim.one sim.golf
do
  "$PY" -m sim.trials "$policy" "sim-runs/$policy/test" held drops --workers 5 --record
  "$PY" -m sim.trials "$policy" "sim-runs/$policy/heights" hub --workers 5 --record
done
```

Each output contains a `summary.json` and a `score.json` per scene.
Compare individual outcomes against [the paired CSV](results/golf.csv).
Use a single scene ID such as `held-92` in place of `held drops` to inspect a failure.
