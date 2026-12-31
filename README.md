# GraspByCode

My first experiment on a real AgileX NERO added [377 KB of grasping rules](docs/heuristic-learning.md).
In MuJoCo, I used Heuristic Learning to find a **24-byte score** that ranks grasps across shapes.

```python
s=lambda n,r:min(r*r/~n)
```

**The farther a finger is from the center, the more support it needs.**
For each finger, `n` counts nearby depth points and `r` measures distance to the height-weighted center.
Score each side separately and pick the feasible grasp with the lowest worst-side cost.

[![One continuous MuJoCo run alongside the search that moved the grip from the scissor blade to the handle and produced a 24-byte score.](docs/demo/one-score.webp)](https://github.com/yusenthebot/GraspByCode/raw/refs/heads/main/docs/demo/one-score.mp4)

[Watch the 35-second demo](https://github.com/yusenthebot/GraspByCode/raw/refs/heads/main/docs/demo/one-score.mp4) · 1080p · 4× speed · One continuous run

**15/15 on the first try** in the demo, with three objects on the table and twelve dropped in during the run.
That scene helped select the rule.
On [120 separate simulation trials](sim/results/fresh.csv) with new shapes and poses, the same controller succeeded **117 times on the first try** and 118 times including retries.

The score is part of a [992-byte grasp search](sim/one_kernel.py) inside an [8,717-byte controller](sim/one.py).
[Read the Python](sim/one_readable.py#L317) · [See how the rule evolved](sim/ONE.md) · [Compare all 20 formulas](sim/results/search.csv)

## Run the demo

From the repo root, use Python 3.12 with [uv](https://docs.astral.sh/uv/) and a working OpenGL context.
No robot or hardware SDK is required.

```sh
uv venv --python 3.12 .venv-sim
uv pip install --python .venv-sim/bin/python -r sim/requirements.txt
.venv-sim/bin/python -m sim.trials sim.one sim-runs/one film --record
.venv-sim/bin/python -m sim.verify sim-runs/one/film
```

The trial records the physics and wrist observations.
The verification step independently integrates the motor commands and launch forces.
Use a new output directory for each run.
The demo uses Blender for the final picture.
[Run the 120 tests or inspect the physics](sim/ONE.md#reproduce-the-runs).

## Other modes

| Mode | Entry point | Demo |
| --- | --- | --- |
| [Original 14 KB simulation](sim/README.md) | `.venv-sim/bin/python -m sim` | [8/8 with a flexible tissue](https://github.com/yusenthebot/GraspByCode/raw/refs/heads/main/docs/demo/one-take.mp4) |
| [Real NERO](docs/hardware.md) | [RGB-D pipeline](pipeline/) and [offline example](scripts/offline_demo.py) | [Original hardware run](https://x.com/YusenTheBot/status/2125513194894750028) |

The 24-byte score has only been tested in simulation.
For the original hardware pipeline, use a separate environment and check the [calibration notes](docs/hardware.md).

```sh
uv venv --python 3.12 .venv-arm
uv pip install --python .venv-arm/bin/python -r requirements.txt
.venv-arm/bin/python -m scripts.offline_demo
```

[![Hardware pipeline showing heuristic edits between trials and online pose scoring after each grasp](docs/figures/graspbycode-flow.png)](docs/figures/graspbycode-flow.svg)

## License

Original contributions are source-available under [MIT + NO CLAUDE 1.0](LICENSE) (`LicenseRef-MITNC-1.0`).
Section 2 specifies excluded parties and redistribution conditions.
[AgileX assets](THIRD_PARTY.md) retain their upstream MIT terms.
