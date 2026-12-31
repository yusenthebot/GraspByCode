# GraspByCode

My first experiment on a real AgileX NERO added [377 KB of grasping rules](docs/heuristic-learning.md).
In MuJoCo, I used Heuristic Learning to find a **20-byte grasp cost** that works across shapes.

```python
-min((r*r+j*j)/~n)/d
```

**Score the weaker side of the grip, then reward depth.**
A pinch near the center can still miss if the fingers can barely reach past the top.
The [824 B grasp kernel](sim/golf_kernel.py) searches a wrist depth scan for better contact pairs.
The [7.94 KB policy](sim/golf.py) includes that search and controls the arm through release.

[![The simulated NERO picking 15 objects in one take alongside the Python search and a comparison of two grips on an impeller.](docs/demo/grasp-cost.webp)](https://github.com/yusenthebot/GraspByCode/raw/refs/heads/main/docs/demo/grasp-cost.mp4)

[Watch the 35-second demo](https://github.com/yusenthebot/GraspByCode/raw/refs/heads/main/docs/demo/grasp-cost.mp4) · [Opening code](sim/on_screen.py) · [Readable policy](sim/golf_readable.py#L327) · [How the rule evolved](sim/GOLF.md)

**15/15 first try** in one continuous simulation at 4× speed, with three objects on the table and twelve dropped in.
I used that scene to select the rule.
On [166 separate scenes](sim/GOLF.md#paired-tests), the new policy and its predecessor both placed **205/208 objects on the first try**.
In a separate height test, the new policy scored **213/216**, down from **215/216**.
These results are simulation only.

## Run the demo

From the repo root, use Python 3.12 with [uv](https://docs.astral.sh/uv/) and a working OpenGL context.
No robot or hardware SDK is required.

```sh
uv venv --python 3.12 .venv-sim
uv pip install --python .venv-sim/bin/python -r sim/requirements.txt
.venv-sim/bin/python -m sim.trials sim.golf sim-runs/golf film --record
.venv-sim/bin/python -m sim.verify sim-runs/golf/film
```

The trial records physics and wrist observations in a fresh output directory.
The verifier independently integrates the motor commands and launch forces.
The video uses a separate Blender render.
[Run the paired tests and rebuild both Python files](sim/GOLF.md#reproduce-the-experiment).

## Other modes

| Mode | Entry point | Demo |
| --- | --- | --- |
| [Previous 24-byte score](sim/ONE.md) | `.venv-sim/bin/python -m sim.trials sim.one sim-runs/one film --record` | [Scissors experiment](https://github.com/yusenthebot/GraspByCode/raw/refs/heads/main/docs/demo/one-score.mp4) |
| [Original 14 KB simulation](sim/README.md) | `.venv-sim/bin/python -m sim` | [8/8 with a flexible tissue](https://github.com/yusenthebot/GraspByCode/raw/refs/heads/main/docs/demo/one-take.mp4) |
| [Real NERO](docs/hardware.md) | [RGB-D pipeline](pipeline/) and [offline example](scripts/offline_demo.py) | [Original hardware run](https://x.com/YusenTheBot/status/2125513194894750028) |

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
