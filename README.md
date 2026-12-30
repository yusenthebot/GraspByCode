# GraspByCode

I started with a real AgileX NERO and ended up adding **377 KB of grasping rules**.
I used [Heuristic Learning](docs/heuristic-learning.md) to rethink those rules for MuJoCo.
The new simulation policy fits in **14 KB of Python**.

| Mode | Start here | What runs |
| --- | --- | --- |
| [Simulation](sim/README.md) | [14 KB policy](sim/policy.py) · [Readable source](sim/readable.py) | Noisy wrist depth, geometry, joint control and contact dynamics in MuJoCo |
| [Real robot](docs/hardware.md) | [Original pipeline](pipeline/) · [Hardware demo](https://x.com/YusenTheBot/status/2125513194894750028) | Wrist RGB-D, grasp rules, collision checks and online pose ranking on NERO |

<p align="center">
  <a href="https://github.com/yusenthebot/GraspByCode/raw/refs/heads/main/docs/demo/one-take.mp4"><img src="docs/demo/one-take.webp" width="544" alt="One continuous simulation run. Three objects land on a table while NERO picks and places all eight, including a flexible tissue."></a>
</p>

**8/8 on the first try in this simulation.**
Five objects start on the table and three more fly in while the arm is picking.

[Full MP4](https://github.com/yusenthebot/GraspByCode/raw/refs/heads/main/docs/demo/one-take.mp4) · 78.64 seconds · Fixed camera · Original speed · No cuts

## Run the simulation

From the repository root with [uv](https://docs.astral.sh/uv/) and Python 3.12, run the commands for the mode you want.
Both modes can coexist in one checkout.

```sh
uv venv --python 3.12 .venv-sim
uv pip install --python .venv-sim/bin/python -r sim/requirements.txt
.venv-sim/bin/python -m sim
```

The default scene is the dynamic eight-object trial above.
The command runs physics offscreen and prints a path to the results in `sim-runs/`.
It needs working OpenGL and uses the included meshes.
Add `--video` to record your run with FFmpeg, or `--scene impact` to try a moving target.
See [scenes, scoring and verification](sim/README.md).

## Try the original robot pipeline offline

```sh
uv venv --python 3.12 .venv-arm
uv pip install --python .venv-arm/bin/python -r requirements.txt
.venv-arm/bin/python -m scripts.offline_demo
```

This example plans a grasp on a synthetic card, injects a failure and reloads the updated score.
It uses temporary state and never opens a device.
For a physical NERO, read the [hardware setup and calibration notes](docs/hardware.md) before using the live console.

[![Hardware pipeline showing heuristic edits between trials and online pose scoring after each grasp](docs/figures/graspbycode-flow.png)](docs/figures/graspbycode-flow.svg)

## What changed

The hardware pipeline grew by 377,426 bytes during the original experiment.
For simulation I rewrote the rules around geometry and contact feedback from trials, then shortened the Python source.
The [27,749-byte readable version](sim/readable.py) builds into [14,098 bytes](sim/policy.py), including perception, grasp planning, inverse kinematics and motion control.
The count excludes MuJoCo, numerical libraries, assets, evaluation and rendering.

The compact policy has its own interface and has only been tested in simulation.
The original hardware stack and its calibration paths are unchanged.
[How the rules evolved](docs/heuristic-learning.md) · [What the demo measures](sim/README.md#what-counts-as-a-first-try)

## License

Original contributions are source-available under [MIT + NO CLAUDE 1.0](LICENSE) (`LicenseRef-MITNC-1.0`).
Section 2 specifies excluded parties and redistribution conditions.
[AgileX assets](THIRD_PARTY.md) retain their upstream MIT terms.
