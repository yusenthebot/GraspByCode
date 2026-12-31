# Original eight-object simulation

[Latest 20-byte cost](GOLF.md) · [Earlier 24-byte score](ONE.md) · [All modes](../README.md) · [8-object video](https://github.com/yusenthebot/GraspByCode/raw/refs/heads/main/docs/demo/one-take.mp4) · [Readable policy](readable.py) · [Compact policy](policy.py)

Run the 14 KB policy against a simulated NERO with two linked fingers and a wrist depth camera.
This package only shares the [robot description and meshes](../assets/) with the hardware stack.
It runs without a robot, vendor SDKs, model weights, personal calibration files or a server.

## Run and check one trial

Use Python 3.12 from the **repository root**.
The examples use a POSIX shell.
MuJoCo needs OpenGL even with no video output.
On macOS use a graphical session.
On Linux the default is EGL and you can set `MUJOCO_GL` before launching Python to select another available backend.

```sh
uv venv --python 3.12 .venv-sim
uv pip install --python .venv-sim/bin/python -r sim/requirements.txt
PY=.venv-sim/bin/python
"$PY" -m sim --scene live --out sim-runs/live
"$PY" -m sim.verify sim-runs/live
```

The first command after setup runs a fresh closed-loop solve.
The second starts again from rest, applies the saved actuator commands and throw impulses, and checks the resulting motion and pad loads.
Use a new `--out` path on each run or omit it for a timestamped directory.

| Output | Contents |
| --- | --- |
| `score.json` | First tries, closures, final placements, interruptions in pad contact and per-object results |
| `run.json` | Trial setup, throw times, events and sample timestamps |
| `states.npz` | 1 kHz commands and pad loads, 50 Hz poses and flexible vertices |
| `independent.json` | Reintegration errors after running `sim.verify` |

For `live` with seed 12, `matches_demo` compares the policy and state archive to the [recorded hashes](reference.json).
A different renderer or platform may change the depth image and subsequent actions.
Check the actual scores and reintegration errors separately.

## Record your own run

With FFmpeg and its libx264 encoder on your path, add `--video`.

```sh
.venv-sim/bin/python -m sim --scene live --video --out sim-runs/film
```

Open `sim-runs/film/simulation.mp4` for the fixed 720 × 540 view at 25 fps.
The public model uses the included URDF collision envelope for the wrist and simplified display geometry.
The [original 1440 × 1080 film](../docs/demo/one-take.mp4) uses Blender Cycles and a higher-detail arm and camera assembly.
Those extra CAD files are excluded.
On the development Mac the public setup reproduced the same state archive for this trial.

## Change the scene

| `--scene` | Items | What changes |
| --- | ---: | --- |
| `live` (default) | 8 | A cap, card and clip arrive at 2.70, 9.95 and 23.30 seconds |
| `desk` | 8 | The same shapes start on the table |
| `tight` | 8 | Neighbours sit close to the bin |
| `impact` | 4 | An incoming nut displaces the planned target |
| `stream` | 12 | Two objects start on the table and ten arrive during the trial |
| `difficult` | 7 | Overlap, gaps, a rolling ball, tools and a thin tile |
| `dev`, `test` | 5 | Seeded layouts from disjoint shape pools |

`--seed` defaults to 12 and controls sensor noise.
For `dev` and `test` it also controls shape selection, placement and physical variation.
For example, run `.venv-sim/bin/python -m sim --scene test --seed 42`.
The six named scenes are development examples.
The filmed 8/8 is a single run.

## What counts as a first try

[The policy](readable.py#L485) sees noisy wrist depth, arm state and calibrated geometry for the robot, tabletop and bin.
It groups depth points, checks finger clearance, solves inverse kinematics and commands the arm.
Only the [scorer](depth_port.py) uses the simulator's labels to match a pixel vote to an object.
The object identities, poses, scheduled throws and pad loads stay outside the policy inputs.

MuJoCo integrates the arm, two jaw sliders, free objects and two flexible sheets at 1 ms per step.
The tissue and paper scrap have 169 and 30 vertices.
A 24 ms force and torque pulse launches each incoming object.
No attachment constraint carries an object with the gripper.

A first try earns credit when the first closure on that object passes the [contact and placement checks](audit.py).

1. Lift more than 75 mm and deliberately release over the bin.
2. Keep both pads in contact for at least 99% of the carry, including the final sample, with no interruption longer than 5 ms.
3. Keep the full collision geometry inside the bin for the last half second with less than 4 mm of drift and 0.5 mm contact tolerance.

The scorer tracks pushes and pre-closure replans separately.
A retry cannot restore first-try credit.
The demo had eight closures, zero pushes, zero replans and bilateral contact on all 22,368 carry samples.

## Edit and rebuild

Edit [readable.py](readable.py), then rebuild [policy.py](policy.py).
The demo runs the compact file directly.
The build uses Python source minification and needs no decompressor.

```sh
uv pip install --python .venv-sim/bin/python -r sim/requirements-dev.txt
.venv-sim/bin/python -m sim.build
.venv-sim/bin/python -m pytest -q sim
```

The default build command checks for a byte-for-byte match.
After editing, run `.venv-sim/bin/python -m sim.build --write` to replace the compact file.
The reference test pins the published policy and video hashes, so expect that check to flag intentional policy changes.
Keep the original reference when comparing a new candidate.
