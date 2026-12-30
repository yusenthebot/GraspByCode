# Hardware mode

[Both modes](../README.md) · [Real robot video](https://x.com/YusenTheBot/status/2125513194894750028) · [Simulation mode](../sim/README.md)

The original NERO code stays at its existing paths so older scripts and local calibration files still work.
It uses wrist RGB-D observations, geometric grasp proposals, kinematic checks and a LinUCB ranker.
A pick updates the ranking model using the outcome, slip and grip torque.
The compact simulation policy is separate and has no hardware entry point.

## Start offline

From the repository root with Python 3.12, run the following in a POSIX shell.

```sh
uv venv --python 3.12 .venv-arm
uv pip install --python .venv-arm/bin/python -r requirements.txt
.venv-arm/bin/python -m scripts.offline_demo
.venv-arm/bin/python -m pytest -q tests
```

The example builds an 800-point synthetic card, finds feasible grasps, injects one failed pick and reloads the score from a temporary directory.
It leaves your working policy state untouched.
The scores rank choices and can exceed one.
The tests cover inverse kinematics, contour tracking, cross-embodiment checks and 13 MuJoCo scenarios.
On macOS the rendering tests use GLFW and need a graphical session.
On Linux they default to EGL.

| Question | Starting point |
| --- | --- |
| How is the table separated from objects? | [RGB-D perception](../pipeline/perception.py) |
| Where should the fingers close? | [3D primitives](../pipeline/geom_primitives.py) and [grasp rules](../pipeline/grasp_strategies.py) |
| Which poses are feasible and preferred? | [Planning](../pipeline/planner.py) and [online scoring](../pipeline/grasp_learner.py) |
| What happens after a miss? | [Execution](../pipeline/executor.py) and [visual verification](../pipeline/interactive.py) |
| What connects to the arm? | [Device interface](../nero_hw.py), [console](../ui_server.py) and [pipeline CLI](../scripts/run_pipeline.py) |

This snapshot preserves the last available revision before the November 25, 2026 demo post.
The exact revision and learned state used in that video are unknown.
The 16 Python files in `pipeline/` total 9,688 lines and 445,303 bytes.
The grasp generator and 3D primitive extractor account for 1,571 lines and 75,591 bytes including comments and blank lines.

## Offline evaluation limits

The [hardware regression harness](../tests/sim_tabletop_harness.py) and the independent [contact simulation](../sim/README.md) serve different purposes.
The test fixture uses a synthetic wrist camera with translation (-70, 0, 30) mm and XYZ Euler angles (-20, 0, -90) degrees.
It contains no calibration from the original installation.
The offline suite disables HTTP calls through the Python URL client and uses local model geometry.
OpenCV is required because the fallback contour path can combine the target with a neighboring mask.
The MuJoCo harness renders RGB-D observations and scripts contact, attachment and slip responses.
Several tests disable the bandit or inject segmentation masks.

The soft-pouch test is sensitive to visibility.
At an alternate synthetic pose of (-70, 5, 30) mm and (-21, -2, -95) degrees, the camera lost sight of the original pickup area.
The positive compression case returned `visual_spot_occluded` and the system reported slip despite a simulated hold.
The nominal pose passed both the compression and genuine-slip cases.
No grasp threshold or test assertion was changed for this release.
The macOS renderer also reported reduced depth precision without ARB_clip_control.

## Live integration

The historical hardware code is provided for review and adaptation.
No physical robot, camera, GPU inference service or live control session was exercised during packaging.

- The NERO backend imports `pyAgxArm` and `pyrealsense2` when opening devices.
  The CPU test requirements exclude these vendor packages.
- Provide a local JSON file at `config/handeye_nero.json` or set `NERO_HAND_EYE`.
  Its `tip_from_camera` field must be a 4 × 4 homogeneous transform from camera optical coordinates into the gripper base frame, with translation in metres.
  The test transform is tagged `simulation_only` and is rejected for live execution.
- Check the actual tool, mounting, joint limits, calibrated workspace, home pose and bin position.
  The historical planner includes a fixed fallback bin pose.
  A wider gripper profile is an example for testing.
- The local console owns the camera and arm.
  It binds to 127.0.0.1 on port 8780 by default, with host and origin checks.
  It has no user authentication.
  Run it only on a trusted, isolated host and do not expose or forward the service.
  Keep the physical emergency stop accessible and the operating area clear.
  Image motion detection and browser controls are not protective interlocks.
- `scripts/run_pipeline.py` requires either `--dry-run` or `--execute`.
  Dry-run still expects a live server and can invoke camera recovery.
  Use the offline demo for a disconnected test.
- Optional segmentation requires a separately installed SAM 3 environment, CUDA and a local `SAM3_CKPT` for `services/sam3_server.py` (8115).
  The optional visual judge expects a compatible local model in `JUDGE_MODEL` (8117).
  Fast-FoundationStereo on 8775 is external.
  No model weights or vendor SDKs are distributed.

## Local state

RGB-D captures, episode logs, learned state, home poses and calibration belong outside version control.
Inspect the diff after using the post-run tuner because `--apply` edits the tracked perception defaults.
Treat diagnostic images and all calibration and service inputs as private, trusted local data.
