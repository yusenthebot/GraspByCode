# Hardware and evaluation limits

## Offline path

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
