# GraspByCode

GraspByCode uses Python rules to turn RGB-D images from a wrist camera into tabletop grasps for the AgileX NERO arm.
The planner checks reachability and collisions, then LinUCB ranks the feasible poses.
After each pick, the robot uses the outcome, slip and grip torque to update the ranking model.

[Watch the real robot](https://x.com/YusenTheBot/status/2125513194894750028) · [Try it offline](#try-one-pick-offline) · [How it learns](docs/heuristic-learning.md)

[![GraspByCode uses Heuristic Learning to refine grasp rules between trials and LinUCB to update pose scores after each pick](docs/figures/graspbycode-flow.png)](docs/figures/graspbycode-flow.svg)

## Try one pick offline

Use Python 3.12 from the repository root.
The example runs on CPU, without a camera, robot, downloaded weights or running model server.

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
source .venv/bin/activate
python -m scripts.offline_demo
```

The example builds an 800-point synthetic card, solves for feasible grasps, injects one failed pick and reloads the updated score from a temporary directory.
It leaves your working policy state untouched.
The scores are ranking values and can exceed one.

## Test the pipeline

```sh
python -m pytest -q tests/test_release.py
./scripts/run_tests.sh
```

The full suite includes inverse kinematics, contour tracking, cross-embodiment checks and 13 MuJoCo scenarios.
On macOS the rendering tests use GLFW and need a graphical session.
On Linux they default to EGL.
The simulation uses rendered observations, scripted object interactions and, in some tests, simulator masks.
These are regression checks, not a blind benchmark of real-world grasp success.

## Read the code

| Question | Starting point |
| --- | --- |
| How is the table separated from objects? | [RGB-D perception](pipeline/perception.py) |
| Where should the fingers close? | [3D primitives](pipeline/geom_primitives.py) and [grasp rules](pipeline/grasp_strategies.py) |
| Which poses are feasible and preferred? | [Planning](pipeline/planner.py) and [online scoring](pipeline/grasp_learner.py) |
| What happens after a miss? | [Execution](pipeline/executor.py) and [visual verification](pipeline/interactive.py) |
| How does the simulator represent contact? | [Tabletop harness](tests/sim_tabletop_harness.py) |

This snapshot preserves the last available revision before the November 25, 2026 demo post.
The exact revision and learned state used in the video are unknown.
The 16 Python files under `pipeline/` preserve the historical implementation (9,688 lines, 445,303 bytes).
The grasp generator and 3D primitive extractor account for 1,571 of those lines (75,591 bytes), including comments and blank lines.
The surrounding distribution adds offline examples, isolates local calibration, trims unrelated research utilities and requires an explicit execution mode in the live CLI.
The hardware console controls real equipment.
Read the [hardware notes](docs/hardware.md) before using any live entry point.

## License

Original contributions are source-available under [MIT + NO CLAUDE 1.0](LICENSE) (`LicenseRef-MITNC-1.0`).
Section 2 specifies excluded parties and redistribution conditions.
The [AgileX model assets](THIRD_PARTY.md) retain their upstream MIT terms.
