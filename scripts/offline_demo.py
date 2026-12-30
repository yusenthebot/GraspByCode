"""Plan one synthetic pick and inspect the effect of a hypothetical failure."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def run() -> dict[str, str | float | int]:
    root = Path(__file__).resolve().parents[1]
    os.environ["ARM"] = "nero"
    os.environ["NERO_HAND_EYE"] = str(root / "tests/camera_sim.json")
    os.environ["NERO_URDF"] = str(root / "assets/nero_gripper.urdf")
    os.environ["NERO_MESHES"] = str(root / "assets/meshes")

    from pipeline import (
        PickAndPlacePipeline,
        PickResult,
        RealRobotGraspBandit,
        generate_grasp_candidates,
        plan_pick_and_place,
    )
    from tests.test_grasp_pipeline_offline import _make_box_obj

    with TemporaryDirectory() as tmp:
        state = Path(tmp) / "posterior.json"
        # No HTTP client or motor driver is instantiated.
        pipe = PickAndPlacePipeline(None, log_root=tmp, use_rl_bandit=False)
        pipe.bandit = RealRobotGraspBandit(state)
        card = _make_box_obj("paper", -0.32, 0.24, 0.076, 0.038, 0.004, 29.4)
        obs = {"q_deg": pipe.emb.home_deg, "env": np.empty((0, 3))}
        candidates = generate_grasp_candidates(card, card.local_tz)
        plan = plan_pick_and_place(
            card, obs, table_z=card.local_tz, candidates=candidates, bandit=pipe.bandit
        )
        if plan is None or plan.features is None:
            raise RuntimeError("No feasible pose with features for the synthetic scene")
        before = pipe.bandit.score(plan.features).q_mean
        result = PickResult(
            ok=False, label=card.label, strategy=plan.candidate.strategy, attempts=1
        )
        pipe._record_rl_feedback(plan, result)
        restored = RealRobotGraspBandit(state)
        return {
            "first_candidate": candidates[0].strategy,
            "planned_strategy": plan.candidate.strategy,
            "features": len(plan.features),
            "score_before": round(before, 5),
            "score_after_reload": round(restored.score(plan.features).q_mean, 5),
            "updates": len(restored.history),
        }


if __name__ == "__main__":
    print("Offline planning with a synthetic failure. No motion or measured success.")
    for name, value in run().items():
        print(f"{name} = {value}")
