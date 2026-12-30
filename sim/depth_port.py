"""Remove all masks from policy input. Preserve the pre-action pixel vote for auditing."""

from __future__ import annotations

import numpy as np

from .world import World


class DepthWorld(World):
    def sense(self, which="wrist", detail=False):
        depth, truth, f, o, r = super().sense(which, detail)
        if not detail:
            self.truth = truth
        return depth, None, f, o, r

    def start_attempt(self, pixels, info):
        # Only the scorer can read the label image. This call returns no feedback.
        if (
            pixels.ndim != 1
            or not len(pixels)
            or np.min(pixels) < 0
            or np.max(pixels) >= self.truth.size
        ):
            raise ValueError("No valid target pixels to audit")
        counts = np.bincount(self.truth.ravel()[pixels])
        counts[0] = 0
        if counts.max() == 0:
            raise ValueError(
                "Background-only proposal. The trial must be counted as a failure."
            )
        rec = {
            **info,
            "coverage": round(float(counts.max() / len(pixels)), 4),
            "pixels": len(pixels),
        }
        super().start_attempt(int(counts.argmax()), rec)
