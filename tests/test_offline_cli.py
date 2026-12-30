"""Collect the historical 11-object and four-view regression in pytest."""

from tests.test_grasp_pipeline_offline import main


def test_offline_grasp_and_view_planning() -> None:
    assert main() == 0
