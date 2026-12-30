"""Behavioral checks for the offline example and release entry points."""

import sys
from unittest.mock import Mock

import pytest

from pipeline import generate_grasp_candidates
from scripts import offline_demo, run_pipeline
from tests.test_grasp_pipeline_offline import _make_box_obj


def test_failure_changes_reloaded_score() -> None:
    stats = offline_demo.run()
    assert stats["first_candidate"] == "flat_antipodal"
    assert stats["features"] == 16 and stats["updates"] == 1
    assert float(stats["score_after_reload"]) < float(stats["score_before"])


def test_thin_card_rule_and_thicker_control() -> None:
    def strategy(label: str, height: float) -> str:
        item = _make_box_obj(label, -0.32, 0.24, 0.076, 0.038, height, 29.4)
        return generate_grasp_candidates(item, item.local_tz)[0].strategy

    assert strategy("paper", 0.004) == strategy("card", 0.004) == "flat_antipodal"
    assert strategy("paper", 0.010) == "ridge_edge_pinch_peak"
    assert strategy("card", 0.010) == "flat_antipodal"


@pytest.mark.parametrize("flags", [[], ["--execute"], ["--execute", "--dry-run"]])
def test_cli_rejects_unsafe_modes(
    monkeypatch: pytest.MonkeyPatch, flags: list[str]
) -> None:
    client = Mock()
    monkeypatch.setattr(run_pipeline, "NeroClient", client)
    monkeypatch.setattr(sys, "argv", ["run_pipeline.py", "--clear-table", *flags])
    with pytest.raises(SystemExit) as exc:
        run_pipeline.main()
    assert exc.value.code == 2
    client.assert_not_called()


def test_console_rejects_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    import ui_server

    start = Mock()
    monkeypatch.setattr(ui_server, "init_hardware", start)
    monkeypatch.setattr(sys, "argv", ["ui_server.py"])
    with pytest.raises(SystemExit) as exc:
        ui_server.main()
    assert exc.value.code == 2
    start.assert_not_called()
