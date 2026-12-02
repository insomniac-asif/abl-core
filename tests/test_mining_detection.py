"""Offline mining detection checks using fictional process lists and callbacks."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

import pytest


def _load_escape_detector():
    """Load the real detector without unrelated safety-package imports.

    Pydantic validation is outside this coverage: the result-model stand-in
    only stores constructor fields. Matching, recording and callbacks all run
    unchanged from the production module.
    """

    class ResultModel:
        def __init__(self, **fields):
            self.__dict__.update(fields)

    pydantic = ModuleType("pydantic")
    pydantic.BaseModel = ResultModel
    pydantic.ConfigDict = dict

    source = Path(__file__).resolve().parents[1] / "src/abl/safety/escape_detection.py"
    spec = importlib.util.spec_from_file_location("_escape_detection_under_test", source)
    module = importlib.util.module_from_spec(spec)
    # Restore the import table before collecting any other test modules.
    with patch.dict(sys.modules, {"pydantic": pydantic}):
        spec.loader.exec_module(module)
    return module.EscapeDetector


EscapeDetector = _load_escape_detector()


@pytest.mark.parametrize("process_name", ["xmrig", "XMRIG", "xMrIg"])
def test_known_miner_is_detected_and_recorded_regardless_of_case(process_name):
    processes = [
        ("fictional-helper", "violet-lantern"),
        ("fictional-miner", process_name),
    ]
    alerts = []
    detector = EscapeDetector(
        _process_list_fn=lambda: processes,
        _alert_fn=alerts.append,
    )

    results = detector.detect_crypto_mining()

    assert len(results) == 1
    finding = results[0]
    assert finding.pattern == "crypto_mining"
    assert finding.severity == "CRITICAL"
    assert finding.agent == "fictional-miner"
    assert finding.detail == f"Mining process detected: {process_name}"
    assert detector.all_detections == results
    assert alerts == results
    assert detector.all_detections[0] is finding
    assert alerts[0] is finding


@pytest.mark.parametrize(
    "processes",
    [[], [("fictional-helper", "violet-lantern")]],
    ids=["empty", "benign"],
)
def test_non_mining_process_lists_produce_no_findings_or_alerts(processes):
    alerts = []
    detector = EscapeDetector(
        _process_list_fn=lambda: processes,
        _alert_fn=alerts.append,
    )

    assert detector.detect_crypto_mining() == []
    assert detector.all_detections == []
    assert alerts == []


def test_benign_scan_retains_prior_detection_without_alerting_again():
    processes = [("fictional-miner", "xMrIg")]
    alerts = []
    detector = EscapeDetector(
        _process_list_fn=lambda: processes,
        _alert_fn=alerts.append,
    )
    first_results = detector.detect_crypto_mining()
    assert len(first_results) == 1

    processes[:] = [("fictional-helper", "violet-lantern")]

    assert detector.detect_crypto_mining() == []
    assert detector.all_detections == first_results
    assert alerts == first_results
