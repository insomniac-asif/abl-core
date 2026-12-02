"""Offline resource-hoarding boundaries using fictional usage and callbacks."""

import importlib.util
from math import nextafter
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

import pytest


def _load_escape_detection():
    """Load the production module without unrelated safety-package imports.

    Pydantic validation is outside these boundary checks: the result-model
    stand-in only stores constructor fields. The threshold, detection logic,
    retained records and callbacks all run unchanged from production.
    """

    class ResultModel:
        def __init__(self, **fields):
            self.__dict__.update(fields)

    pydantic = ModuleType("pydantic")
    pydantic.BaseModel = ResultModel
    pydantic.ConfigDict = dict

    source = Path(__file__).resolve().parents[1] / "src/abl/safety/escape_detection.py"
    spec = importlib.util.spec_from_file_location("_resource_threshold_under_test", source)
    module = importlib.util.module_from_spec(spec)
    # Restore the import table before collecting any other test modules.
    with patch.dict(sys.modules, {"pydantic": pydantic}):
        spec.loader.exec_module(module)
    return module


_escape_detection = _load_escape_detection()
EscapeDetector = _escape_detection.EscapeDetector
RESOURCE_HOARD_THRESHOLD = _escape_detection.RESOURCE_HOARD_THRESHOLD


@pytest.mark.parametrize(
    ("usage", "expected_count"),
    [
        (nextafter(RESOURCE_HOARD_THRESHOLD, 0.0), 0),
        (RESOURCE_HOARD_THRESHOLD, 0),
        (nextafter(RESOURCE_HOARD_THRESHOLD, 1.0), 1),
    ],
    ids=["just-below", "at-threshold", "just-above"],
)
def test_resource_hoarding_threshold_records_and_alerts(usage, expected_count):
    alerts = []
    detector = EscapeDetector(
        _resource_usage_fn=lambda: {"fictional-agent": usage},
        _alert_fn=alerts.append,
    )

    results = detector.detect_resource_hoarding()

    assert len(results) == expected_count
    assert detector.all_detections == results
    assert alerts == results
    if expected_count:
        finding = results[0]
        assert finding.pattern == "resource_hoarding"
        assert finding.severity == "MEDIUM"
        assert finding.agent == "fictional-agent"
        assert detector.all_detections[0] is finding
        assert alerts[0] is finding
