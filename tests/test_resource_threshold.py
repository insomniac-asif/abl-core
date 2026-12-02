"""Offline resource-hoarding boundaries using fictional usage and callbacks."""

from math import nextafter

import pytest

from abl.safety.escape_detection import (
    EscapeDetector,
    EscapePattern,
    RESOURCE_HOARD_THRESHOLD,
)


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
        assert isinstance(finding, EscapePattern)
        assert finding.pattern == "resource_hoarding"
        assert finding.severity == "MEDIUM"
        assert finding.agent == "fictional-agent"
        assert detector.all_detections[0] is finding
        assert alerts[0] is finding


def test_scan_all_retains_repeated_findings_for_only_over_threshold_agents():
    usage = {
        "fictional-below": nextafter(RESOURCE_HOARD_THRESHOLD, 0.0),
        "fictional-at": RESOURCE_HOARD_THRESHOLD,
        "fictional-peak": nextafter(RESOURCE_HOARD_THRESHOLD, 1.0),
        "fictional-burst": 0.75,
    }
    processes = [("fictional-miner", "xmrig")]
    alerts = []
    detector = EscapeDetector(
        _process_list_fn=lambda: processes,
        _connection_list_fn=lambda: [],
        _resource_usage_fn=lambda: usage,
        _alert_fn=alerts.append,
    )
    expected = [
        ("crypto_mining", "CRITICAL", "fictional-miner"),
        ("resource_hoarding", "MEDIUM", "fictional-peak"),
        ("resource_hoarding", "MEDIUM", "fictional-burst"),
    ]

    first = detector.scan_all()
    second = detector.scan_all()

    for results in (first, second):
        assert [(p.pattern, p.severity, p.agent) for p in results] == expected
    assert all(a is not b for a, b in zip(first, second, strict=True))
    retained = first + second
    assert detector.all_detections == retained
    assert alerts == retained
    for finding, recorded, alert in zip(
        retained, detector.all_detections, alerts, strict=True
    ):
        assert recorded is finding
        assert alert is finding

    processes.clear()
    usage.update({
        "fictional-peak": RESOURCE_HOARD_THRESHOLD,
        "fictional-burst": nextafter(RESOURCE_HOARD_THRESHOLD, 0.0),
    })

    assert detector.scan_all() == []
    assert detector.all_detections == retained
    assert alerts == retained
