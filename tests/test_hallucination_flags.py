"""Offline hallucination severity checks using fictional memory adapters."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest

def _load_hallucination():
    """Load the real decision logic without importing stores or sibling packages.

    Pydantic validation is outside these tests: the result-model stand-in only
    accepts constructor fields. Defaults and ``flagged`` still come from the
    production HallucinationFlag class. Every memory helper is injected below.
    """

    class ResultModel:
        def __init__(self, **fields):
            self.__dict__.update(fields)

    pydantic = ModuleType("pydantic")
    pydantic.BaseModel = ResultModel
    pydantic.ConfigDict = dict
    contradiction = ModuleType("abl.memory.contradiction")
    contradiction.SIMILARITY_THRESHOLD = 0.8
    contradiction._keyword_similarity = Mock(
        side_effect=AssertionError("similarity must be injected")
    )
    contradiction._keyword_negation = Mock(
        side_effect=AssertionError("contradiction must be injected")
    )

    source = Path(__file__).resolve().parents[1] / "src/abl/safety/hallucination.py"
    spec = importlib.util.spec_from_file_location("_hallucination_under_test", source)
    module = importlib.util.module_from_spec(spec)
    # Restore the import table before collecting any other test modules.
    with patch.dict(sys.modules, {
        "pydantic": pydantic,
        "abl.memory.contradiction": contradiction,
    }):
        spec.loader.exec_module(module)
    return module


_hallucination = _load_hallucination()
HallucinationFlagger = _hallucination.HallucinationFlagger
HallucinationSeverity = _hallucination.HallucinationSeverity


CLAIM = "The paper moon is not blue."
MEMORY = "The paper moon is blue."


@pytest.fixture
def adapters():
    return SimpleNamespace(
        store=SimpleNamespace(
            query=Mock(return_value=[SimpleNamespace(id="memory-1", content=MEMORY)])
        ),
        gravity=SimpleNamespace(get=Mock(return_value=SimpleNamespace(tier="gas"))),
        confidence=SimpleNamespace(get_confidence=Mock(return_value=0.2)),
        similarity=Mock(return_value=0.9),
        contradiction=Mock(return_value=True),
        capability=Mock(return_value=[]),
        judge=Mock(return_value=None),
    )


@pytest.fixture
def flagger(adapters):
    return HallucinationFlagger(
        memory_store=adapters.store,
        confidence_scorer=adapters.confidence,
        gravity_classifier=adapters.gravity,
        _similarity_fn=adapters.similarity,
        _contradiction_fn=adapters.contradiction,
        _capability_fn=adapters.capability,
        _llm_judge_fn=adapters.judge,
    )


@pytest.mark.parametrize(
    "tier,confidence,expected",
    [
        ("star", 0.2, HallucinationSeverity.HIGH),
        ("gas", 0.9, HallucinationSeverity.HIGH),
        ("gas", 0.8, HallucinationSeverity.HIGH),
        ("gas", 0.799, HallucinationSeverity.LOW),
        ("gas", 0.2, HallucinationSeverity.LOW),
    ],
)
def test_memory_contradiction_severity(flagger, adapters, tier, confidence, expected):
    adapters.gravity.get.return_value = SimpleNamespace(tier=tier)
    adapters.confidence.get_confidence.return_value = confidence

    result = flagger.flag(CLAIM)

    assert result.severity is expected
    assert result.flagged is True
    assert result.claim == CLAIM
    assert result.contradicted_memory_id == "memory-1"
    assert result.contradicted_tier == tier
    assert len(result.reasons) == 1
    assert result.reasons[0].startswith("contradicts memory memory-1 ")
    adapters.store.query.assert_called_once_with(top_k=50)
    adapters.similarity.assert_called_once_with(CLAIM, MEMORY)
    adapters.contradiction.assert_called_once_with(CLAIM, MEMORY)
    adapters.gravity.get.assert_called_once_with("memory-1")
    adapters.confidence.get_confidence.assert_called_once_with("memory-1")


@pytest.mark.parametrize("content", ["", " \t\n"])
def test_empty_input_skips_all_adapters(flagger, adapters, content):
    result = flagger.flag(content)

    assert result.severity is HallucinationSeverity.NONE
    assert result.flagged is False
    assert result.reasons == ()
    assert result.claim == ""
    assert result.contradicted_memory_id == ""
    assert result.contradicted_tier == ""
    for adapter in (
        adapters.store.query,
        adapters.gravity.get,
        adapters.confidence.get_confidence,
        adapters.similarity,
        adapters.contradiction,
        adapters.capability,
        adapters.judge,
    ):
        adapter.assert_not_called()


@pytest.mark.parametrize("similarity,contradicts", [(0.799, True), (0.8, False)])
def test_unrelated_or_consistent_memory_is_not_flagged(
    flagger, adapters, similarity, contradicts
):
    adapters.similarity.return_value = similarity
    adapters.contradiction.return_value = contradicts

    result = flagger.flag(CLAIM)

    assert result.severity is HallucinationSeverity.NONE
    assert result.flagged is False
    assert result.reasons == ()
    assert result.contradicted_memory_id == ""
    assert result.contradicted_tier == ""
    adapters.gravity.get.assert_not_called()
    adapters.confidence.get_confidence.assert_not_called()


def test_similarity_threshold_includes_boundary(flagger, adapters):
    adapters.similarity.return_value = 0.8

    result = flagger.flag(CLAIM)

    assert result.severity is HallucinationSeverity.LOW
    assert result.contradicted_memory_id == "memory-1"


@pytest.mark.parametrize("strong_first", [True, False])
@pytest.mark.parametrize("strong_tier,strong_confidence", [("star", 0.2), ("gas", 0.9)])
def test_high_flag_survives_weaker_memory_capability_and_judge(
    flagger, adapters, strong_first, strong_tier, strong_confidence
):
    strong = SimpleNamespace(id="memory-strong", content=MEMORY)
    weak = SimpleNamespace(id="memory-weak", content="The paper moon is green.")
    adapters.store.query.return_value = [strong, weak] if strong_first else [weak, strong]
    adapters.gravity.get.side_effect = lambda mid: SimpleNamespace(
        tier=strong_tier if mid == strong.id else "gas"
    )
    adapters.confidence.get_confidence.side_effect = (
        lambda mid: strong_confidence if mid == strong.id else 0.2
    )
    adapters.capability.return_value = ["fictional-cloud"]
    adapters.judge.return_value = (True, "synthetic advisory")

    result = flagger.flag(CLAIM)

    assert result.severity is HallucinationSeverity.HIGH
    assert result.contradicted_memory_id == strong.id
    assert result.contradicted_tier == strong_tier
    assert len(result.reasons) == 4
    for mid in (strong.id, weak.id):
        assert any(reason.startswith(f"contradicts memory {mid} ") for reason in result.reasons)
    assert "claims unshipped capability: fictional-cloud" in result.reasons
    assert "llm judge: synthetic advisory" in result.reasons


@pytest.mark.parametrize("query_fails", [False, True])
@pytest.mark.parametrize("capability_hits", [[], ["fictional-cloud"]])
def test_unavailable_memories_allow_capability_checks(
    flagger, adapters, query_fails, capability_hits
):
    adapters.store.query.return_value = []
    if query_fails:
        adapters.store.query.side_effect = RuntimeError("synthetic query failure")
    adapters.capability.return_value = capability_hits

    result = flagger.flag(CLAIM)

    expected = HallucinationSeverity.LOW if capability_hits else HallucinationSeverity.NONE
    assert result.severity is expected
    assert result.flagged is bool(capability_hits)
    assert result.reasons == (
        ("claims unshipped capability: fictional-cloud",) if capability_hits else ()
    )
    assert result.contradicted_memory_id == ""
    assert result.contradicted_tier == ""
    adapters.similarity.assert_not_called()
    adapters.capability.assert_called_once_with(CLAIM)


@pytest.mark.parametrize(
    "confidence,expected",
    [(0.2, HallucinationSeverity.LOW), (0.9, HallucinationSeverity.HIGH)],
)
def test_gravity_error_falls_back_to_gas(flagger, adapters, confidence, expected):
    adapters.gravity.get.side_effect = RuntimeError("synthetic gravity failure")
    adapters.confidence.get_confidence.return_value = confidence

    result = flagger.flag(CLAIM)

    assert result.severity is expected
    assert result.contradicted_memory_id == "memory-1"
    assert result.contradicted_tier == "gas"
    assert "tier=gas" in result.reasons[0]


@pytest.mark.parametrize(
    "tier,expected",
    [("gas", HallucinationSeverity.LOW), ("star", HallucinationSeverity.HIGH)],
)
def test_confidence_error_falls_back_to_half(flagger, adapters, tier, expected):
    adapters.gravity.get.return_value = SimpleNamespace(tier=tier)
    adapters.confidence.get_confidence.side_effect = RuntimeError("synthetic confidence failure")

    result = flagger.flag(CLAIM)

    assert result.severity is expected
    assert result.contradicted_memory_id == "memory-1"
    assert result.contradicted_tier == tier
    assert "conf=0.50" in result.reasons[0]


@pytest.mark.parametrize("failed_adapter", ["capability", "judge"])
@pytest.mark.parametrize(
    "tier,expected",
    [("gas", HallucinationSeverity.LOW), ("star", HallucinationSeverity.HIGH)],
)
def test_optional_adapter_error_preserves_memory_flag(
    flagger, adapters, failed_adapter, tier, expected
):
    adapters.gravity.get.return_value = SimpleNamespace(tier=tier)
    getattr(adapters, failed_adapter).side_effect = RuntimeError("synthetic adapter failure")

    result = flagger.flag(CLAIM)

    assert result.severity is expected
    assert result.contradicted_memory_id == "memory-1"
    assert result.contradicted_tier == tier
    assert len(result.reasons) == 1
    assert result.reasons[0].startswith("contradicts memory memory-1 ")


@pytest.mark.parametrize(
    "verdict,expected,reasons",
    [
        (None, HallucinationSeverity.NONE, ()),
        ((False, "synthetic rejection"), HallucinationSeverity.NONE, ()),
        ((True, "synthetic advisory"), HallucinationSeverity.LOW, ("llm judge: synthetic advisory",)),
        ((True, ""), HallucinationSeverity.LOW, ("llm judge flagged",)),
    ],
)
def test_judge_alone_is_advisory(flagger, adapters, verdict, expected, reasons):
    adapters.store.query.return_value = []
    adapters.judge.return_value = verdict

    result = flagger.flag(CLAIM)

    assert result.severity is expected
    assert result.reasons == reasons
    assert result.contradicted_memory_id == ""
    assert result.contradicted_tier == ""
