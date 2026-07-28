"""v0.14 S6a — AD-304 RoomClassifier keyword matcher tests."""

from __future__ import annotations

from abl.memory.classifier import (
    CROSS_REF_WINDOW,
    DEFAULT_ROOM_KEYWORDS,
    PALACE_ROOMS,
    UNCATEGORIZED,
    ClassificationResult,
    RoomClassifier,
)


def test_classify_trading_memory_lands_in_trading_room():
    classifier = RoomClassifier()
    result = classifier.classify(
        "Booked a take-profit on NQ futures at the 1.1x level"
    )
    assert result.room == "trading"
    assert result.shelf in DEFAULT_ROOM_KEYWORDS["trading"]


def test_classify_personal_memory_lands_in_personal_room():
    classifier = RoomClassifier()
    result = classifier.classify("I feel tired, the cat is asleep and my mood is flat")
    assert result.room == "personal"


def test_classify_architecture_memory_lands_in_architecture_room():
    classifier = RoomClassifier()
    result = classifier.classify(
        "Aurora and Borea reached consensus on the agent refactor design"
    )
    assert result.room == "architecture"


def test_uncategorized_when_no_keyword_matches():
    classifier = RoomClassifier()
    result = classifier.classify("xxxxxx yyyyyy zzzzzz random words")
    assert result.room == UNCATEGORIZED
    assert result.shelf == ""


def test_empty_content_is_uncategorized():
    classifier = RoomClassifier()
    assert classifier.classify("").room == UNCATEGORIZED
    assert classifier.classify("   ").room == UNCATEGORIZED


def test_cross_reference_populates_within_window():
    keywords = {
        "room_a": ("alpha", "beta", "gamma"),
        "room_b": ("delta", "epsilon"),
    }
    classifier = RoomClassifier(room_keywords=keywords)
    # alpha + beta + gamma (3) vs delta + epsilon (2) => within window
    result = classifier.classify("alpha beta gamma delta epsilon")
    assert result.room == "room_a"
    assert "room_b" in result.cross_ref


def test_cross_reference_empty_when_out_of_window():
    keywords = {
        "room_a": ("alpha", "beta", "gamma", "delta", "epsilon", "zeta"),
        "room_b": ("omega",),
    }
    classifier = RoomClassifier(room_keywords=keywords)
    # room_a: 6 matches, room_b: 1 match, diff=5 > CROSS_REF_WINDOW(2)
    content = "alpha beta gamma delta epsilon zeta omega"
    result = classifier.classify(content)
    assert result.room == "room_a"
    assert result.cross_ref == ()
    assert CROSS_REF_WINDOW == 2  # doubles as invariant guard


def test_custom_room_keywords_override_defaults():
    keywords = {
        "kitchen": ("recipe", "flour"),
        "garage": ("wrench", "oil"),
    }
    classifier = RoomClassifier(room_keywords=keywords)
    assert classifier.rooms == ("kitchen", "garage")
    result = classifier.classify("Tried a new recipe with flour today")
    assert result.room == "kitchen"


def test_shelf_selects_most_prominent_keyword():
    keywords = {
        "trading": ("signal", "backtest"),
    }
    classifier = RoomClassifier(room_keywords=keywords)
    # "signal" appears twice, "backtest" once
    result = classifier.classify("signal signal backtest")
    assert result.shelf == "signal"


def test_whole_word_matching_avoids_substring_false_positive():
    """`ABL` must not match inside `stable`."""
    keywords = {"architecture": ("ABL",)}
    classifier = RoomClassifier(room_keywords=keywords)
    assert classifier.classify("stable table").room == UNCATEGORIZED


def test_palace_rooms_constant_matches_default_keyword_rooms():
    assert set(PALACE_ROOMS) == set(DEFAULT_ROOM_KEYWORDS.keys())


def test_classification_result_is_frozen():
    result = ClassificationResult(room="trading", shelf="futures")
    try:
        result.room = "other"  # type: ignore[misc]
    except Exception:
        return
    raise AssertionError("ClassificationResult should be frozen")
