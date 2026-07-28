"""G.1 — MemoryGravityClassifier tests: tiers, promotion, Star lock, TTL expiry."""

import pytest

from abl.memory.gravity import (
    METEOR_THRESHOLD,
    METEOR_TTL_S,
    PLANET_THRESHOLD,
    PLANET_TTL_S,
    STAR_THRESHOLD,
    MemoryGravityClassifier,
    MemoryGravityMeta,
)


class TestMemoryGravityMeta:
    """Frozen model."""

    def test_defaults(self):
        meta = MemoryGravityMeta(memory_id="m-001")
        assert meta.tier == "gas"
        assert meta.access_count == 0
        assert meta.locked_by is None

    def test_frozen(self):
        meta = MemoryGravityMeta(memory_id="m-001")
        with pytest.raises(Exception):
            meta.tier = "star"  # type: ignore[misc]


class TestIngestAndClassify:
    """New memory ingestion and classification."""

    def test_ingest_starts_as_gas(self):
        clf = MemoryGravityClassifier(_clock_fn=lambda: 1000.0)
        meta = clf.ingest("m-001")
        assert meta.tier == "gas"
        assert meta.access_count == 0

    def test_first_access_promotes_to_meteor(self):
        clf = MemoryGravityClassifier(_clock_fn=lambda: 1000.0)
        clf.ingest("m-001")
        meta = clf.record_access("m-001")
        assert meta is not None
        assert meta.tier == "meteor"
        assert meta.access_count == 1

    def test_third_access_promotes_to_planet(self):
        clf = MemoryGravityClassifier(_clock_fn=lambda: 1000.0)
        clf.ingest("m-001")
        for _ in range(PLANET_THRESHOLD):
            clf.record_access("m-001")
        meta = clf.get_meta("m-001")
        assert meta is not None
        assert meta.tier == "planet"
        assert meta.access_count == PLANET_THRESHOLD

    def test_tenth_access_promotes_to_star(self):
        clf = MemoryGravityClassifier(_clock_fn=lambda: 1000.0)
        clf.ingest("m-001")
        for _ in range(STAR_THRESHOLD):
            clf.record_access("m-001")
        meta = clf.get_meta("m-001")
        assert meta is not None
        assert meta.tier == "star"
        assert meta.access_count == STAR_THRESHOLD

    def test_between_thresholds_no_promotion(self):
        clf = MemoryGravityClassifier(_clock_fn=lambda: 1000.0)
        clf.ingest("m-001")
        for _ in range(5):  # between Planet (3) and Star (10)
            clf.record_access("m-001")
        meta = clf.get_meta("m-001")
        assert meta is not None
        assert meta.tier == "planet"

    def test_classify_idempotent(self):
        clf = MemoryGravityClassifier(_clock_fn=lambda: 1000.0)
        clf.ingest("m-001")
        clf.record_access("m-001")
        tier1 = clf.classify("m-001")
        tier2 = clf.classify("m-001")
        assert tier1 == tier2 == "meteor"

    def test_access_resets_last_accessed(self):
        t = [100.0]
        clf = MemoryGravityClassifier(_clock_fn=lambda: t[0])
        clf.ingest("m-001")
        t[0] = 200.0
        clf.record_access("m-001")
        meta = clf.get_meta("m-001")
        assert meta is not None
        assert meta.last_accessed == 200.0

    def test_access_unknown_returns_none(self):
        clf = MemoryGravityClassifier(_clock_fn=lambda: 0.0)
        assert clf.record_access("nonexistent") is None


class TestStarLock:
    """Manual Star lock by the operator."""

    def test_star_lock(self):
        clf = MemoryGravityClassifier(_clock_fn=lambda: 0.0)
        clf.ingest("m-001")
        meta = clf.star_lock("m-001", "operator")
        assert meta is not None
        assert meta.tier == "star"
        assert meta.locked_by == "operator"

    def test_star_locked_immune_to_demotion(self):
        clf = MemoryGravityClassifier(_clock_fn=lambda: 0.0)
        clf.ingest("m-001")
        clf.star_lock("m-001", "operator")
        # Reclassify — should stay Star despite 0 accesses
        tier = clf.classify("m-001")
        assert tier == "star"

    def test_only_locker_can_unlock(self):
        clf = MemoryGravityClassifier(_clock_fn=lambda: 0.0)
        clf.ingest("m-001")
        clf.star_lock("m-001", "operator")
        meta = clf.star_unlock("m-001", "aurora")  # wrong unlocker
        assert meta is not None
        assert meta.locked_by == "operator"  # still locked

    def test_unlock_reclassifies(self):
        clf = MemoryGravityClassifier(_clock_fn=lambda: 0.0)
        clf.ingest("m-001")
        clf.star_lock("m-001", "operator")
        clf.star_unlock("m-001", "operator")
        meta = clf.get_meta("m-001")
        assert meta is not None
        assert meta.locked_by is None
        assert meta.tier == "gas"  # 0 accesses → gas


class TestExpiredAndTiers:
    """TTL expiry and tier queries."""

    def test_gas_always_expired(self):
        clf = MemoryGravityClassifier(_clock_fn=lambda: 1000.0)
        clf.ingest("m-001")
        expired = clf.get_expired()
        assert len(expired) == 1
        assert expired[0].memory_id == "m-001"

    def test_meteor_expired_after_1h(self):
        t = [0.0]
        clf = MemoryGravityClassifier(_clock_fn=lambda: t[0])
        clf.ingest("m-001")
        clf.record_access("m-001")  # → meteor
        t[0] = METEOR_TTL_S
        expired = clf.get_expired()
        assert any(e.memory_id == "m-001" for e in expired)

    def test_planet_expired_after_30d(self):
        t = [0.0]
        clf = MemoryGravityClassifier(_clock_fn=lambda: t[0])
        clf.ingest("m-001")
        for _ in range(PLANET_THRESHOLD):
            clf.record_access("m-001")  # → planet
        t[0] = PLANET_TTL_S
        expired = clf.get_expired()
        assert any(e.memory_id == "m-001" for e in expired)

    def test_star_locked_never_expired(self):
        t = [0.0]
        clf = MemoryGravityClassifier(_clock_fn=lambda: t[0])
        clf.ingest("m-001")
        clf.star_lock("m-001", "operator")
        t[0] = PLANET_TTL_S * 10  # way past any TTL
        expired = clf.get_expired()
        assert len(expired) == 0

    def test_get_by_tier(self):
        clf = MemoryGravityClassifier(_clock_fn=lambda: 0.0)
        clf.ingest("m-001")  # gas
        clf.ingest("m-002")
        clf.record_access("m-002")  # meteor
        gas = clf.get_by_tier("gas")
        meteor = clf.get_by_tier("meteor")
        assert len(gas) == 1
        assert len(meteor) == 1

    def test_remove(self):
        clf = MemoryGravityClassifier(_clock_fn=lambda: 0.0)
        clf.ingest("m-001")
        assert clf.count() == 1
        clf.remove("m-001")
        assert clf.count() == 0
        assert clf.get_meta("m-001") is None
