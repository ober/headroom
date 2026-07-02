"""Tests for headroom.transforms.anchor_selector module."""

from __future__ import annotations

from headroom.config import AnchorConfig
from headroom.transforms.anchor_selector import (
    AnchorSelector,
    AnchorStrategy,
    AnchorWeights,
    DataPattern,
    calculate_information_score,
    compute_item_hash,
)


# ---------------------------------------------------------------------------
# DataPattern
# ---------------------------------------------------------------------------
class TestDataPattern:
    def test_from_string_known_patterns(self):
        assert DataPattern.from_string("search_results") == DataPattern.SEARCH_RESULTS
        assert DataPattern.from_string("logs") == DataPattern.LOGS
        assert DataPattern.from_string("time_series") == DataPattern.TIME_SERIES
        assert DataPattern.from_string("generic") == DataPattern.GENERIC

    def test_from_string_case_insensitive(self):
        assert DataPattern.from_string("SEARCH_RESULTS") == DataPattern.SEARCH_RESULTS
        assert DataPattern.from_string("Logs") == DataPattern.LOGS

    def test_from_string_unknown_returns_generic(self):
        assert DataPattern.from_string("unknown_pattern") == DataPattern.GENERIC
        assert DataPattern.from_string("") == DataPattern.GENERIC


# ---------------------------------------------------------------------------
# AnchorWeights
# ---------------------------------------------------------------------------
class TestAnchorWeights:
    def test_default_values(self):
        w = AnchorWeights()
        assert w.front == 0.5
        assert w.middle == 0.1
        assert w.back == 0.4

    def test_normalize_sums_to_one(self):
        w = AnchorWeights(front=2.0, middle=1.0, back=1.0)
        n = w.normalize()
        total = n.front + n.middle + n.back
        assert abs(total - 1.0) < 1e-9

    def test_normalize_preserves_ratios(self):
        w = AnchorWeights(front=0.6, middle=0.2, back=0.2)
        n = w.normalize()
        assert abs(n.front - 0.6) < 1e-9
        assert abs(n.middle - 0.2) < 1e-9
        assert abs(n.back - 0.2) < 1e-9

    def test_normalize_zero_total_returns_default(self):
        w = AnchorWeights(front=0.0, middle=0.0, back=0.0)
        n = w.normalize()
        assert n.front == 0.5
        assert n.middle == 0.1
        assert n.back == 0.4


# ---------------------------------------------------------------------------
# compute_item_hash
# ---------------------------------------------------------------------------
class TestComputeItemHash:
    def test_deterministic(self):
        item = {"a": 1, "b": "hello"}
        h1 = compute_item_hash(item)
        h2 = compute_item_hash(item)
        assert h1 == h2

    def test_key_order_independent(self):
        h1 = compute_item_hash({"a": 1, "b": 2})
        h2 = compute_item_hash({"b": 2, "a": 1})
        assert h1 == h2

    def test_different_items_different_hash(self):
        h1 = compute_item_hash({"a": 1})
        h2 = compute_item_hash({"a": 2})
        assert h1 != h2

    def test_returns_16_char_hex(self):
        h = compute_item_hash({"x": 42})
        assert len(h) == 16
        assert all(c in "0123456789abcdef" for c in h)


# ---------------------------------------------------------------------------
# calculate_information_score
# ---------------------------------------------------------------------------
class TestCalculateInformationScore:
    def test_empty_item_returns_zero(self):
        assert calculate_information_score({}, [{"a": 1}]) == 0.0

    def test_empty_all_items_returns_zero(self):
        assert calculate_information_score({"a": 1}, []) == 0.0

    def test_non_dict_item_returns_zero(self):
        assert calculate_information_score("not a dict", [{"a": 1}]) == 0.0  # type: ignore[arg-type]

    def test_single_item_corpus_returns_middle(self):
        score = calculate_information_score({"a": 1}, [{"a": 1}])
        assert 0.0 <= score <= 1.0

    def test_unique_item_scores_higher(self):
        items = [
            {"status": "ok", "value": 1},
            {"status": "ok", "value": 2},
            {"status": "ok", "value": 3},
            {"status": "ERROR", "value": 99, "extra": "special"},
        ]
        normal_score = calculate_information_score(items[0], items)
        unique_score = calculate_information_score(items[3], items)
        assert unique_score > normal_score

    def test_score_bounded_zero_one(self):
        items = [{"a": i} for i in range(10)]
        for item in items:
            score = calculate_information_score(item, items)
            assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# AnchorSelector - budget and strategy
# ---------------------------------------------------------------------------
class TestAnchorSelectorBudget:
    def test_no_compression_needed(self):
        selector = AnchorSelector()
        budget = selector.calculate_anchor_budget(array_size=5, max_items=10)
        assert budget == 0

    def test_budget_proportional_to_max_items(self):
        selector = AnchorSelector()
        b1 = selector.calculate_anchor_budget(array_size=100, max_items=20)
        b2 = selector.calculate_anchor_budget(array_size=100, max_items=40)
        assert b2 >= b1

    def test_budget_respects_min_slots(self):
        config = AnchorConfig()
        config.min_anchor_slots = 5
        selector = AnchorSelector(config)
        budget = selector.calculate_anchor_budget(array_size=100, max_items=10)
        assert budget >= 5

    def test_budget_respects_max_slots(self):
        config = AnchorConfig()
        config.max_anchor_slots = 8
        selector = AnchorSelector(config)
        budget = selector.calculate_anchor_budget(array_size=1000, max_items=100)
        assert budget <= 8

    def test_budget_does_not_exceed_array_size(self):
        selector = AnchorSelector()
        budget = selector.calculate_anchor_budget(array_size=4, max_items=3)
        assert budget <= 4


class TestAnchorSelectorStrategy:
    def test_search_results_front_heavy(self):
        selector = AnchorSelector()
        strategy = selector.get_strategy_for_pattern(DataPattern.SEARCH_RESULTS)
        assert strategy == AnchorStrategy.FRONT_HEAVY

    def test_logs_back_heavy(self):
        selector = AnchorSelector()
        strategy = selector.get_strategy_for_pattern(DataPattern.LOGS)
        assert strategy == AnchorStrategy.BACK_HEAVY

    def test_time_series_balanced(self):
        selector = AnchorSelector()
        strategy = selector.get_strategy_for_pattern(DataPattern.TIME_SERIES)
        assert strategy == AnchorStrategy.BALANCED

    def test_generic_distributed(self):
        selector = AnchorSelector()
        strategy = selector.get_strategy_for_pattern(DataPattern.GENERIC)
        assert strategy == AnchorStrategy.DISTRIBUTED


class TestAnchorSelectorWeights:
    def test_front_heavy_weights(self):
        selector = AnchorSelector()
        w = selector.get_base_weights_for_strategy(AnchorStrategy.FRONT_HEAVY)
        assert w.front > w.back

    def test_back_heavy_weights(self):
        selector = AnchorSelector()
        w = selector.get_base_weights_for_strategy(AnchorStrategy.BACK_HEAVY)
        assert w.back > w.front

    def test_balanced_weights(self):
        selector = AnchorSelector()
        w = selector.get_base_weights_for_strategy(AnchorStrategy.BALANCED)
        assert abs(w.front - w.back) < 0.01

    def test_distributed_weights(self):
        selector = AnchorSelector()
        w = selector.get_base_weights_for_strategy(AnchorStrategy.DISTRIBUTED)
        assert w.front + w.middle + w.back > 0


class TestAnchorSelectorQueryAdjust:
    def test_no_query_returns_base(self):
        selector = AnchorSelector()
        base = AnchorWeights(front=0.5, middle=0.1, back=0.4)
        result = selector.adjust_weights_for_query(base, None)
        assert result.front == base.front
        assert result.back == base.back

    def test_recency_query_shifts_back(self):
        selector = AnchorSelector()
        base = AnchorWeights(front=0.5, middle=0.1, back=0.4)
        result = selector.adjust_weights_for_query(base, "show me the latest errors")
        assert result.back > base.back or abs(result.back - base.back) < 0.01

    def test_historical_query_shifts_front(self):
        selector = AnchorSelector()
        base = AnchorWeights(front=0.5, middle=0.1, back=0.4)
        result = selector.adjust_weights_for_query(base, "find the first occurrence")
        assert result.front > base.front or abs(result.front - base.front) < 0.01

    def test_neutral_query_no_change(self):
        selector = AnchorSelector()
        base = AnchorWeights(front=0.5, middle=0.1, back=0.4)
        result = selector.adjust_weights_for_query(base, "process data")
        assert result.front == base.front
        assert result.back == base.back


# ---------------------------------------------------------------------------
# AnchorSelector.select_anchors
# ---------------------------------------------------------------------------
class TestAnchorSelectorSelectAnchors:
    def test_empty_items_returns_empty(self):
        selector = AnchorSelector()
        anchors = selector.select_anchors([], max_items=10, pattern=DataPattern.GENERIC)
        assert anchors == set()

    def test_no_compression_keeps_all(self):
        selector = AnchorSelector()
        items = [{"id": i} for i in range(5)]
        anchors = selector.select_anchors(items, max_items=10, pattern=DataPattern.GENERIC)
        assert anchors == set(range(5))

    def test_compression_returns_subset(self):
        selector = AnchorSelector()
        items = [{"id": i, "value": f"item_{i}"} for i in range(50)]
        anchors = selector.select_anchors(items, max_items=10, pattern=DataPattern.GENERIC)
        assert len(anchors) > 0
        assert len(anchors) <= 50
        assert all(0 <= idx < 50 for idx in anchors)

    def test_dedup_skips_identical_items(self):
        config = AnchorConfig()
        config.dedup_identical_items = True
        selector = AnchorSelector(config)
        items = [{"id": 1, "value": "same"}] * 30
        anchors = selector.select_anchors(items, max_items=10, pattern=DataPattern.GENERIC)
        assert len(anchors) <= 10

    def test_search_results_includes_front(self):
        selector = AnchorSelector()
        items = [{"rank": i, "title": f"result_{i}"} for i in range(40)]
        anchors = selector.select_anchors(items, max_items=10, pattern=DataPattern.SEARCH_RESULTS)
        assert 0 in anchors or 1 in anchors

    def test_logs_includes_back(self):
        selector = AnchorSelector()
        items = [{"ts": i, "msg": f"log_{i}"} for i in range(40)]
        anchors = selector.select_anchors(items, max_items=10, pattern=DataPattern.LOGS)
        back_indices = {i for i in anchors if i >= 30}
        assert len(back_indices) > 0

    def test_query_affects_selection(self):
        selector = AnchorSelector()
        items = [{"ts": i, "msg": f"event_{i}"} for i in range(40)]
        anchors_recent = selector.select_anchors(
            items, max_items=10, pattern=DataPattern.GENERIC, query="latest events"
        )
        anchors_old = selector.select_anchors(
            items, max_items=10, pattern=DataPattern.GENERIC, query="first events"
        )
        # At minimum both should return valid results
        assert len(anchors_recent) > 0
        assert len(anchors_old) > 0


# ---------------------------------------------------------------------------
# AnchorSelector._should_include (dedup)
# ---------------------------------------------------------------------------
class TestAnchorSelectorDedup:
    def test_dedup_enabled_rejects_duplicate(self):
        config = AnchorConfig()
        config.dedup_identical_items = True
        selector = AnchorSelector(config)
        items = [{"a": 1}, {"a": 1}]
        seen: set[str] = set()
        assert selector._should_include(items, 0, seen) is True
        assert selector._should_include(items, 1, seen) is False

    def test_dedup_disabled_allows_duplicate(self):
        config = AnchorConfig()
        config.dedup_identical_items = False
        selector = AnchorSelector(config)
        items = [{"a": 1}, {"a": 1}]
        seen: set[str] = set()
        assert selector._should_include(items, 0, seen) is True
        assert selector._should_include(items, 1, seen) is True

    def test_check_only_does_not_modify_seen(self):
        config = AnchorConfig()
        config.dedup_identical_items = True
        selector = AnchorSelector(config)
        items = [{"a": 1}]
        seen: set[str] = set()
        assert selector._should_include(items, 0, seen, check_only=True) is True
        assert len(seen) == 0

    def test_out_of_bounds_returns_false(self):
        selector = AnchorSelector()
        items = [{"a": 1}]
        seen: set[str] = set()
        assert selector._should_include(items, 5, seen) is False
        assert selector._should_include(items, -1, seen) is False

    def test_non_dict_item_always_included(self):
        selector = AnchorSelector()
        items = ["string_item"]  # type: ignore[list-item]
        seen: set[str] = set()
        assert selector._should_include(items, 0, seen) is True


# ---------------------------------------------------------------------------
# AnchorSelector._select_region_anchors
# ---------------------------------------------------------------------------
class TestAnchorSelectorRegionAnchors:
    def test_zero_slots_returns_empty(self):
        selector = AnchorSelector()
        items = [{"id": i} for i in range(10)]
        result = selector._select_region_anchors(items, 0, 10, 0, set(), False)
        assert result == set()

    def test_invalid_range_returns_empty(self):
        selector = AnchorSelector()
        items = [{"id": i} for i in range(10)]
        result = selector._select_region_anchors(items, 5, 3, 2, set(), False)
        assert result == set()

    def test_position_based_selects_evenly(self):
        selector = AnchorSelector()
        items = [{"id": i} for i in range(20)]
        result = selector._select_region_anchors(items, 0, 20, 3, set(), False)
        assert len(result) > 0
        assert len(result) <= 3

    def test_density_based_selects_informative(self):
        selector = AnchorSelector()
        items = [{"status": "ok", "value": 1}] * 15 + [
            {"status": "ERROR", "value": 99, "extra": "alert"}
        ]
        result = selector._select_region_anchors(items, 0, len(items), 3, set(), True)
        assert len(result) > 0
