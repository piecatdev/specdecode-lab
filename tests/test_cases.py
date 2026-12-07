import pytest

from specdecode.cases import select_shadow_case


def fixture():
    metadata = {"prompt_tokens": {"a": [9, 8]}}
    rows = [
        {"id": "a", "repeat": 0, "mode": "stock", "tokens": [1, 2, 3, 4]},
        {"id": "a", "repeat": 0, "mode": "fixed8_shadow", "tokens": [1, 2, 3, 4], "trace": [
            {"output_start": 1, "drafted": 2, "shadow_audited": True,
             "shadow_pending_token": 1, "shadow_draft_tokens": [2, 3],
             "shadow_first_decision_difference": None, "shadow_cache_exact": False},
            {"output_start": 3, "drafted": 1, "shadow_audited": True,
             "shadow_pending_token": 3, "shadow_draft_tokens": [4],
             "shadow_first_decision_difference": 0, "shadow_cache_exact": True},
        ]},
    ]
    return rows, metadata


def test_selects_first_live_cache_or_decision_counterexample():
    rows, metadata = fixture()
    cache = select_shadow_case(rows, metadata, "cache")
    assert (cache["offset"], cache["pending"], cache["draft"]) == (1, 1, [2, 3])
    assert select_shadow_case(rows, metadata, "either")["round"] == 0
    assert select_shadow_case(rows, metadata, "decision")["round"] == 1


def test_rejects_bad_trace_and_skips_changed_stock_prefix():
    rows, metadata = fixture()
    rows[1]["trace"][0]["shadow_pending_token"] = 99
    with pytest.raises(ValueError, match="pending token"):
        select_shadow_case(rows, metadata, "cache")
    rows[1]["tokens"][0] = 9
    with pytest.raises(ValueError, match="No replayable"):
        select_shadow_case(rows, metadata, "cache")


def test_requires_exact_proposal_record():
    rows, metadata = fixture()
    del rows[1]["trace"][0]["shadow_draft_tokens"]
    with pytest.raises(ValueError, match="lacks draft tokens"):
        select_shadow_case(rows, metadata)
