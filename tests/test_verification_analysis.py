"""Check denominators and paired-block integrity without requiring Metal."""

import pytest

from scripts.analyze_verification import summarize
from scripts.summarize_profile import summarize as summarize_profile


def test_observed_width_uses_actual_draft_and_emitted_tokens():
    trace = [
        {"drafted": 2, "accepted": 1, "emitted": 2, "verify_seconds": .02, "seconds": .03},
        {"drafted": 2, "accepted": 0, "emitted": 1, "verify_seconds": .04, "seconds": .05},
        {"drafted": 0, "accepted": 0, "emitted": 1, "verify_seconds": .01, "seconds": .02},
    ]
    rows = [{"mode": "adaptive", "id": "one", "trace": trace}]
    result = summarize(rows)
    assert len(result) == 1
    assert result[0]["actual_width"] == 2
    assert result[0]["acceptance_fraction"] == .25
    assert result[0]["mean_emitted_per_round"] == 1.5
    assert result[0]["verify_ms_per_emitted_token"] == pytest.approx(20)


def test_profile_requires_all_widths_for_each_paired_prefix():
    rows = [dict(id="p", offset=8, repeat=0, width=w, seconds=.01*(w+1),
                 first_prediction_matches_stock=True, block_predictions_match_stock=True)
            for w in (0, 1, 2, 4, 8)]
    result = summarize_profile(rows)
    assert [r["width"] for r in result] == [0, 1, 2, 4, 8]
    assert result[-1]["median_cost_ratio_vs_ordinary"] == pytest.approx(9)
    with pytest.raises(ValueError, match="Incomplete"):
        summarize_profile(rows[:-1])
