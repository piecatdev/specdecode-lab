import pytest

from scripts.report_bf16_campaign import analyze_run


def test_campaign_recomputes_parity_and_separates_cache_differences():
    metadata = {"dtype": "native", "repeats": 1, "prompt_tokens": {"p": [1]},
                "modes": ["stock", "plain", "fixed8_shadow"]}
    rows = [
        {"id": "p", "repeat": 0, "mode": "stock", "tokens": [2, 3], "seconds": 2., "trace": []},
        {"id": "p", "repeat": 0, "mode": "plain", "tokens": [2, 3], "seconds": 2.2,
         "trace": [{"drafted": 0, "verify_seconds": .02}]},
        {"id": "p", "repeat": 0, "mode": "fixed8_shadow", "tokens": [2, 3], "seconds": 3.,
         "trace": [{"drafted": 8, "emitted": 2, "verify_seconds": .1,
                    "shadow_audited": True, "shadow_cache_exact": False,
                    "shadow_first_decision_difference": None}]},
    ]
    result = analyze_run(rows, metadata)
    assert result["fixed8_shadow"]["parity"] == 1
    assert result["fixed8_shadow"]["cache_disagreements"] == 1
    assert result["ordinary_median_seconds"] == .02
    assert result["fixed8_shadow"]["width8_mean_emitted"] == 2
    with pytest.raises(ValueError, match="duplicate"):
        analyze_run(rows + [rows[-1]], metadata)
