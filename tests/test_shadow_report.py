"""The shadow report must keep token parity separate from cache equivalence."""

from scripts.report_shadow import summarize


def test_cache_mismatch_is_counted_even_if_tokens_match():
    rows = []
    for mode in ("stock", "plain", "fixed8", "fixed8_shadow"):
        trace = []
        if mode == "fixed8_shadow":
            trace = [{"shadow_audited": True, "shadow_first_decision_difference": None,
                      "shadow_cache_exact": False, "shadow_cache_max_abs": .125}]
        rows.append({"mode": mode, "id": "example", "seconds": 1.,
                     "token_parity": True, "trace": trace})
    result = summarize(rows)
    assert result["fixed8_shadow"]["parity_pass"] == 1
    assert result["shadow_diagnostics"]["block_decision_disagreements"] == 0
    assert result["shadow_diagnostics"]["block_cache_disagreements"] == 1


def test_stable_shadow_cache_is_reported_separately():
    rows = []
    for mode in ("stock", "plain", "fixed8", "fixed8_shadow", "fixed8_stable", "fixed8_stable_shadow", "fixed8_projected", "fixed8_projected_shadow", "fixed8_wavefront", "fixed8_wavefront_shadow"):
        trace = []
        if mode.endswith("_shadow"):
            trace = [{"shadow_audited": True, "shadow_first_decision_difference": None,
                      "shadow_cache_exact": mode != "fixed8_shadow",
                      "shadow_cache_max_abs": 0 if mode != "fixed8_shadow" else .125}]
        rows.append({"mode": mode, "id": "example", "seconds": 1.,
                     "token_parity": True, "trace": trace})
    result = summarize(rows)
    assert result["fixed8_shadow_diagnostics"]["block_cache_disagreements"] == 1
    assert result["fixed8_stable_shadow_diagnostics"]["block_cache_disagreements"] == 0
    assert result["fixed8_projected_shadow_diagnostics"]["block_cache_disagreements"] == 0
    assert result["fixed8_wavefront_shadow_diagnostics"]["block_cache_disagreements"] == 0
