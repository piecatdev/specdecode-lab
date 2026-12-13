import pytest

from scripts.report_tiled import check_shadow, paired_ratio, summarize
from scripts.report_shadow import summarize as shadow_summary


def fixture():
    modes = ["stock", "reuse_tiled", "reuse_tiled_shadow"]
    meta = {"prompt_tokens": {"p": [9]}, "modes": modes, "dtype": "native",
            "repeats": 1, "max_tokens": 3, "eos_ids": [99]}
    t = {"draft_tokens": [2], "accepted": 1, "drafted": 1, "output_start": 1, "emitted": 2}
    shadow = dict(t, shadow_draft_tokens=[2], shadow_pending_token=1,
                  shadow_audited=True, shadow_cache_exact=True, shadow_cache_max_abs=0.,
                  shadow_first_decision_difference=None, shadow_block_accepted=1)
    rows = [{"id": "p", "category": "copy", "repeat": 0, "mode": mode,
             "tokens": [1, 2, 3], "trace": trace, "seconds": seconds,
             "token_parity": True, "stop": "length", "ttft_seconds": .1,
             "peak_memory_bytes": 1} for mode, seconds, trace in
            zip(modes, [2., 1., 4.], [[], [t], [shadow]], strict=True)]
    return rows, meta


def test_tiled_reports_support_a_standalone_candidate_pair():
    rows, meta = fixture()
    result = summarize(rows, meta)
    assert result["observed_parity_pass"]
    assert result["methods"]["reuse_tiled"]["vs_stock"]["ratio"] == 2.
    assert result["shadow"]["positions"] == 2
    assert shadow_summary(rows)["reuse_tiled_shadow_diagnostics"]["audited_blocks"] == 1
    rows[-1]["trace"][0]["shadow_cache_exact"] = None
    assert not summarize(rows, meta)["observed_parity_pass"]
    with pytest.raises(ValueError, match="duplicate"):
        summarize(rows + [rows[-1]], meta)


@pytest.mark.parametrize("change", [{"shadow_audited": False}, {"shadow_draft_tokens": [4]},
                                     {"shadow_pending_token": 8}, {"output_start": 0}])
def test_shadow_schedule_must_match_direct(change):
    rows, _ = fixture()
    rows[-1]["trace"][0].update(change)
    with pytest.raises(ValueError, match="schedule"):
        check_shadow(*rows[1:])


def test_ratio_keeps_repeats_and_prompt_pairs_together():
    times = {"a": {"stock": [2., 4.], "test": [2., 1.]},
             "b": {"stock": [5., 1.], "test": [1., 2.]}}
    assert paired_ratio(times, "stock", "test", times) == {"ratio": 2., "interval": [2., 2.]}
