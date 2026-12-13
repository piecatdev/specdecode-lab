import pytest

from scripts.gpu_worker import validate


def job():
    return {"name": "trial-01", "modes": ["stock", "plain", "fixed8", "fixed8_shadow"],
            "repeats": 1, "max_tokens": 96, "split": "evaluation"}


def test_accepts_pinned_bf16_job():
    assert validate(job())["name"] == "trial-01"


@pytest.mark.parametrize("change", [
    {"name": "../../escape"}, {"name": "bad_name"},
    {"modes": ["stock", "plain", "fixed8", "fixed8_shadow", "shell"]},
    {"modes": ["stock", "plain", "fixed8", "fixed8"]},
    {"repeats": True}, {"max_tokens": 100000}, {"split": "all"},
])
def test_rejects_unsafe_or_unbounded_jobs(change):
    candidate = job() | change
    with pytest.raises(ValueError):
        validate(candidate)


def test_worker_allows_paired_tiled_candidates():
    candidate = job()
    candidate["modes"].extend(["fixed8_tiled", "fixed8_tiled_shadow",
                               "reuse_tiled", "reuse_tiled_shadow"])
    assert validate(candidate) == candidate
