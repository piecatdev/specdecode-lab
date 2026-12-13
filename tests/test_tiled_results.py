"""Recompute the aggregate comparisons from compact, GPU-free timing records."""

import hashlib
import json
from pathlib import Path

import pytest

from scripts.report_tiled import paired_ratio

LOCK = Path("benchmarks/tiled-02.lock.json")


@pytest.mark.parametrize("filename, dtype", [("bf16", "native"), ("fp32", "float32")])
def test_frozen_tiled_results(filename, dtype):
    lock = json.loads(LOCK.read_text())
    suite = Path(lock["suite"])
    rows = [json.loads(line) for line in suite.read_text().splitlines()]
    result = json.loads(Path(f"results/tiled-02/{filename}.json").read_text())
    config = lock["runs"][dtype]
    assert result["provenance"]["lock_sha256"] == hashlib.sha256(LOCK.read_bytes()).hexdigest()
    assert result["provenance"]["suite_sha256"] == lock["suite_sha256"] == hashlib.sha256(suite.read_bytes()).hexdigest()
    assert result["dtype"] == dtype
    assert result["max_tokens"] == config["max_tokens"]
    assert result["runs_per_mode"] == len(rows) * config["repeats"]
    assert set(lock["ids"]) == set(result["prompts"]) == {r["id"] for r in rows}
    assert set(config["modes"]) == set(result["methods"])
    times = {key: value["seconds"] for key, value in result["prompts"].items()}
    assert all(len(trials) == config["repeats"] for modes in times.values() for trials in modes.values())
    for mode, record in result["methods"].items():
        assert record["seconds"] == pytest.approx(sum(sum(m[mode]) for m in times.values()))
        if "vs_stock" in record:
            assert record["vs_stock"] == paired_ratio(times, "stock", mode, times)
    for control, comparison in result["candidate_vs_controls"].items():
        assert comparison == paired_ratio(times, control, "reuse_tiled", times)
    assert sum(result["stops"].values()) == result["runs_per_mode"]
    assert result["host_samples"] == 2 * result["runs_per_mode"] * len(config["modes"])
    assert result["observed_parity_pass"] == (
        result["methods"]["reuse_tiled"]["parity"]
        == result["methods"]["reuse_tiled_shadow"]["parity"] == result["runs_per_mode"]
        and result["shadow"]["audited"] > 0
        and result["shadow"]["decision_failures"] == result["shadow"]["cache_failures"] == 0
    )


@pytest.mark.parametrize("filename", ["bf16", "fp32"])
def test_extended_results_cover_every_capped_prompt(filename):
    directory = Path("results/tiled-02")
    main = json.loads((directory / f"{filename}.json").read_text())
    extended = json.loads((directory / f"{filename}-caps.json").read_text())
    capped = {key for key, prompt in main["prompts"].items()
              if main["max_tokens"] in prompt["token_counts"]}
    assert set(extended["prompts"]) == capped
    assert extended["observed_parity_pass"]
    assert extended["dtype"] == main["dtype"]
    assert extended["max_tokens"] == 768
    assert extended["runs_per_mode"] == len(capped)
    assert sum(extended["stops"].values()) == len(capped)
    suite = Path("benchmarks/tiled-02.jsonl")
    selected = "".join(line for line in suite.read_text().splitlines(keepends=True)
                       if json.loads(line)["id"] in capped)
    assert extended["provenance"]["suite_sha256"] == hashlib.sha256(selected.encode()).hexdigest()


def test_legacy_replay_covers_the_old_bf16_counterexamples():
    legacy = json.loads(Path("results/tiled-02/legacy.json").read_text())
    first = json.loads(Path("results/bf16/audit.json").read_text())
    second = json.loads(Path("results/figure-data/bf16-holdout.json").read_text())["audit"]
    failed = {r[0] for audit in (first, second) for r in audit["failed_cases"]}
    assert len(failed) == 5
    assert failed <= set(legacy["prompts"])
    assert legacy["observed_parity_pass"]
    assert legacy["runs_per_mode"] == len(legacy["prompts"]) == 22
    assert legacy["provenance"]["suite_sha256"] == hashlib.sha256(
        Path("benchmarks/prompts.jsonl").read_bytes()).hexdigest()
    for line in Path("results/bf16/raw.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["mode"] == "stock":
            digest = hashlib.sha256(json.dumps(row["tokens"]).encode()).hexdigest()
            assert legacy["prompts"][row["id"]]["stock_token_sha256"] == [digest]
