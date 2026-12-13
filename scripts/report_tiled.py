"""Audit a paired tiled-verifier campaign and write a compact timing report."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

CANDIDATE = "reuse_tiled"
SHADOW = CANDIDATE + "_shadow"
DRAWS = 20_000
SEED = 20261213


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_ratio(times, baseline, candidate, ids):
    """Resample prompt clusters, keeping paired trials and all repeats together."""
    pairs = [(sum(times[i][baseline]), sum(times[i][candidate])) for i in sorted(ids)]

    def ratio(sample):
        return sum(a for a, _ in sample) / sum(b for _, b in sample)

    rng = random.Random(SEED)
    boot = sorted(ratio(rng.choices(pairs, k=len(pairs))) for _ in range(DRAWS))
    return {"ratio": ratio(pairs), "interval": [boot[DRAWS // 40 - 1], boot[-DRAWS // 40 - 1]]}


def check_shadow(direct, shadow):
    """Check that the shadow actually audited the direct proposal schedule."""
    outcome = Counter()
    offset = 1
    for a, b in zip(direct["trace"], shadow["trace"], strict=True):
        draft = a["draft_tokens"]
        accepted = a["accepted"]
        if (a["output_start"] != offset or a["drafted"] != len(draft)
                or a["emitted"] != accepted + 1 or not 0 <= accepted <= len(draft)
                or draft[:accepted] != direct["tokens"][offset:offset+accepted]):
            raise ValueError("Invalid candidate trace")
        if (b["output_start"] != offset or b["shadow_draft_tokens"] != draft
                or b["shadow_pending_token"] != direct["tokens"][offset-1]
                or b["accepted"] != accepted or b["emitted"] != accepted + 1
                or b["drafted"] != len(draft) or b["shadow_audited"] != bool(draft)):
            raise ValueError("Shadow schedule does not match candidate")
        offset += accepted + 1
        if not draft:
            continue
        outcome["audited"] += 1
        outcome["positions"] += accepted + 1
        outcome["cache_failures"] += b["shadow_cache_exact"] is not True
        outcome["decision_failures"] += (b["shadow_first_decision_difference"] is not None
                                         or b["shadow_block_accepted"] != accepted)
    if offset != len(direct["tokens"]):
        raise ValueError("Missing or extra candidate rounds")
    return outcome


def summarize(rows, metadata):
    modes = metadata["modes"]
    ids = sorted(metadata["prompt_tokens"])
    repeats = range(metadata["repeats"])
    if not ids or not repeats or not {"stock", CANDIDATE, SHADOW} <= set(modes):
        raise ValueError("Expected paired stock, reuse_tiled and reuse_tiled_shadow")
    index = {(r["id"], r["repeat"], r["mode"]): r for r in rows}
    keys = {(i, j, m) for i in ids for j in repeats for m in modes}
    if set(index) != keys or len(index) != len(rows):
        raise ValueError("Incomplete, duplicate, or unexpected rows")
    category = {i: index[i, 0, "stock"]["category"] for i in ids}
    times = {i: {m: [index[i, j, m]["seconds"] for j in repeats] for m in modes} for i in ids}
    output_hashes = {}
    stops = Counter()
    diagnostics = Counter()
    parity = Counter()
    eos = set(metadata["eos_ids"])
    for i in ids:
        output_hashes[i] = []
        for j in repeats:
            ref = index[i, j, "stock"]["tokens"]
            output_hashes[i].append(hashlib.sha256(json.dumps(ref).encode()).hexdigest())
            for m in modes:
                r = index[i, j, m]
                tokens = r["tokens"]
                if (r["category"] != category[i] or not 0 < len(tokens) <= metadata["max_tokens"]
                        or not math.isfinite(r["seconds"]) or not r["seconds"] >= r["ttft_seconds"] > 0
                        or r["token_parity"] != (tokens == ref)):
                    raise ValueError("Invalid metadata, timings, tokens or parity flag")
                stop = "eos" if tokens[-1] in eos else "length"
                if (r["stop"] != stop or eos.intersection(tokens[:-1])
                        or stop == "length" and len(tokens) != metadata["max_tokens"]):
                    raise ValueError("Invalid EOS or length termination")
                parity[m] += tokens == ref
            direct = index[i, j, CANDIDATE]
            stops[direct["stop"]] += 1
            diagnostics.update(check_shadow(direct, index[i, j, SHADOW]))

    runs = len(ids) * len(repeats)
    totals = {m: sum(sum(times[i][m]) for i in ids) for m in modes}
    summaries = {}
    for m in modes:
        group = [r for r in rows if r["mode"] == m]
        rounds = [t for r in group for t in r["trace"]]
        full = [t["verify_seconds"] for t in rounds if t["drafted"] == 8]
        summaries[m] = {
            "parity": parity[m], "seconds": totals[m],
            "tokens_per_second": sum(len(r["tokens"]) for r in group) / totals[m],
            "median_ttft_ms": 1000 * statistics.median(r["ttft_seconds"] for r in group),
            "peak_memory_bytes": max(r["peak_memory_bytes"] for r in group),
            "rounds": len(rounds), "accepted": sum(t["accepted"] for t in rounds),
            "drafted": sum(t["drafted"] for t in rounds),
            "width8_median_ms": 1000 * statistics.median(full) if full else None,
        }
        if not m.endswith("_shadow") and m != "stock":
            summaries[m]["vs_stock"] = paired_ratio(times, "stock", m, ids)
    passed = (parity[CANDIDATE] == parity[SHADOW] == runs and diagnostics["audited"] > 0
              and not diagnostics["cache_failures"] and not diagnostics["decision_failures"])
    comparisons = {m: paired_ratio(times, m, CANDIDATE, ids) for m in modes
                   if m not in (CANDIDATE, SHADOW, "stock") and not m.endswith("_shadow")}
    by_category = {}
    for c in sorted(set(category.values())):
        subset = [i for i in ids if category[i] == c]
        by_category[c] = {m: sum(sum(times[i]["stock"]) for i in subset)
                          / sum(sum(times[i][m]) for i in subset)
                          for m in modes if not m.endswith("_shadow") and m != "stock"}
    by_repeat = [sum(times[i]["stock"][j] for i in ids) /
                 sum(times[i][CANDIDATE][j] for i in ids) for j in repeats]
    host = [r[side] for r in rows for side in ("host_before", "host_after") if side in r]
    return {
        "dtype": metadata["dtype"], "runs_per_mode": runs, "max_tokens": metadata["max_tokens"],
        "observed_parity_pass": passed, "shadow": dict(diagnostics), "stops": dict(stops),
        "methods": summaries, "candidate_vs_controls": comparisons,
        "stock_over_candidate_by_repeat": by_repeat, "speedup_by_category": by_category,
        "slower_than_stock": [i for i in ids if sum(times[i]["stock"]) < sum(times[i][CANDIDATE])],
        "host_samples": len(host), "thermal_states": dict(Counter(str(h["thermal_state"]) for h in host)),
        "ac_samples": sum(h["ac_power"] for h in host),
        "bootstrap": {"paired_prompt_clusters": DRAWS, "seed": SEED},
        "prompts": {i: {"category": category[i], "seconds": times[i],
                        "stock_token_sha256": output_hashes[i],
                        "token_counts": [len(index[i, j, "stock"]["tokens"]) for j in repeats]}
                    for i in ids},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    base = args.directory
    meta = json.loads((base / "metadata.json").read_text())
    for name, digest in meta["sources_sha256"].items():
        if sha(base / "source" / name) != digest:
            parser.error(f"Changed source snapshot {name}")
    if args.lock:
        lock = json.loads(args.lock.read_text())
        config = lock["runs"][meta["dtype"]]
        if (any(meta[k] != v for k, v in config.items())
                or meta["suite_sha256"] != lock["suite_sha256"]
                or sha(base / "source" / lock["suite"]) != lock["suite_sha256"]
                or sorted(meta["prompt_tokens"]) != sorted(lock["ids"])
                or any(meta["sources_sha256"][k] != v for k, v in lock["sources"].items())
                or meta["model"] != lock["model"]):
            parser.error("Run differs from the frozen protocol")
    rows = [json.loads(line) for line in (base / "raw.jsonl").read_text().splitlines()]
    result = summarize(rows, meta)
    result["provenance"] = {
        "device": meta["device"]["device_name"], "packages": meta["packages"],
        "suite_sha256": meta["suite_sha256"], "metadata_sha256": sha(base / "metadata.json"),
        "raw_sha256": sha(base / "raw.jsonl"), "lock_sha256": sha(args.lock) if args.lock else None,
    }
    output = args.output or base / "tiled.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "prompts"}, indent=2))
    if not result["observed_parity_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
