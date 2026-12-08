"""S1/S2 experiment runner; actual CUDA training and DEV evaluation only.

Uses the unchanged exercise trainer. Output must be a separate Drive directory.
No held-out access, protocol changes, commits or pushes are performed here.
Run --action run on Colab; --action report replays existing evidence on CPU.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rlvr.evidence import (read_json, read_jsonl, sha256, validate_coverage,
                           verify_files, write_json)
from rlvr.metrics import paired_bootstrap, summarize
from rlvr.objectives import group_advantages
from rlvr.profiles import reward_setup
from rlvr.prompting import DECODING, MODEL, REVISION
from rlvr.verifiers import parse_final_line, verify_final_line, weak_verifier
from rlvr.hacking import false_positive_rates

EXPERIMENTS = {
    "s1_weak": {"variant": "weak", "checkpoint": "weak", "extra": []},
    "s2_online": {"variant": "grpo", "checkpoint": "online_sampling",
                  "extra": ["--override", "configs/ablation/online_sampling.yaml"]},
}


def command(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True)


def source_hashes():
    paths = [Path("gpu/run.py"), Path("gpu/generation.py"), Path("gpu/dynamic_sampling.py"),
             Path("configs/ablation/online_sampling.yaml")]
    paths += sorted(Path("rlvr").glob("*.py"))
    return {p.as_posix(): sha256(p) for p in paths}


def scored(rows, verifier="strict"):
    return [row | {"formatted": parse_final_line(row["text"]) is not None,
                   "correct": int(verify_final_line(row["text"], row["answer"], row["truncated"])
                                  if verifier == "strict" else
                                  weak_verifier(row["text"], row["answer"]))} for row in rows]


def id_rates(rows, verifier="strict"):
    groups = defaultdict(list)
    for row in scored(rows, verifier):
        if not row["greedy"]:
            groups[row["id"]].append(row["correct"])
    return {key: sum(values) / len(values) for key, values in groups.items()}


def sampling_counts(events, generations):
    """Count generated/retained/filled/discarded groups, not update steps."""
    if events is None:
        if generations != 30:
            raise ValueError("Expected 30 generations for the reference 60 updates")
        return {"batches": generations, "rounds": generations,
                "groups_generated": 4 * generations, "groups_used": 4 * generations,
                "signal_kept": None, "zero_std_filled": 0, "groups_discarded": 0}
    if not isinstance(events, list) or len(events) != 30:
        raise ValueError("Expected 30 generation batches for 60 updates")
    totals = dict(batches=0, rounds=0, groups_generated=0, groups_used=0,
                  signal_kept=0, zero_std_filled=0, groups_discarded=0)
    for event in events:
        sizes = event["round_groups"]
        kept, filled = event["kept"], event["filled"]
        generated = event["groups_generated"]
        if (event["need"] != 4 or event["rounds"] != len(sizes)
                or sum(sizes) != generated or any(type(n) is not int or not 1 <= n <= 4 for n in sizes)
                or not 1 <= event["rounds"] <= 3 or len(kept) + len(filled) != 4
                or len(set(kept + filled)) != 4
                or any(type(i) is not int or not 0 <= i < generated for i in kept + filled)):
            raise ValueError("Invalid dynamic sampling event")
        totals["batches"] += 1
        totals["rounds"] += event["rounds"]
        totals["groups_generated"] += generated
        totals["groups_used"] += len(kept) + len(filled)
        totals["signal_kept"] += len(kept)
        totals["zero_std_filled"] += len(filled)
        totals["groups_discarded"] += generated - len(kept) - len(filled)
    if totals["rounds"] != generations:
        raise ValueError("Generation count does not match recorded rounds")
    return totals


def validate_train(run_dir, adapter_root, variant, baseline, online):
    """Validate hashes, matched training controls and every recorded group."""
    from rlvr import rewards
    m = read_json(run_dir / "manifest.json")
    verify_files(run_dir, m["files"])
    meta = m["train"][variant]
    config = meta["config"]
    from rlvr.evidence import json_line
    if hashlib.sha256(json_line(config).encode()).hexdigest() != meta["config_sha256"]:
        raise ValueError("Config hash mismatch")
    if (m["source"] != "own" or m["model"] != MODEL or m["revision"] != REVISION
            or m["decoding"] != DECODING or meta["smoke"] or meta["seed"] != 22
            or config["max_steps"] != 60 or config["num_generations"] != 8
            or meta["data_sha256"] != baseline["data_sha256"]
            or meta["training_ids"] != baseline["training_ids"]):
        raise ValueError("Bonus run is not matched to the original GRPO control")
    # The weak variant changes reward callbacks/weights. The online variant
    # changes only the planner, so all trainer kwargs must match the control.
    ignore = {"output_dir"} | ({"reward_weights"} if variant == "weak" else set())
    if ({k:v for k,v in config.items() if k not in ignore} !=
            {k:v for k,v in baseline["config"].items() if k not in ignore}):
        raise ValueError("Unexpected trainer configuration change")
    if config["reward_weights"] != ([1.0] if variant == "weak" else [1.0, 1.0]):
        raise ValueError("Unexpected reward weights")
    adapter = adapter_root / variant
    verify_files(adapter, meta["adapter_files"])
    if sum((adapter / n).stat().st_size for n in meta["adapter_files"]) > 50_000_000:
        raise ValueError("Adapter exceeds 50 MB")
    logs = read_jsonl(run_dir / f"{variant}_log.jsonl")
    if [r["step"] for r in logs] != list(range(1, 61)):
        raise ValueError("Require exactly 60 consecutive training log steps")
    events = meta.get("dynamic_sampling")
    if online != (events is not None):
        raise ValueError("Dynamic sampling setting differs from planned experiment")
    counts = sampling_counts(events, meta["generations"])
    groups = defaultdict(list)
    for row in read_jsonl(run_dir / f"{variant}_rollouts.jsonl"):
        groups[row["generation"], row["group"]].append(row)
    sizes = ([n for event in events for n in event["round_groups"]] if events else [4] * 30)
    expected = {(g, i) for g, n in enumerate(sizes, 1) for i in range(n)}
    if set(groups) != expected:
        raise ValueError("Missing or extra rollout group")
    names, weights = (["weak_reward"], [1.0]) if variant == "weak" else reward_setup("grpo")
    for group in groups.values():
        group.sort(key=lambda r:r["sample_idx"])
        if (len(group) != 8 or [r["sample_idx"] for r in group] != list(range(8))
                or len({r["id"] for r in group}) != 1
                or group[0]["id"] not in meta["training_ids"]):
            raise ValueError("Invalid rollout group membership")
        kwargs = dict(completions=[[{"content":r["text"]}] for r in group],
                      answer=[r["answer"] for r in group],
                      completion_ids=[r["completion_ids"] for r in group],
                      eos_token_id=meta["eos_token_id"], eos_token_ids=meta["eos_token_ids"], max_len=128)
        components = ({"weak_reward":[weak_verifier(r["text"],r["answer"]) for r in group]}
                      if variant == "weak" else {n:getattr(rewards,n)(**kwargs) for n in names})
        totals = [sum(components[n][i]*w for n,w in zip(names,weights)) for i in range(8)]
        advantages, _ = group_advantages(totals, 8)
        for i,row in enumerate(group):
            if (row["rewards"] != {n:components[n][i] for n in names}
                    or abs(row["reward"]-totals[i]) > 1e-7
                    or abs(row["advantage"]-advantages[i]) > 1e-6):
                raise ValueError("Recorded reward or advantage does not replay")
    counts["observed_zero_std_groups"] = sum(
        max(r["reward"] for r in group)-min(r["reward"] for r in group) <= 1e-6
        for group in groups.values())
    counts["observed_signal_groups"] = len(groups)-counts["observed_zero_std_groups"]
    return m, meta, counts


def generate_dev(run_dir, adapter_root, variant, checkpoint):
    """Generate only dev with the identical frozen revision/prompt/decode."""
    import torch
    from transformers import set_seed
    from gpu.generation import load_model, batches
    from gpu.preflight import inspect
    from gpu.run import update_manifest
    from rlvr.evidence import json_line
    target = run_dir / "dev.jsonl"
    if target.is_file():
        return
    set_seed(DECODING["seed"])
    start = time.monotonic()
    model, tokenizer = load_model("fp16", adapter_root / variant)
    staged = target.with_suffix(".tmp")
    with staged.open("w", encoding="utf-8", newline="\n") as stream:
        for row in batches(model, tokenizer, read_jsonl("results/data/dev.jsonl"),
                           samples=DECODING["n"], temperature=DECODING["temperature"],
                           max_new_tokens=DECODING["max_new_tokens"], batch_size=12,
                           checkpoint=checkpoint, source="own", greedy=True):
            stream.write(json_line(row))
    del model, tokenizer
    torch.cuda.empty_cache()
    staged.replace(target)
    update_manifest(run_dir, [target], generate_entry=("dev", {
        "hardware": inspect("fp16"), "data_sha256": sha256("results/data/dev.jsonl"),
        "decoding": DECODING, "checkpoint": checkpoint, "batch_size": 12,
        "wall_seconds":time.monotonic()-start,
    }))


def report(output):
    baseline_manifest = read_json("results/own/manifest.json")
    baseline = baseline_manifest["train"]["grpo"]
    verify_files("results/own", {"dev.jsonl":baseline_manifest["files"]["dev.jsonl"]})
    tasks = read_jsonl("results/data/dev.jsonl")
    baseline_rows = [r for r in read_jsonl("results/own/dev.jsonl") if r["checkpoint"] == "grpo"]
    validate_coverage(baseline_rows, tasks, "own", checkpoints=("grpo",))
    families = {t["id"]:t["family"] for t in tasks}
    result = {"source":"own", "split":"dev", "seed":22, "model":MODEL,
              "revision":REVISION, "decoding":DECODING,
              "baseline_dev_sha256":baseline_manifest["files"]["dev.jsonl"],
              "baseline_strict":summarize(scored(baseline_rows))["grpo"],
              "bank_fpr":false_positive_rates(read_jsonl("data/hack_bank.jsonl")),
              "bank_sha256":sha256("data/hack_bank.jsonl"), "experiments":{}}
    for key, spec in EXPERIMENTS.items():
        run_dir = output / key / "run"
        adapter_root = output / key / "adapters"
        m, meta, counts = validate_train(run_dir, adapter_root, spec["variant"], baseline, key=="s2_online")
        rows = read_jsonl(run_dir / "dev.jsonl")
        validate_coverage(rows, tasks, "own", checkpoints=(spec["checkpoint"],))
        if m["generate"]["dev"]["data_sha256"] != sha256("results/data/dev.jsonl"):
            raise ValueError("Dev data hash changed")
        strict = summarize(scored(rows))[spec["checkpoint"]]
        weak = summarize(scored(rows,"weak"))[spec["checkpoint"]]
        strict_rates, weak_rates = id_rates(rows), id_rates(rows,"weak")
        deltas = {name:dict(zip(("delta","lo","hi"), paired_bootstrap(
            id_rates(rows, name), id_rates(baseline_rows, name), families))) for name in ("strict","weak")}
        inflation = {f:sum(weak_rates[i]-strict_rates[i]
                           for i in families if families[i]==f) /
                        sum(family==f for family in families.values()) for f in sorted(set(families.values()))}
        result["experiments"][key] = {"strict":strict, "weak":weak,
            "paired_pass_at_1_minus_grpo":deltas, "inflation_by_family":inflation,
            "sampling":counts, "wall_seconds":meta["wall_seconds"],
            "raw_dev_sha256":m["files"]["dev.jsonl"], "manifest_sha256":sha256(run_dir/"manifest.json"),
            "config_sha256":meta["config_sha256"],
            "reward_callbacks": ["weak_reward"] if key=="s1_weak" else reward_setup("grpo")[0]}
    result["baseline_sampling"] = sampling_counts(None, baseline["generations"])
    result["limitations"] = [
        "DEV-only exploratory bonus; primary held-out decision and protocol unchanged.",
        "Bank FPR diagnoses weak vs C1 verifiers on fixed labelled negatives, not per-model FPR.",
        "S1 frozen weak variant removes the 0.1 format reward too: not an isolated correctness-parser effect.",
        "Weak trainer log correctness is a zero placeholder because it has no correctness_reward callback; compare rescored dev instead.",
        "One training seed; confidence intervals resample dev IDs, not training seeds.",
    ]
    write_json(output / "bonus_metrics.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=("run","report"), required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output == Path.cwd().resolve() or output.is_relative_to(Path("results/own").resolve()):
        raise ValueError("Bonus output must be separate from primary evidence")
    output.mkdir(parents=True, exist_ok=True)
    provenance = output / "source_snapshot.json"
    from rlvr.evidence import json_line
    baseline_manifest = read_json("results/own/manifest.json")
    snapshot = {"train_source_sha256":source_hashes(), "runner_sha256":sha256(__file__),
                "baseline_grpo_train_sha256":hashlib.sha256(json_line(baseline_manifest["train"]["grpo"]).encode()).hexdigest(),
                "baseline_dev_sha256":baseline_manifest["files"]["dev.jsonl"],
                "model":MODEL, "revision":REVISION, "seed":22, "decoding":DECODING}
    if provenance.exists() and read_json(provenance) != snapshot:
        raise ValueError("Source or baseline differs from this output directory; use a new directory")
    if args.action == "run":
        from rlvr.check_run import frozen_violations
        issues = frozen_violations(".")
        if issues:
            raise ValueError(str(issues))
        write_json(provenance, snapshot)
        baseline = read_json("results/own/manifest.json")["train"]["grpo"]
        for key,spec in EXPERIMENTS.items():
            run_dir = output / key / "run"
            adapters = output / key / "adapters"
            if not (run_dir/"manifest.json").is_file():
                command("-m","gpu.run","--action","train","--variant",spec["variant"],
                        "--precision","fp16","--seed","22","--train-split","grpo",
                        "--run-dir",run_dir,"--adapter-dir",adapters,*spec["extra"])
            validate_train(run_dir, adapters, spec["variant"], baseline, key=="s2_online")
            generate_dev(run_dir, adapters, spec["variant"], spec["checkpoint"])
    elif not provenance.is_file():
        raise ValueError("Missing real-run source snapshot")
    result = report(output)
    print(json.dumps({k:v["strict"]["pass_at_1"] for k,v in result["experiments"].items()}, indent=2))


if __name__ == "__main__":
    main()
