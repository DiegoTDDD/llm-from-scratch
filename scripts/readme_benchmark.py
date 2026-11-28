"""Write the README's benchmark section from results/benchmark.json.

The benchmark workflow runs this after scripts/benchmark.py, so the README always shows the
numbers of the committed run, with its run id, CPU and PyTorch version, and the range of the
speed-ups over every run in results/benchmark_history.jsonl: they depend on the runner's CPU.
Usage: python scripts/readme_benchmark.py [--run-id ID]
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- BENCHMARK:START -->", "<!-- BENCHMARK:END -->"
REPO = "https://github.com/DiegoTDDD/llm-from-scratch"


def _yes(flag: bool) -> str:
    return "yes" if flag else "**no**"


def _span(values: list[float]) -> str:
    lo, hi = min(values), max(values)
    return f"{lo:.2f}×" if lo == hi else f"{lo:.2f}× to {hi:.2f}×"


def render(b: dict, run_id: str | None, history: list[dict] | None = None) -> str:
    history = history or []
    rows = b["rows"]
    run = f"run [{run_id}]({REPO}/actions/runs/{run_id})" if run_id else "the committed run"
    att, sw = b["attention"], b["sliding_window"]
    ms, tok = att["train_step_ms"], att["generation_tok_s"]
    last = rows[-1]
    lines = [
        f"Benchmark from {run} of the `benchmark` workflow on the released checkpoint "
        f"([`results/benchmark.md`](results/benchmark.md)): greedy decoding on {b['threads']} CPU "
        f"threads{' (' + b['cpu'] + ')' if b.get('cpu') else ''}, PyTorch "
        f"{b['torch'].split('+')[0]}, {b['prompt_tokens']}-token prompt, best of 3. This section "
        "is written by the same run "
        "([`scripts/readme_benchmark.py`](scripts/readme_benchmark.py)).",
        "",
        "| New tokens | With cache (tok/s) | Without (tok/s) | Speed-up | Same tokens |",
        "| --- | --- | --- | --- | --- |",
    ]
    lines += [
        f"| {r['new_tokens']} | {r['with_cache_tok_s']:.0f} | {r['without_cache_tok_s']:.0f} | "
        f"{r['speedup']:.2f}× | {_yes(r['identical_output'])} |"
        for r in rows
    ]
    lines += [
        "",
        f"With the cache the speed drops only from {rows[0]['with_cache_tok_s']:.0f} to "
        f"{last['with_cache_tok_s']:.0f} tok/s as the text grows; without it every new token "
        "recomputes the whole prefix.",
    ]
    if len(history) > 1:
        lines += [
            "",
            f"The speed-ups depend on the runner's CPU: over {len(history)} benchmark runs "
            f"([`results/benchmark_history.jsonl`](results/benchmark_history.jsonl)) the cache "
            f"gave {_span([h['kv_speedup'] for h in history])} at {last['new_tokens']} tokens, "
            "and every run produced the same tokens with and without it"
            + ("." if all(h["identical"] for h in history) else ", except where marked there."),
        ]
    gen = tok["sdpa"] / tok["manual"]
    step = ms["manual"] / ms["sdpa"]
    gens = [h["fused_generation"] for h in history] or [round(gen, 2)]
    steps = [h["fused_train_step"] for h in history] or [round(step, 2)]
    lines += [
        "",
        f"**Past the context.** Generation slides past the {b.get('context', 256)}-token context: "
        "the model has learned absolute positions, so the cache cannot drop its oldest keys; when "
        "the window is full it restarts from the last half of the window and grows again. "
        f"{sw['new_tokens']:,} new tokens run at {sw['with_cache_tok_s']:.0f} tok/s with the cache "
        f"(against {last['with_cache_tok_s']:.0f} within the context) and "
        f"{sw['without_cache_tok_s']:.0f} tok/s recomputing every window; same tokens: "
        f"{_yes(sw['identical_output'])}.",
        "",
        "**Fused attention.** The same weights through PyTorch's `scaled_dot_product_attention` "
        f"give the same greedy tokens ({_yes(att['identical_output'])}; largest logit difference "
        f"{att['max_logit_difference']:.1e}). In this run: {step:.2f}× for a training step, "
        f"{gen:.2f}× for cached generation; over all runs {_span(steps)} and {_span(gens)}. "
        "Training, where the time goes, gains nothing at 4 heads of 64 dimensions over 256 tokens, "
        "so the written-out attention, which can be inspected and tested step by step, stays the "
        "default (ADR 0005).",
    ]
    return "\n".join(lines)


def replace_block(readme: str, block: str) -> str:
    pattern = re.compile(re.escape(START) + r".*?" + re.escape(END), re.S)
    if not pattern.search(readme):
        raise ValueError("README has no benchmark markers")
    return pattern.sub(lambda _: f"{START}\n{block}\n{END}", readme)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID"))
    args = parser.parse_args()
    b = json.loads((ROOT / "results" / "benchmark.json").read_text(encoding="utf-8"))
    run_id = args.run_id or b.get("run_id")
    hist_path = ROOT / "results" / "benchmark_history.jsonl"
    history = [json.loads(x) for x in hist_path.read_text("utf-8").splitlines() if x.strip()]
    path = ROOT / "README.md"
    block = render(b, run_id, history)
    path.write_text(replace_block(path.read_text(encoding="utf-8"), block), encoding="utf-8")


if __name__ == "__main__":
    main()
