"""Write the README's benchmark section from results/benchmark.json.

The benchmark workflow runs this after scripts/benchmark.py, so the README always shows the
numbers of the committed run (which varies by a few tenths between runners), with its run id and
PyTorch version. Usage: python scripts/readme_benchmark.py [--run-id ID]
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


def render(b: dict, run_id: str | None) -> str:
    rows = b["rows"]
    run = f"run [{run_id}]({REPO}/actions/runs/{run_id})" if run_id else "the committed run"
    att, sw = b["attention"], b["sliding_window"]
    ms, tok = att["train_step_ms"], att["generation_tok_s"]
    last = rows[-1]
    lines = [
        f"Benchmark from {run} of the `benchmark` workflow on the released checkpoint "
        f"([`results/benchmark.md`](results/benchmark.md)): greedy decoding on {b['threads']} CPU "
        f"threads, PyTorch {b['torch'].split('+')[0]}, {b['prompt_tokens']}-token prompt, best of "
        "3. This section is written by the same run "
        "([`scripts/readme_benchmark.py`](scripts/readme_benchmark.py)). Speeds and ratios vary "
        "between runners (up to about 15% so far); the identical tokens are checked on every run.",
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
        f"{att['max_logit_difference']:.1e}) and no meaningful speed-up at this size on a CPU: "
        f"{ms['manual'] / ms['sdpa']:.2f}× for a training step, "
        f"{tok['sdpa'] / tok['manual']:.2f}× for cached generation. With 4 heads of 64 dimensions "
        "over 256 tokens there is little to fuse; the written-out version stays the default "
        "(ADR 0005).",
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
    path = ROOT / "README.md"
    path.write_text(replace_block(path.read_text(encoding="utf-8"), render(b, run_id)), "utf-8")


if __name__ == "__main__":
    main()
