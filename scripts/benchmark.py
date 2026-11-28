"""Measure generation speed with and without the KV cache, and check they agree.

For several output lengths, greedy-decode the same prompt both ways, check the
tokens are identical, and record tokens per second (best of 3 runs). Then:

- written-out attention against PyTorch's fused kernel (scaled_dot_product_attention):
  a training step (forward and backward) and cached generation, with the largest logit
  difference between the two;
- generation past the context length with the sliding window, cached and uncached,
  checked to give the same tokens.

Uses the trained checkpoint if present, otherwise a randomly initialised model of the
same size (speed does not depend on the weights).

Writes results/benchmark.json and results/benchmark.md, and appends one line per run to
results/benchmark_history.jsonl (the speed-ups depend on the runner's CPU).

Usage:
    python scripts/benchmark.py
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm_from_scratch.model import GPT, GPTConfig  # noqa: E402
from llm_from_scratch.sampling import generate  # noqa: E402

log = logging.getLogger(__name__)

CHECKPOINT = ROOT / "checkpoints" / "gpt_sec.pt"
RESULTS = ROOT / "results"
PROMPT_TOKENS = 16
LENGTHS = [32, 64, 128, 224]
LONG = 1024  # four times the context length
REPEATS = 3
TRAIN_BATCH = 16


def load_model() -> tuple[GPT, str]:
    if CHECKPOINT.exists():
        ckpt = torch.load(CHECKPOINT)
        model = GPT(GPTConfig(**ckpt["config"]))
        model.load_state_dict(ckpt["model"])
        return model, "trained checkpoint"
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=4096, context_length=256, n_layer=4, n_head=4,
                         d_model=256)), "random weights"


def cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def history_row(report: dict) -> dict:
    """The numbers that vary by runner, one line per run."""
    last, att = report["rows"][-1], report["attention"]
    ms, tok = att["train_step_ms"], att["generation_tok_s"]
    return {
        "run_id": report.get("run_id"),
        "torch": report["torch"],
        "cpu": report.get("cpu"),
        "new_tokens": last["new_tokens"],
        "kv_speedup": last["speedup"],
        "fused_train_step": round(ms["manual"] / ms["sdpa"], 2),
        "fused_generation": round(tok["sdpa"] / tok["manual"], 2),
        "identical": all(r["identical_output"] for r in report["rows"])
        and att["identical_output"]
        and report["sliding_window"]["identical_output"],
    }


def best_time(fn: callable) -> float:
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return min(times)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    model, source = load_model()
    model.eval()
    prompt = torch.randint(0, model.cfg.vocab_size, (1, PROMPT_TOKENS),
                           generator=torch.Generator().manual_seed(0))
    rows = []
    for n in LENGTHS:
        with_cache = generate(model, prompt, n, greedy=True, use_cache=True)
        without = generate(model, prompt, n, greedy=True, use_cache=False)
        identical = torch.equal(with_cache, without)
        t_cache = best_time(lambda n=n: generate(model, prompt, n, greedy=True, use_cache=True))
        t_full = best_time(lambda n=n: generate(model, prompt, n, greedy=True, use_cache=False))
        rows.append({"new_tokens": n, "with_cache_tok_s": round(n / t_cache, 1),
                     "without_cache_tok_s": round(n / t_full, 1),
                     "speedup": round(t_full / t_cache, 2), "identical_output": identical})
        log.info("%4d tokens: cache %.0f tok/s, no cache %.0f tok/s, %.2fx, identical=%s",
                 n, n / t_cache, n / t_full, t_full / t_cache, identical)
    attention = compare_attention(model, prompt)
    sliding = sliding_window(model, prompt)
    report = {"run_id": os.environ.get("GITHUB_RUN_ID"),
              "context": model.cfg.context_length,
              "cpu": cpu_model(),
              "weights": source, "device": "cpu", "threads": torch.get_num_threads(),
              "torch": torch.__version__, "prompt_tokens": PROMPT_TOKENS,
              "parameters": model.num_parameters(), "rows": rows, "attention": attention,
              "sliding_window": sliding}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (RESULTS / "benchmark_history.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(history_row(report)) + "\n")
    lines = [f"Greedy decoding on CPU ({torch.get_num_threads()} threads), {source}, "
             f"{PROMPT_TOKENS}-token prompt, best of {REPEATS} runs.", "",
             "| New tokens | With KV cache (tok/s) | Without (tok/s) | Speed-up | Same tokens |",
             "|---|---|---|---|---|"]
    lines += [f"| {r['new_tokens']} | {r['with_cache_tok_s']} | {r['without_cache_tok_s']} | "
              f"{r['speedup']}x | {'yes' if r['identical_output'] else 'NO'} |" for r in rows]
    lines += attention_lines(attention, model.cfg.context_length)
    lines += ["", f"Sliding window past the {model.cfg.context_length}-token context: "
              f"{sliding['new_tokens']} new tokens, {sliding['with_cache_tok_s']} tok/s with the "
              f"cache, {sliding['without_cache_tok_s']} tok/s recomputing every window, same "
              f"tokens: {'yes' if sliding['identical_output'] else 'NO'}."]  # fmt: skip
    (RESULTS / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not all(r["identical_output"] for r in rows) or not sliding["identical_output"]:
        sys.exit("cached and uncached decoding disagree")
    if not attention["identical_output"]:
        sys.exit("fused and written-out attention disagree")


def sliding_window(model: GPT, prompt: torch.Tensor) -> dict:
    """Generate LONG tokens past the context, with and without the cache."""
    cached = generate(model, prompt, LONG, greedy=True, use_cache=True)
    full = generate(model, prompt, LONG, greedy=True, use_cache=False)
    t_cache = best_time(lambda: generate(model, prompt, LONG, greedy=True))
    t_full = best_time(lambda: generate(model, prompt, LONG, greedy=True, use_cache=False))
    out = {"new_tokens": LONG, "with_cache_tok_s": round(LONG / t_cache, 1),
           "without_cache_tok_s": round(LONG / t_full, 1),
           "identical_output": torch.equal(cached, full)}  # fmt: skip
    log.info("sliding window: %s", out)
    return out


def attention_lines(a: dict, context: int) -> list[str]:
    ms, tok = a["train_step_ms"], a["generation_tok_s"]
    return [
        "",
        "Written-out attention against PyTorch's fused `scaled_dot_product_attention` (same "
        f"weights; largest logit difference {a['max_logit_difference']:.1e}):",
        "",
        "| | Written out | Fused | Speed-up |",
        "|---|---|---|---|",
        f"| Training step, batch {TRAIN_BATCH} x {context} tokens (ms) | {ms['manual']} | "
        f"{ms['sdpa']} | {ms['manual'] / ms['sdpa']:.2f}x |",
        f"| Cached generation, {LENGTHS[-1]} tokens (tok/s) | {tok['manual']} | {tok['sdpa']} | "
        f"{tok['sdpa'] / tok['manual']:.2f}x |",
        f"| Same greedy tokens | | {'yes' if a['identical_output'] else 'NO'} | |",
    ]


def compare_attention(model: GPT, prompt: torch.Tensor) -> dict:
    """The same weights with written-out and fused attention: speed and agreement."""
    fused = GPT(GPTConfig(**{**model.cfg.to_dict(), "attention": "sdpa"}))
    fused.load_state_dict(model.state_dict())
    out: dict = {"train_step_ms": {}, "generation_tok_s": {}}
    batch = torch.randint(0, model.cfg.vocab_size, (TRAIN_BATCH, model.cfg.context_length + 1),
                          generator=torch.Generator().manual_seed(1))  # fmt: skip
    for name, m in (("manual", model), ("sdpa", fused)):
        m.train()

        def step(m: GPT = m) -> None:
            m.zero_grad(set_to_none=True)
            _, loss, _ = m(batch[:, :-1].contiguous(), batch[:, 1:].contiguous())
            loss.backward()

        out["train_step_ms"][name] = round(best_time(step) * 1000, 1)
        m.eval()
        n = LENGTHS[-1]
        seconds = best_time(lambda m=m, n=n: generate(m, prompt, n, greedy=True))
        out["generation_tok_s"][name] = round(n / seconds, 1)
    with torch.no_grad():
        x = batch[:2, :-1]
        out["max_logit_difference"] = float((model(x)[0] - fused(x)[0]).abs().max())
    n = LENGTHS[-1]
    out["identical_output"] = torch.equal(
        generate(model, prompt, n, greedy=True), generate(fused, prompt, n, greedy=True)
    )
    return out


if __name__ == "__main__":
    main()
