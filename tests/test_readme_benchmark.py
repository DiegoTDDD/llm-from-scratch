"""The README's benchmark section is rendered from results/benchmark.json."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rb", ROOT / "scripts" / "readme_benchmark.py")
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)
BENCH = json.loads((ROOT / "results" / "benchmark.json").read_text(encoding="utf-8"))
HISTORY = [
    json.loads(line)
    for line in (ROOT / "results" / "benchmark_history.jsonl").read_text("utf-8").splitlines()
    if line.strip()
]


def test_every_row_and_the_run_are_shown():
    text = rb.render(BENCH, "123")
    assert "actions/runs/123" in text
    for r in BENCH["rows"]:
        assert f"| {r['new_tokens']} |" in text and f"{r['speedup']:.2f}×" in text
    assert f"{BENCH['sliding_window']['new_tokens']:,} new tokens" in text


def test_a_disagreement_is_shown_not_hidden():
    broken = json.loads(json.dumps(BENCH))
    broken["rows"][0]["identical_output"] = False
    assert "**no**" in rb.render(broken, None)


def test_the_committed_readme_matches_the_committed_results():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    expected = rb.replace_block(readme, rb.render(BENCH, BENCH.get("run_id"), HISTORY))
    assert readme == expected


def test_missing_markers_fail_loudly():
    with pytest.raises(ValueError):
        rb.replace_block("no markers here", "x")


def test_the_range_over_runs_is_shown():
    text = rb.render(BENCH, None, HISTORY)
    lo = min(h["kv_speedup"] for h in HISTORY)
    hi = max(h["kv_speedup"] for h in HISTORY)
    assert f"{lo:.2f}× to {hi:.2f}×" in text and f"over {len(HISTORY)} benchmark runs" in text


def test_the_committed_run_is_in_the_history():
    assert BENCH["run_id"] in {h["run_id"] for h in HISTORY}
