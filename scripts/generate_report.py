"""Generate a simple markdown report from benchmark outputs."""
from __future__ import annotations

import json
import os
from typing import Dict


def load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def generate_markdown(results_dir: str, out_md: str = "benchmark_report.md") -> str:
    lines = ["# Benchmark Report", ""]
    fusion_file = os.path.join(results_dir, "fusion_accuracies.json")
    redundancy_file = os.path.join(results_dir, "redundancy_results.json")
    if os.path.exists(fusion_file):
        fusion = load_json(fusion_file)
        lines.append("## Fusion Accuracies")
        for k, v in fusion.items():
            lines.append(f"- **{k}**: {v:.3%}")
        lines.append("")
    if os.path.exists(redundancy_file):
        red = load_json(redundancy_file)
        lines.append("## Redundancy Results")
        for level, vals in red.items():
            lines.append(f"- {level} annotators: majority={vals['majority']:.3%}, bias-corrected={vals['bias_corrected']:.3%}")
        lines.append("")

    md_path = os.path.join(results_dir, out_md)
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return md_path


if __name__ == "__main__":
    out = "benchmark_results"
    if not os.path.exists(out):
        print("No benchmark results directory found. Run run_benchmark.py first.")
    else:
        md = generate_markdown(out)
        print("Wrote report:", md)
