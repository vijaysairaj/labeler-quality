"""Run benchmarks for labeler-quality.

This script creates synthetic datasets and runs benchmarks described in the
project specification. It writes results (JSON + plots) to an output folder.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from labeler_quality.utils.data_loader import AnnotationDataset
from labeler_quality.models.glad import GLAD
from labeler_quality.models.bias_detector import BiasDetector
from labeler_quality.models.label_fusion import LabelFusion
from labeler_quality.metrics.bias import label_distribution


def generate_synthetic_bias_dataset(
    n_instances: int = 500,
    n_classes: int = 5,
    n_annotators: int = 20,
    honest_accuracy: float = 0.85,
    bias_amount: float = 0.6,
) -> Tuple[List[Dict], List[Dict], Dict[str, str]]:
    """Generate a synthetic dataset with biased annotators.

    Returns (instances, annotations, ground_truth)
    """
    classes = [f"c{i}" for i in range(n_classes)]
    instances = [{"instance_id": str(i), "text": f"instance_{i}", "ground_truth": classes[i % n_classes]} for i in range(n_instances)]
    annotations = []
    ground_truth = {inst["instance_id"]: inst["ground_truth"] for inst in instances}

    for a in range(n_annotators):
        aid = f"worker_{a}"
        biased = a >= (n_annotators // 2)
        for i in range(n_instances):
            true = ground_truth[str(i)]
            if not biased:
                # honest: correct with probability honest_accuracy
                if np.random.rand() < honest_accuracy:
                    lab = true
                else:
                    lab = np.random.choice([c for c in classes if c != true])
            else:
                # biased: favor class 0 (c0) with some probability
                if np.random.rand() < bias_amount:
                    lab = classes[0]
                else:
                    lab = true if np.random.rand() < honest_accuracy else np.random.choice([c for c in classes if c != true])
            annotations.append({"instance_id": str(i), "annotator_id": aid, "label": lab, "confidence": float(np.random.rand())})

    return instances, annotations, ground_truth


def run_bias_detection_benchmark(output_dir: str) -> Dict:
    instances, annotations, ground_truth = generate_synthetic_bias_dataset()
    ds = AnnotationDataset(instances, annotations)
    model = GLAD(ds, n_iterations=50, verbose=False)
    model.fit()
    detector = BiasDetector(ds, model)
    report = detector.detect()

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "bias_report.json"), "w", encoding="utf-8") as fh:
        fh.write(detector.export_report(format="json"))

    return report.summary


def run_label_fusion_comparison(output_dir: str) -> Dict[str, float]:
    instances, annotations, ground_truth = generate_synthetic_bias_dataset(n_instances=500, n_classes=5, n_annotators=20)
    ds = AnnotationDataset(instances, annotations)
    model = GLAD(ds, n_iterations=50, verbose=False)
    model.fit()
    detector = BiasDetector(ds, model)
    fusion = LabelFusion(ds)

    methods = ["majority_vote", "confidence", "glad", "bias_corrected"]
    accuracies = {}
    for method in methods:
        if method == "majority_vote":
            res = fusion.aggregate_all(method="majority_vote")
        elif method == "confidence":
            res = fusion.aggregate_all(method="confidence")
        elif method == "glad":
            res = fusion.aggregate_all(method="glad", glad_model=model)
        elif method == "bias_corrected":
            res = fusion.aggregate_all(method="bias_corrected", glad_model=model, bias_detector=detector)
        # compute accuracy
        correct = 0
        total = 0
        for iid, r in res.items():
            total += 1
            if r.consensus_label == ground_truth[iid]:
                correct += 1
        acc = correct / total if total > 0 else 0.0
        accuracies[method] = acc

    # plot bar chart
    os.makedirs(output_dir, exist_ok=True)
    plt.figure(figsize=(8, 4))
    methods_display = [m.replace("_", " ") for m in methods]
    plt.bar(methods_display, [accuracies[m] for m in methods])
    plt.ylabel("Accuracy")
    plt.title("Label Fusion Comparison")
    plt.ylim(0, 1)
    plt.grid(axis="y")
    plt.savefig(os.path.join(output_dir, "fusion_comparison.png"), bbox_inches="tight")
    plt.close()

    with open(os.path.join(output_dir, "fusion_accuracies.json"), "w", encoding="utf-8") as fh:
        json.dump(accuracies, fh, indent=2)

    return accuracies


def run_redundancy_simulation(output_dir: str) -> Dict[int, Dict[str, float]]:
    instances, annotations, ground_truth = generate_synthetic_bias_dataset(n_instances=500, n_classes=5, n_annotators=10)
    ds_full = AnnotationDataset(instances, annotations)
    model = GLAD(ds_full, n_iterations=50, verbose=False)
    model.fit()
    detector = BiasDetector(ds_full, model)
    fusion = LabelFusion(ds_full)

    levels = [10, 5, 3, 2, 1]
    results: Dict[int, Dict[str, float]] = {}
    for level in levels:
        # sample level annotators per instance
        sampled_annotations = []
        for iid in ds_full.get_instance_ids():
            anns = ds_full.get_annotations_by_instance(iid)
            if len(anns) <= level:
                picked = anns
            else:
                picked = list(np.random.choice(anns, size=level, replace=False))
            sampled_annotations.extend(picked)
        ds = AnnotationDataset(instances, sampled_annotations)
        fusion_local = LabelFusion(ds)
        # majority
        res_maj = fusion_local.aggregate_all(method="majority_vote")
        # bias-corrected using original detector weights (approximate)
        res_bias = fusion_local.aggregate_all(method="bias_corrected", glad_model=model, bias_detector=detector)

        def acc_from_res(res):
            total = 0
            corr = 0
            for iid, r in res.items():
                total += 1
                if r.consensus_label == ground_truth[iid]:
                    corr += 1
            return corr / total if total > 0 else 0.0

        results[level] = {
            "majority": acc_from_res(res_maj),
            "bias_corrected": acc_from_res(res_bias),
        }

    # plot
    os.makedirs(output_dir, exist_ok=True)
    levels_sorted = sorted(results.keys(), reverse=True)
    maj = [results[l]["majority"] for l in levels_sorted]
    bc = [results[l]["bias_corrected"] for l in levels_sorted]
    plt.figure(figsize=(8, 4))
    plt.plot(levels_sorted, maj, marker="o", label="majority")
    plt.plot(levels_sorted, bc, marker="o", label="bias-corrected")
    plt.xlabel("# annotators")
    plt.ylabel("Accuracy")
    plt.title("Redundancy vs Accuracy")
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(output_dir, "redundancy_vs_accuracy.png"), bbox_inches="tight")
    plt.close()

    with open(os.path.join(output_dir, "redundancy_results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    return results


def main():
    out = "benchmark_results"
    os.makedirs(out, exist_ok=True)
    print("Running bias detection benchmark...")
    summary = run_bias_detection_benchmark(out)
    print("Bias detection summary:", summary)

    print("Running label fusion comparison...")
    accs = run_label_fusion_comparison(out)
    print("Fusion accuracies:", accs)

    print("Running redundancy simulation...")
    red = run_redundancy_simulation(out)
    print("Redundancy results:", red)

    print("Benchmarks complete. Results in:", out)


if __name__ == "__main__":
    main()
