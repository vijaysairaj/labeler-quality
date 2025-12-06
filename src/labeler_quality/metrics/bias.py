"""Bias-specific metrics: label distributions, L2 bias, chi-square, parity gaps, difficulty."""
from __future__ import annotations

from typing import Dict, List, Tuple, Union
import numpy as np
from scipy.stats import chi2_contingency


def label_distribution(labels: List[Union[str, int]]) -> Dict[Union[str, int], float]:
    counts = {}
    for l in labels:
        counts[l] = counts.get(l, 0) + 1
    total = sum(counts.values())
    if total == 0:
        return {k: 0.0 for k in counts}
    return {k: v / total for k, v in counts.items()}


def bias_score(annotator_labels: List[Union[str, int]], global_labels: List[Union[str, int]]) -> float:
    a_dist = label_distribution(annotator_labels)
    g_dist = label_distribution(global_labels)
    keys = sorted(set(list(a_dist.keys()) + list(g_dist.keys())))
    a = np.array([a_dist.get(k, 0.0) for k in keys])
    g = np.array([g_dist.get(k, 0.0) for k in keys])
    l2 = float(np.linalg.norm(a - g))
    return float(l2 / np.sqrt(2))


def chi_square_test(group_a_labels: List[Union[str, int]], group_b_labels: List[Union[str, int]]) -> Tuple[float, float]:
    cats = sorted(set(group_a_labels) | set(group_b_labels))
    a_counts = [group_a_labels.count(c) for c in cats]
    b_counts = [group_b_labels.count(c) for c in cats]
    table = np.array([a_counts, b_counts]).T
    chi2, p, dof, expected = chi2_contingency(table)
    return float(chi2), float(p)


def cramers_v(group_a_labels: List[Union[str, int]], group_b_labels: List[Union[str, int]]) -> float:
    cats = sorted(set(group_a_labels) | set(group_b_labels))
    a_counts = [group_a_labels.count(c) for c in cats]
    b_counts = [group_b_labels.count(c) for c in cats]
    table = np.array([a_counts, b_counts]).T
    chi2, p, dof, expected = chi2_contingency(table)
    n = table.sum()
    r, k = table.shape
    if n == 0 or min(r, k) <= 1:
        return 0.0
    return float(np.sqrt(chi2 / (n * (min(r, k) - 1))))


def demographic_parity_gap(labels: np.ndarray, protected_attribute: np.ndarray, positive_class: Union[str, int] = 1) -> float:
    labels = np.array(labels)
    prot = np.array(protected_attribute)
    groups = np.unique(prot)
    rates = []
    for g in groups:
        mask = prot == g
        if mask.sum() == 0:
            rates.append(0.0)
        else:
            rates.append(float(np.mean(labels[mask] == positive_class)))
    if len(rates) < 2:
        return 0.0
    return float(max(rates) - min(rates))


def equal_opportunity_gap(predictions: np.ndarray, ground_truth: np.ndarray, protected_attribute: np.ndarray, positive_class: Union[str, int] = 1) -> float:
    preds = np.array(predictions)
    gt = np.array(ground_truth)
    prot = np.array(protected_attribute)
    groups = np.unique(prot)
    tprs = []
    for g in groups:
        mask = (prot == g) & (gt == positive_class)
        if mask.sum() == 0:
            tprs.append(0.0)
        else:
            tprs.append(float(np.mean(preds[mask] == positive_class)))
    if len(tprs) < 2:
        return 0.0
    return float(max(tprs) - min(tprs))


def instance_difficulty(annotation_matrix: np.ndarray) -> np.ndarray:
    # entropy-based difficulty per instance, normalized to 0-1
    mat = np.array(annotation_matrix)
    n_items = mat.shape[0]
    diffs = np.zeros(n_items, dtype=float)
    for i in range(n_items):
        row = mat[i]
        vals = row[row >= 0]
        if vals.size == 0:
            diffs[i] = 0.0
            continue
        counts = np.bincount(vals.astype(int))
        p = counts / counts.sum()
        ent = -np.sum([pi * np.log(pi + 1e-12) for pi in p])
        diffs[i] = float(ent / np.log(max(2, p.size)))
    return diffs


def annotator_specialization(annotation_matrix: np.ndarray, annotator_id: int) -> float:
    # how varied are labels from an annotator vs others
    mat = np.array(annotation_matrix)
    ann_labels = mat[:, annotator_id]
    vals = ann_labels[ann_labels >= 0]
    if vals.size == 0:
        return 0.0
    counts = np.bincount(vals.astype(int))
    p = counts / counts.sum()
    ent = -np.sum([pi * np.log(pi + 1e-12) for pi in p])
    return float(1.0 - ent / np.log(max(2, p.size)))


def label_agreement_with_consensus(annotator_labels: np.ndarray, consensus_labels: np.ndarray) -> float:
    a = np.array(annotator_labels)
    c = np.array(consensus_labels)
    mask = (a >= 0) & (c >= 0)
    if mask.sum() == 0:
        return 0.0
    return float(np.mean(a[mask] == c[mask]))


def label_skew_per_class(annotator_labels: List[Union[str, int]], global_labels: List[Union[str, int]]) -> Dict[Union[str, int], float]:
    ad = label_distribution(annotator_labels)
    gd = label_distribution(global_labels)
    keys = set(list(ad.keys()) + list(gd.keys()))
    return {k: float(ad.get(k, 0.0) - gd.get(k, 0.0)) for k in keys}
