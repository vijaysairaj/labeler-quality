"""Inter-annotator agreement metrics.

Implemented: Cohen's kappa, Fleiss' kappa, Krippendorff's alpha, and helpers.
"""
from __future__ import annotations

from typing import List, Optional
import numpy as np


def cohens_kappa(labels_a: np.ndarray, labels_b: np.ndarray, labels: Optional[List[str]] = None) -> float:
    """Compute Cohen's kappa between two annotators.

    Args:
        labels_a: 1D numpy array of labels (ints), missing as -1 or np.nan.
        labels_b: same shape as labels_a.

    Returns:
        kappa float in [-1,1].
    """
    # mask where both are present
    mask = (~np.isnan(labels_a.astype(float))) & (~np.isnan(labels_b.astype(float)))
    a = labels_a[mask].astype(int)
    b = labels_b[mask].astype(int)
    if a.size == 0:
        return 0.0
    classes = np.union1d(a, b)
    n = a.size
    p0 = np.mean(a == b)
    pa = np.array([np.mean(a == c) for c in classes])
    pb = np.array([np.mean(b == c) for c in classes])
    pe = (pa * pb).sum()
    denom = 1 - pe
    if denom == 0:
        return 1.0 if p0 == 1.0 else 0.0
    return float((p0 - pe) / denom)


def fleiss_kappa(annotation_matrix: np.ndarray, labels: Optional[List[str]] = None) -> float:
    """Compute Fleiss' kappa for multiple annotators.

    annotation_matrix: shape (n_items, n_annotators) with integers or -1 for missing.
    """
    mat = np.array(annotation_matrix)
    n_items, n_annotators = mat.shape
    # determine classes
    present = mat[mat >= 0]
    if present.size == 0:
        return 0.0
    classes = np.unique(present)
    k = classes.size
    # build N_ik counts
    N = np.zeros((n_items, k), dtype=float)
    for i in range(n_items):
        row = mat[i]
        for idx, c in enumerate(classes):
            N[i, idx] = np.sum(row == c)
    n = N.sum(axis=1)
    # handle varying number of raters by averaging where n differs
    n_bar = np.mean(n)
    p_j = N.sum(axis=0) / N.sum()
    P_i = (np.sum(N * (N - 1), axis=1)) / (n * (n - 1) + 1e-12)
    P_bar = P_i.mean()
    P_e = (p_j ** 2).sum()
    denom = 1 - P_e
    if denom == 0:
        return 1.0
    return float((P_bar - P_e) / denom)


def krippendorff_alpha(annotation_matrix: np.ndarray, labels: Optional[List[str]] = None) -> float:
    """Compute Krippendorff's alpha (nominal) handling missing data as -1/NaN.
    This is a compact implementation for nominal data.
    """
    mat = np.array(annotation_matrix)
    # flatten values and compute categories
    valid = mat[mat >= 0]
    if valid.size == 0:
        return 0.0
    categories = np.unique(valid)
    # observed disagreement
    D_o = 0.0
    n_items = mat.shape[0]
    for i in range(n_items):
        row = mat[i]
        vals = row[row >= 0]
        ni = vals.size
        if ni <= 1:
            continue
        for a in categories:
            for b in categories:
                if a != b:
                    D_o += np.sum(vals == a) * np.sum(vals == b)
    # normalize
    D_o = D_o / (np.sum(mat >= 0) - 1e-12)
    # expected disagreement
    counts = {c: np.sum(mat == c) for c in categories}
    N = sum(counts.values())
    D_e = 0.0
    for a in categories:
        for b in categories:
            if a != b:
                D_e += counts[a] * counts[b]
    D_e = D_e / (N - 1e-12)
    if D_e == 0:
        return 1.0
    alpha = 1.0 - (D_o / D_e)
    return float(alpha)


def average_pairwise_kappa(annotation_matrix: np.ndarray) -> float:
    mat = np.array(annotation_matrix)
    n_items, n_annotators = mat.shape
    kappas = []
    for i in range(n_annotators):
        for j in range(i + 1, n_annotators):
            a = mat[:, i]
            b = mat[:, j]
            kappas.append(cohens_kappa(a, b))
    return float(np.mean(kappas) if kappas else 0.0)


def pairwise_agreement(annotation_matrix: np.ndarray, metric: str = "kappa") -> np.ndarray:
    mat = np.array(annotation_matrix)
    n_items, n_annotators = mat.shape
    M = np.zeros((n_annotators, n_annotators), dtype=float)
    for i in range(n_annotators):
        for j in range(i + 1, n_annotators):
            if metric == "kappa":
                val = cohens_kappa(mat[:, i], mat[:, j])
            else:
                val = cohens_kappa(mat[:, i], mat[:, j])
            M[i, j] = M[j, i] = val
    return M


def agreement_per_instance(annotation_matrix: np.ndarray, metric: str = "kappa") -> np.ndarray:
    mat = np.array(annotation_matrix)
    n_items = mat.shape[0]
    scores = np.zeros(n_items, dtype=float)
    for i in range(n_items):
        row = mat[i]
        vals = row[row >= 0]
        if vals.size <= 1:
            scores[i] = 0.0
        else:
            # simple agreement fraction
            maj = np.bincount(vals.astype(int)).max()
            scores[i] = float(maj / vals.size)
    return scores


def agreement_per_annotator(annotation_matrix: np.ndarray, metric: str = "kappa") -> dict:
    mat = np.array(annotation_matrix)
    n_items, n_annotators = mat.shape
    result = {}
    for j in range(n_annotators):
        others = [k for k in range(n_annotators) if k != j]
        vals = []
        for o in others:
            vals.append(cohens_kappa(mat[:, j], mat[:, o]))
        result[j] = float(np.mean(vals) if vals else 0.0)
    return result
