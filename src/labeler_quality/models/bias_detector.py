"""Bias detection utilities and reporting.

Detects biased annotators using distributional comparisons and GLAD outputs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.stats import chi2_contingency
import json

from ..utils.data_loader import AnnotationDataset
from .glad import GLAD


@dataclass
class AnnotatorProfile:
    annotator_id: str
    accuracy: float
    bias_score: float
    reliability_score: float
    label_distribution: Dict[str, float]
    bias_direction: Dict[str, float]
    is_outlier: bool = False
    warning_message: Optional[str] = None


@dataclass
class BiasReport:
    annotator_profiles: Dict[str, AnnotatorProfile]
    outliers: List[str]
    warnings: List[str]
    summary: Dict[str, Any]
    global_label_distribution: Dict[str, float]


class BiasDetector:
    """Detect biased annotators given a dataset and a fitted GLAD model."""

    def __init__(self, dataset: AnnotationDataset, glad_model: GLAD) -> None:
        self.dataset = dataset
        self.glad = glad_model
        self.annotator_ids = dataset.get_annotator_ids()
        self.instance_ids = dataset.get_instance_ids()

    def detect(self, threshold: float = 0.6) -> BiasReport:
        """Detect biased annotators.

        Args:
            threshold: bias_score threshold to flag annotator as biased.
        """
        # global distribution from GLAD marginal predictions
        proba = self.glad.predict_proba()
        # average over instances
        avg = np.mean(np.vstack(list(proba.values())), axis=0)
        global_dist = {str(cls): float(p) for cls, p in zip(self.glad.classes, avg)}

        profiles: Dict[str, AnnotatorProfile] = {}
        bias_scores = []

        for aid in self.annotator_ids:
            dist = self._compute_label_distribution(aid)
            bscore = self._compute_bias_score(dist, list(global_dist.values()))
            # accuracy from GLAD
            acc = self.glad.get_annotator_accuracy(aid)
            reliability = self._compute_reliability_score(acc, bscore)
            direction = self._compute_bias_direction(dist, global_dist)
            profiles[aid] = AnnotatorProfile(
                annotator_id=aid,
                accuracy=acc,
                bias_score=float(bscore),
                reliability_score=float(reliability),
                label_distribution={str(k): float(v) for k, v in dist.items()},
                bias_direction={str(k): float(v) for k, v in direction.items()},
            )
            bias_scores.append(bscore)

        bias_arr = np.array(bias_scores)
        outlier_mask = self._detect_outliers_iqr(bias_arr)
        outliers = [aid for aid, o in zip(self.annotator_ids, outlier_mask) if o]
        warnings = []
        for i, aid in enumerate(self.annotator_ids):
            if profiles[aid].bias_score > threshold:
                profiles[aid].warning_message = f"High bias_score={profiles[aid].bias_score:.3f}"
                warnings.append(f"Annotator {aid} flagged for bias (score={profiles[aid].bias_score:.3f})")

        # mark outliers
        for i, aid in enumerate(self.annotator_ids):
            profiles[aid].is_outlier = bool(outlier_mask[i])

        summary = {
            "n_annotators": len(self.annotator_ids),
            "n_outliers": len(outliers),
            "mean_bias": float(np.mean(bias_arr)),
            "median_bias": float(np.median(bias_arr)),
        }

        return BiasReport(
            annotator_profiles=profiles,
            outliers=outliers,
            warnings=warnings,
            summary=summary,
            global_label_distribution=global_dist,
        )

    def _compute_label_distribution(self, annotator_id: str) -> Dict[str, float]:
        anns = self.dataset.get_instances_by_annotator(annotator_id)
        counts: Dict[str, int] = {}
        for a in anns:
            lab = a.get("label")
            counts[lab] = counts.get(lab, 0) + 1
        total = sum(counts.values()) if counts else 0
        if total == 0:
            return {str(c): 0.0 for c in self.glad.classes}
        return {str(k): v / total for k, v in counts.items()}

    def _compute_bias_score(self, annotator_distribution: Dict[str, float], global_distribution: List[float]) -> float:
        # convert to vector aligned with glad.classes
        a = np.array([float(annotator_distribution.get(str(c), 0.0)) for c in self.glad.classes])
        g = np.array(global_distribution)
        l2 = np.linalg.norm(a - g)
        # normalize by sqrt(2) for scale 0-1 (conservative)
        return float(l2 / np.sqrt(2))

    def _compute_reliability_score(self, accuracy: float, bias_score: float) -> float:
        return float(max(0.0, (1.0 - bias_score) * accuracy))

    def _detect_outliers_iqr(self, bias_scores: np.ndarray) -> np.ndarray:
        q1 = np.percentile(bias_scores, 25)
        q3 = np.percentile(bias_scores, 75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        return (bias_scores < lower) | (bias_scores > upper)

    def _compute_bias_direction(self, annotator_distribution: Dict[str, float], global_distribution: Dict[str, float]) -> Dict[str, float]:
        """Return per-class skew (annotator - global) aligned with GLAD classes."""
        return {str(c): float(annotator_distribution.get(str(c), 0.0) - global_distribution.get(str(c), 0.0)) for c in self.glad.classes}

    def _compute_group_conditional_bias(self, annotator_id: str, protected_attribute: str, groups: Dict[str, List[str]]) -> Tuple[float, float, float]:
        # groups: mapping group name -> list of instance_ids
        # build contingency table of labels x groups
        anns = [a for a in self.dataset._annotations if a["annotator_id"] == annotator_id]
        labels = [a["label"] for a in anns]
        # create table
        group_names = list(groups.keys())
        table = []
        for g in group_names:
            insts = set(groups[g])
            row_counts = []
            for c in self.glad.classes:
                cnt = sum(1 for a in anns if a["label"] == c and a["instance_id"] in insts)
                row_counts.append(cnt)
            table.append(row_counts)
        table = np.array(table).T  # labels x groups
        chi2, p, dof, expected = chi2_contingency(table)
        # conservative effect size via Cramer's V
        n = table.sum()
        r, k = table.shape
        cramers_v = np.sqrt(chi2 / (n * (min(r, k) - 1))) if n > 0 and min(r, k) > 1 else 0.0
        return float(chi2), float(p), float(cramers_v)

    def get_labeler_weight(self, annotator_id: str) -> float:
        profile = self.get_annotator_profile(annotator_id)
        return float(profile.reliability_score)

    def get_annotator_profile(self, annotator_id: str) -> AnnotatorProfile:
        report = self.detect()
        return report.annotator_profiles[annotator_id]

    def export_report(self, format: str = "json") -> str:
        report = self.detect()
        if format == "json":
            return json.dumps({
                "summary": report.summary,
                "outliers": report.outliers,
                "global_label_distribution": report.global_label_distribution,
                "warnings": report.warnings,
            }, indent=2)
        else:
            # simple markdown
            lines = ["# Bias Report", f"## Summary\n{report.summary}", "## Outliers", "\n".join(report.outliers)]
            return "\n\n".join(lines)

    def export_weights(self) -> Dict[str, float]:
        r = self.detect()
        return {aid: float(p.reliability_score) for aid, p in r.annotator_profiles.items()}

    def flag_suspicious_labels(self, annotator_id: str) -> List[str]:
        # instances where annotator label disagrees with GLAD posterior MAP
        anns = [a for a in self.dataset._annotations if a["annotator_id"] == annotator_id]
        preds = self.glad.predict()
        suspicious = [a["instance_id"] for a in anns if preds.get(a["instance_id"]) != a["label"]]
        return suspicious


def detect_systematic_bias(label_distribution: Dict[str, float], global_distribution: Dict[str, float]) -> Tuple[str, float]:
    # compute difference and return most overrepresented class
    diffs = {k: label_distribution.get(k, 0.0) - global_distribution.get(k, 0.0) for k in global_distribution.keys()}
    cls = max(diffs.keys(), key=lambda k: abs(diffs[k]))
    return cls, float(diffs[cls])
