"""Label fusion methods: majority vote, weighted, GLAD-backed, bias-corrected.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Union
import numpy as np
from scipy.stats import entropy

from ..utils.data_loader import AnnotationDataset
from .glad import GLAD
from .bias_detector import BiasDetector


@dataclass
class FusionResult:
    consensus_label: Union[str, int]
    confidence: float
    disagreement: float
    num_votes: int
    vote_distribution: Dict[Union[str, int], int]


def compute_label_entropy(vote_distribution: Dict) -> float:
    probs = np.array(list(vote_distribution.values()), dtype=float)
    total = probs.sum()
    if total <= 0:
        return 0.0
    p = probs / total
    return float(entropy(p, base=2) / np.log2(max(2, len(p))))


def compute_confidence_from_votes(vote_distribution: Dict, total_votes: int) -> float:
    if total_votes <= 0:
        return 0.0
    max_votes = max(vote_distribution.values())
    return float(max_votes / total_votes)


class LabelFusion:
    """Aggregate labels from annotations.

    Args:
        dataset: AnnotationDataset instance.
    """

    def __init__(self, dataset: AnnotationDataset) -> None:
        self.dataset = dataset

    def majority_vote(self, instance_id: str) -> FusionResult:
        anns = self.dataset.get_annotations_by_instance(instance_id)
        counts: Dict[Union[str, int], int] = {}
        for a in anns:
            counts[a["label"]] = counts.get(a["label"], 0) + 1
        num_votes = sum(counts.values())
        if num_votes == 0:
            return FusionResult(consensus_label=None, confidence=0.0, disagreement=0.0, num_votes=0, vote_distribution={})
        consensus = max(counts.keys(), key=lambda k: counts[k])
        conf = compute_confidence_from_votes(counts, num_votes)
        diss = compute_label_entropy(counts)
        return FusionResult(consensus_label=consensus, confidence=conf, disagreement=diss, num_votes=num_votes, vote_distribution=counts)

    def weighted_majority_vote(self, instance_id: str, weights: Dict[str, float]) -> FusionResult:
        anns = self.dataset.get_annotations_by_instance(instance_id)
        scores: Dict[Union[str, int], float] = {}
        for a in anns:
            w = weights.get(a["annotator_id"], 1.0)
            scores[a["label"]] = scores.get(a["label"], 0.0) + w
        num_votes = len(anns)
        if num_votes == 0:
            return FusionResult(consensus_label=None, confidence=0.0, disagreement=0.0, num_votes=0, vote_distribution={})
        consensus = max(scores.keys(), key=lambda k: scores[k])
        total = sum(scores.values())
        conf = float(scores[consensus] / total) if total > 0 else 0.0
        # convert scores to int distribution for entropy
        vote_dist = {k: int(round(v)) for k, v in scores.items()}
        diss = compute_label_entropy(vote_dist)
        return FusionResult(consensus_label=consensus, confidence=conf, disagreement=diss, num_votes=num_votes, vote_distribution=vote_dist)

    def confidence_weighted(self, instance_id: str) -> FusionResult:
        anns = self.dataset.get_annotations_by_instance(instance_id)
        scores: Dict[Union[str, int], float] = {}
        for a in anns:
            conf = a.get("confidence", 1.0) or 1.0
            scores[a["label"]] = scores.get(a["label"], 0.0) + conf
        num_votes = len(anns)
        if num_votes == 0:
            return FusionResult(consensus_label=None, confidence=0.0, disagreement=0.0, num_votes=0, vote_distribution={})
        consensus = max(scores.keys(), key=lambda k: scores[k])
        total = sum(scores.values())
        conf = float(scores[consensus] / total) if total > 0 else 0.0
        vote_dist = {k: int(round(v)) for k, v in scores.items()}
        diss = compute_label_entropy(vote_dist)
        return FusionResult(consensus_label=consensus, confidence=conf, disagreement=diss, num_votes=num_votes, vote_distribution=vote_dist)

    def glad_estimate(self, instance_id: str, glad_model: GLAD) -> FusionResult:
        proba = glad_model.predict_proba()[instance_id]
        best_idx = int(np.argmax(proba))
        label = glad_model.classes[best_idx]
        conf = float(proba[best_idx])
        # disagreement: entropy of proba normalized
        diss = float(entropy(proba, base=2) / np.log2(max(2, len(proba))))
        # num_votes unknown here, approximate by number of annotators with obs
        anns = self.dataset.get_annotations_by_instance(instance_id)
        num_votes = len(anns)
        vote_dist = {}
        for a in anns:
            vote_dist[a["label"]] = vote_dist.get(a["label"], 0) + 1
        return FusionResult(consensus_label=label, confidence=conf, disagreement=diss, num_votes=num_votes, vote_distribution=vote_dist)

    def bias_corrected_fusion(self, instance_id: str, glad_model: GLAD, bias_detector: BiasDetector) -> FusionResult:
        # combine GLAD probabilities with annotator weights
        anns = self.dataset.get_annotations_by_instance(instance_id)
        scores: Dict[Union[str, int], float] = {}
        total_weight = 0.0
        for a in anns:
            aid = a["annotator_id"]
            w = bias_detector.get_labeler_weight(aid)
            total_weight += w
            scores[a["label"]] = scores.get(a["label"], 0.0) + w
        # normalized counts
        if total_weight > 0:
            for k in scores:
                scores[k] /= total_weight

        # GLAD prior
        glad_proba = glad_model.predict_proba()[instance_id]
        # map glad classes to scores
        glad_scores = {glad_model.classes[i]: float(glad_proba[i]) for i in range(len(glad_proba))}

        # combine by averaging the two distributions (simple fusion)
        combined: Dict[Union[str, int], float] = {}
        keys = set(list(scores.keys()) + list(glad_scores.keys()))
        for k in keys:
            combined[k] = float(0.5 * scores.get(k, 0.0) + 0.5 * glad_scores.get(k, 0.0))

        if not combined:
            return FusionResult(consensus_label=None, confidence=0.0, disagreement=0.0, num_votes=0, vote_distribution={})

        consensus = max(combined.keys(), key=lambda k: combined[k])
        conf = float(combined[consensus])
        diss = compute_label_entropy({k: int(round(v * 100)) for k, v in combined.items()})
        num_votes = len(anns)
        return FusionResult(consensus_label=consensus, confidence=conf, disagreement=diss, num_votes=num_votes, vote_distribution={k: int(round(v * 100)) for k, v in combined.items()})

    def aggregate_all(self, method: str = "majority_vote", **kwargs) -> Dict[str, FusionResult]:
        results: Dict[str, FusionResult] = {}
        for iid in self.dataset.get_instance_ids():
            if method == "majority_vote":
                results[iid] = self.majority_vote(iid)
            elif method == "weighted":
                results[iid] = self.weighted_majority_vote(iid, kwargs.get("weights", {}))
            elif method == "confidence":
                results[iid] = self.confidence_weighted(iid)
            elif method == "glad":
                results[iid] = self.glad_estimate(iid, kwargs["glad_model"])
            elif method == "bias_corrected":
                results[iid] = self.bias_corrected_fusion(iid, kwargs["glad_model"], kwargs["bias_detector"])
            else:
                raise ValueError(f"Unknown fusion method: {method}")
        return results
