"""GLAD: Generative model of Labels, Annotators, and Difficulty.

This module implements a vectorized EM algorithm to estimate true labels,
annotator confusion matrices, and instance difficulty. The implementation is
kept compact and numerically stable using log-space where appropriate.

Reference:
Whitehill et al., "Whose vote should count more: Optimal integration of labels from
labelers of unknown expertise" (GLAD)
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from tqdm import trange
from ..utils.data_loader import AnnotationDataset


class GLAD:
    """GLAD model.

    Args:
        dataset: AnnotationDataset instance with annotations and classes.
        n_iterations: Maximum EM iterations.
        tolerance: Convergence tolerance for log-likelihood improvement.
        verbose: Whether to display progress.

    Example:
        >>> model = GLAD(dataset)
        >>> model.fit()
        >>> preds = model.predict()
    """

    def __init__(
        self,
        dataset: AnnotationDataset,
        n_iterations: int = 100,
        tolerance: float = 1e-5,
        verbose: bool = True,
    ) -> None:
        self.dataset = dataset
        self.n_iterations = n_iterations
        self.tolerance = tolerance
        self.verbose = verbose

        self.instance_ids = dataset.get_instance_ids()
        self.annotator_ids = dataset.get_annotator_ids()
        self.n_instances = dataset.num_instances
        self.n_annotators = dataset.num_annotators
        self.classes = dataset.classes
        self.n_classes = dataset.num_classes

        self.annotation_matrix = dataset.get_annotation_matrix(fill_value=-1)

        # Initialize priors from observed label frequencies
        flat = self.annotation_matrix.flatten()
        obs = flat[flat >= 0]
        if obs.size == 0:
            self.prior = np.ones(self.n_classes) / float(self.n_classes)
        else:
            counts = np.bincount(obs, minlength=self.n_classes).astype(float)
            self.prior = (counts + 1e-6) / counts.sum()

        # confusion_matrices[j] shape (n_classes, n_classes): P(obs=l | true=c)
        self.confusion_matrices = np.zeros((self.n_annotators, self.n_classes, self.n_classes), dtype=float)
        for j in range(self.n_annotators):
            # initialize to slightly noisy identity-like matrix
            cm = np.eye(self.n_classes) * 0.7 + (np.ones((self.n_classes, self.n_classes)) - np.eye(self.n_classes)) * (0.3 / (self.n_classes - 1) if self.n_classes > 1 else 0.0)
            self.confusion_matrices[j] = cm

        # instance difficulty: 0 (easy) - 1 (hard)
        self.instance_difficulty_scores = np.zeros(self.n_instances, dtype=float)

        self.log_likelihood_history: List[float] = []

    def fit(self) -> "GLAD":
        """Fit GLAD via EM algorithm. Returns self for chaining."""
        last_ll = -np.inf
        for it in trange(self.n_iterations, disable=not self.verbose, desc="GLAD EM"):
            ll = self._e_step()
            self._m_step()
            self.log_likelihood_history.append(ll)
            if it > 0 and abs(ll - last_ll) < self.tolerance:
                break
            last_ll = ll
        return self

    def _e_step(self) -> float:
        """E-step: compute posterior probability P(true=c | observations) for each instance.

        Returns log-likelihood.
        """
        # Use log-space to accumulate probabilities
        n, m = self.n_instances, self.n_annotators
        # posterior: (n_instances, n_classes)
        log_prior = np.log(self.prior + 1e-12)
        log_post = np.zeros((n, self.n_classes), dtype=float)
        log_post += log_prior[None, :]

        # For each annotator, add log P(obs_j | true=c)
        for j in range(m):
            obs = self.annotation_matrix[:, j]  # -1 for missing
            # mask of observed
            mask = obs >= 0
            if mask.any():
                cm = self.confusion_matrices[j]  # (C, C), P(obs=l | true=c)
                # for observed entries, add log probability of observed label
                # create an array (n, C) of log probabilities for each instance
                # where missing entries are skipped
                obs_idx = obs[mask].astype(int)
                logp = np.log(cm[:, obs_idx] + 1e-12).T  # shape (num_obs, C)
                log_post[mask] += logp

        # normalize to get posterior probabilities
        # subtract max for numerical stability
        amax = np.max(log_post, axis=1, keepdims=True)
        exp = np.exp(log_post - amax)
        post = exp / exp.sum(axis=1, keepdims=True)

        # log-likelihood
        ll = np.sum(amax.flatten() + np.log(exp.sum(axis=1) + 1e-12))

        self.posterior = post
        return ll

    def _m_step(self) -> None:
        """M-step: update confusion matrices and priors.

        Updates:
            - confusion_matrices[j, c, l] = sum_i posterior[i,c] * I(obs_{i,j}=l) / sum_i posterior[i,c]
            - prior = average posterior over instances
            - instance difficulty = entropy(post) / log(n_classes)
        """
        n, m, C = self.n_instances, self.n_annotators, self.n_classes
        # Update confusion matrices per annotator
        for j in range(m):
            obs = self.annotation_matrix[:, j]
            mask = obs >= 0
            if not mask.any():
                continue
            post_masked = self.posterior[mask]  # (k, C)
            obs_idx = obs[mask].astype(int)
            cm = np.zeros((C, C), dtype=float)
            # accumulate counts
            for l in range(C):
                # indicator vector where observed == l
                idx_mask = obs_idx == l
                if idx_mask.any():
                    # sum posterior[:, c] for instances where observed==l
                    cm[:, l] = post_masked[idx_mask].sum(axis=0)
            # normalize rows (true class)
            row_sums = cm.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1.0
            cm = cm / row_sums
            # smoothing to avoid exact zeros
            cm = np.clip(cm, 1e-6, 1.0)
            cm = cm / cm.sum(axis=1, keepdims=True)
            self.confusion_matrices[j] = cm

        # Update prior
        self.prior = self.posterior.mean(axis=0)

        # Update instance difficulty as normalized entropy
        ent = -np.sum(self.posterior * np.log(self.posterior + 1e-12), axis=1)
        max_ent = np.log(self.n_classes) if self.n_classes > 1 else 1.0
        self.instance_difficulty_scores = ent / max_ent

    def predict(self) -> Dict[str, Union[str, int]]:
        """Return MAP label per instance as a dict {instance_id: label}.
        """
        idx = np.argmax(self.posterior, axis=1)
        return {iid: self.classes[i] for iid, i in zip(self.instance_ids, idx)}

    def predict_proba(self) -> Dict[str, np.ndarray]:
        """Return probability vector per instance."""
        return {iid: self.posterior[i] for i, iid in enumerate(self.instance_ids)}

    def get_annotator_confusion_matrix(self, annotator_id: str) -> np.ndarray:
        j = self.annotator_ids.index(annotator_id)
        return self.confusion_matrices[j].copy()

    def get_annotator_accuracy(self, annotator_id: str) -> float:
        j = self.annotator_ids.index(annotator_id)
        cm = self.confusion_matrices[j]
        # approximate accuracy by weighting diagonal by prior
        acc = float(np.sum(np.diag(cm) * self.prior))
        return acc

    def get_instance_difficulty(self, instance_id: str) -> float:
        i = self.instance_ids.index(instance_id)
        return float(self.instance_difficulty_scores[i])

    def get_log_likelihood(self) -> float:
        return float(self.log_likelihood_history[-1] if self.log_likelihood_history else float("nan"))

    def get_likelihood_history(self) -> List[float]:
        return list(self.log_likelihood_history)

    def score(self, ground_truth_labels: Dict[str, Union[str, int]]) -> float:
        """Compute accuracy against ground truth labels provided as dict {instance_id: label}.
        Returns float accuracy 0-1.
        """
        preds = self.predict()
        total = 0
        correct = 0
        for iid, true in ground_truth_labels.items():
            if iid not in preds:
                continue
            total += 1
            if preds[iid] == true:
                correct += 1
        return correct / total if total > 0 else 0.0

    def get_convergence_info(self) -> Dict[str, Any]:
        return {
            "iterations": len(self.log_likelihood_history),
            "final_ll": self.get_log_likelihood(),
            "history": self.get_likelihood_history(),
        }
