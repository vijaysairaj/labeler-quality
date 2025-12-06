"""Data loader and dataset utilities for labeler_quality.

This module provides the AnnotationDataset class to manage instances and
crowdsourced annotations. It supports validation, conversion to a NumPy
annotation matrix, and simple filtering utilities.

Example
-------
>>> instances = [{"instance_id": "1", "text": "Good", "ground_truth": "good"}]
>>> annotations = [{"instance_id": "1", "annotator_id": "w1", "label": "good", "confidence": 0.9}]
>>> ds = AnnotationDataset(instances, annotations)
>>> ds.validate()
(True, [])
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union
import json
import csv
import numpy as np
import pandas as pd


@dataclass
class Instance:
    instance_id: str
    text_or_id: str
    ground_truth: Optional[Union[str, int]] = None
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class Annotation:
    instance_id: str
    annotator_id: str
    label: Union[str, int]
    confidence: Optional[float] = None
    timestamp: Optional[float] = None


class AnnotationDataset:
    """Container for instances and annotations.

    Args:
        instances: List of dicts with keys 'instance_id', optionally 'text' and 'ground_truth'.
        annotations: List of dicts with keys 'instance_id', 'annotator_id', 'label', optional 'confidence'.

    Properties:
        num_instances, num_annotators, num_classes, classes

    Example:
        >>> instances = [{"instance_id": "1", "text": "A", "ground_truth": "pos"}]
        >>> annotations = [{"instance_id": "1", "annotator_id": "a1", "label": "pos"}]
        >>> ds = AnnotationDataset(instances, annotations)
        >>> ds.get_annotation_matrix()
        array([[0]])  # label indices
    """

    def __init__(
        self,
        instances: List[Dict[str, Any]],
        annotations: List[Dict[str, Any]],
    ) -> None:
        self._instances = {inst["instance_id"]: inst for inst in instances}
        self._annotations = [ann for ann in annotations]

        # collect ids and classes
        self._annotator_ids = sorted({ann["annotator_id"] for ann in self._annotations})
        self._instance_ids = sorted(list(self._instances.keys()))
        labels = {ann["label"] for ann in self._annotations}
        self._classes = sorted(list(labels))
        self._label_to_index = {lab: i for i, lab in enumerate(self._classes)}
        self._index_to_label = {i: lab for lab, i in self._label_to_index.items()}

    @property
    def num_instances(self) -> int:
        return len(self._instance_ids)

    @property
    def num_annotators(self) -> int:
        return len(self._annotator_ids)

    @property
    def num_classes(self) -> int:
        return len(self._classes)

    @property
    def classes(self) -> List[Union[str, int]]:
        return self._classes

    def validate(self) -> Tuple[bool, List[str]]:
        """Validate dataset integrity.

        Returns:
            (is_valid, warnings)
        """
        warnings: List[str] = []
        # check for missing instance references
        ann_instance_ids = {ann["instance_id"] for ann in self._annotations}
        missing = ann_instance_ids - set(self._instance_ids)
        if missing:
            warnings.append(f"Annotations refer to missing instances: {sorted(list(missing))}")

        # check labels
        for ann in self._annotations:
            if ann["label"] not in self._label_to_index:
                warnings.append(f"Unknown label {ann['label']} in annotation {ann}")

        return (len(warnings) == 0, warnings)

    def get_annotation_matrix(self, fill_value: int = -1) -> np.ndarray:
        """Return an (n_instances, n_annotators) matrix of label indices.

        Missing annotations are set to `fill_value`.
        """
        matrix = np.full((self.num_instances, self.num_annotators), fill_value, dtype=int)
        inst_idx = {iid: i for i, iid in enumerate(self._instance_ids)}
        ann_idx = {aid: j for j, aid in enumerate(self._annotator_ids)}

        for ann in self._annotations:
            i = inst_idx.get(ann["instance_id"])
            j = ann_idx.get(ann["annotator_id"])
            if i is None or j is None:
                continue
            matrix[i, j] = self._label_to_index[ann["label"]]
        return matrix

    def get_instances_by_annotator(self, annotator_id: str) -> List[Dict[str, Any]]:
        return [ann for ann in self._annotations if ann["annotator_id"] == annotator_id]

    def get_annotations_by_instance(self, instance_id: str) -> List[Dict[str, Any]]:
        return [ann for ann in self._annotations if ann["instance_id"] == instance_id]

    def get_annotator_ids(self) -> List[str]:
        return self._annotator_ids

    def get_instance_ids(self) -> List[str]:
        return self._instance_ids

    def to_pandas(self) -> pd.DataFrame:
        df = pd.DataFrame(self._annotations)
        return df[["instance_id", "annotator_id", "label"] + [c for c in df.columns if c not in ["instance_id", "annotator_id", "label"]]]

    def filter_by_annotator_count(self, min_count: int) -> "AnnotationDataset":
        ann_counts = pd.Series([a["annotator_id"] for a in self._annotations]).value_counts()
        keep = set(ann_counts[ann_counts >= min_count].index)
        anns = [a for a in self._annotations if a["annotator_id"] in keep]
        return AnnotationDataset(list(self._instances.values()), anns)

    def filter_by_instance_annotators(self, min_annotators: int) -> "AnnotationDataset":
        inst_counts = pd.Series([a["instance_id"] for a in self._annotations]).value_counts()
        keep = set(inst_counts[inst_counts >= min_annotators].index)
        anns = [a for a in self._annotations if a["instance_id"] in keep]
        insts = [self._instances[iid] for iid in keep]
        return AnnotationDataset(insts, anns)


def load_from_json(filepath: str) -> AnnotationDataset:
    """Load dataset from JSON file. Format: {"instances": [...], "annotations": [...]}.
    """
    with open(filepath, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return AnnotationDataset(payload.get("instances", []), payload.get("annotations", []))


def load_from_csv(filepath: str) -> AnnotationDataset:
    """Load dataset from CSV. Requires columns: instance_id, annotator_id, label. Instances may be inferred."""
    anns: List[Dict[str, Any]] = []
    instances: Dict[str, Dict[str, Any]] = {}
    with open(filepath, newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            anns.append({"instance_id": row["instance_id"], "annotator_id": row["annotator_id"], "label": row["label"]})
            if row["instance_id"] not in instances:
                instances[row["instance_id"]] = {"instance_id": row["instance_id"]}
    return AnnotationDataset(list(instances.values()), anns)


def load_from_huggingface(dataset_name: str, split: str = "train") -> AnnotationDataset:
    """Load dataset from HuggingFace Hub (requires `datasets`)."""
    from datasets import load_dataset

    ds = load_dataset(dataset_name, split=split)
    instances = []
    annotations = []
    # Try to infer fields
    for i, row in enumerate(ds):
        iid = str(row.get("id", i))
        instances.append({"instance_id": iid, "text": row.get("text", "")})
        # Expect 'annotations' field as list of dicts
        if "annotations" in row and isinstance(row["annotations"], list):
            for ann in row["annotations"]:
                annotations.append({
                    "instance_id": iid,
                    "annotator_id": ann.get("annotator_id", "hf_worker"),
                    "label": ann.get("label"),
                    "confidence": ann.get("confidence"),
                })
    return AnnotationDataset(instances, annotations)
