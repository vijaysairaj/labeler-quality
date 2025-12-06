import pytest
import numpy as np

from labeler_quality.utils.data_loader import AnnotationDataset


@pytest.fixture
def small_dataset():
    instances = [
        {"instance_id": "1", "text": "A"},
        {"instance_id": "2", "text": "B"},
    ]
    annotations = [
        {"instance_id": "1", "annotator_id": "a1", "label": "pos"},
        {"instance_id": "1", "annotator_id": "a2", "label": "pos"},
        {"instance_id": "2", "annotator_id": "a1", "label": "neg"},
    ]
    return AnnotationDataset(instances, annotations)


def test_load_valid_data(small_dataset):
    ok, warnings = small_dataset.validate()
    assert ok


def test_annotation_matrix_creation(small_dataset):
    mat = small_dataset.get_annotation_matrix()
    assert mat.shape == (2, 2)
    # labels should be indices
    assert (mat >= -1).all()


def test_validate_missing_data():
    instances = [{"instance_id": "1"}]
    annotations = [{"instance_id": "2", "annotator_id": "a1", "label": "x"}]
    ds = AnnotationDataset(instances, annotations)
    ok, warnings = ds.validate()
    assert not ok
    assert len(warnings) > 0
