import pytest
from labeler_quality.utils.data_loader import AnnotationDataset
from labeler_quality.models.glad import GLAD


@pytest.fixture
def toy_dataset():
    instances = [{"instance_id": str(i)} for i in range(6)]
    annotations = []
    # 3 classes: 0,1,2 - create simple annotators
    for i in range(6):
        annotations.append({"instance_id": str(i), "annotator_id": "a1", "label": 0 if i < 3 else 1})
        annotations.append({"instance_id": str(i), "annotator_id": "a2", "label": 0 if i % 2 == 0 else 2})
    return AnnotationDataset(instances, annotations)


def test_glad_initialization(toy_dataset):
    model = GLAD(toy_dataset, n_iterations=5, verbose=False)
    assert model.n_instances == 6


def test_glad_fit_convergence(toy_dataset):
    model = GLAD(toy_dataset, n_iterations=10, verbose=False)
    model.fit()
    assert len(model.get_likelihood_history()) >= 1


def test_glad_predictions_reasonable(toy_dataset):
    model = GLAD(toy_dataset, n_iterations=10, verbose=False)
    model.fit()
    preds = model.predict()
    assert isinstance(preds, dict)
