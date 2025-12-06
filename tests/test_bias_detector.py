from labeler_quality.utils.data_loader import AnnotationDataset
from labeler_quality.models.glad import GLAD
from labeler_quality.models.bias_detector import BiasDetector


def make_synthetic():
    instances = [{"instance_id": str(i)} for i in range(30)]
    annotations = []
    # 3 classes: 'pos','neg','neu'
    classes = ["pos", "neg", "neu"]
    # 10 annotators, first 5 honest, last 5 biased towards 'pos'
    for i in range(30):
        true = classes[i % 3]
        for j in range(10):
            a = f"w{j}"
            if j < 5:
                # honest 80% chance correct
                label = true if (i + j) % 5 != 0 else classes[(i + 1) % 3]
            else:
                # biased: favor 'pos'
                label = "pos" if (i + j) % 2 == 0 else true
            annotations.append({"instance_id": str(i), "annotator_id": a, "label": label})
    return AnnotationDataset(instances, annotations)


def test_bias_score_calculation():
    ds = make_synthetic()
    model = GLAD(ds, n_iterations=5, verbose=False)
    model.fit()
    det = BiasDetector(ds, model)
    report = det.detect()
    assert isinstance(report.annotator_profiles, dict)
