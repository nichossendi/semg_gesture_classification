import numpy as np
import pytest

from src.vocabulary import greedy_backward_selection, per_class_f1


def test_per_class_f1_from_a_known_matrix():
    confusion = np.array([[8.0, 2.0], [0.0, 10.0]])
    f1 = per_class_f1(confusion)
    assert f1[0] == pytest.approx(2 * 1.0 * 0.8 / 1.8)
    assert f1[1] == pytest.approx(2 * (10 / 12) * 1.0 / (10 / 12 + 1.0))


def _fake_confusion(weak: dict[int, float]):
    """Confusion matrix where each class has a fixed recall; errors go to the next class."""
    def confusion_for(classes: list[int]) -> np.ndarray:
        n = len(classes)
        confusion = np.zeros((n, n))
        for i, c in enumerate(classes):
            recall = weak.get(c, 0.95)
            confusion[i, i] = 100 * recall
            confusion[i, (i + 1) % n] += 100 * (1 - recall)
        return confusion
    return confusion_for


def test_drops_the_weakest_class_first_and_returns_the_whole_path():
    path = greedy_backward_selection([1, 2, 3, 4, 5], _fake_confusion({2: 0.3, 4: 0.5}), min_classes = 3)
    assert [r["n_classes"] for r in path] == [5, 4, 3]
    assert 2 not in path[1]["classes"] and 4 in path[1]["classes"]
    assert 4 not in path[2]["classes"]
    assert path[0]["macro_f1"] < path[2]["macro_f1"]


def test_is_deterministic_on_ties():
    a = greedy_backward_selection([1, 2, 3, 4], _fake_confusion({}), min_classes = 2)
    b = greedy_backward_selection([4, 3, 2, 1], _fake_confusion({}), min_classes = 2)
    assert [r["classes"] for r in a] == [r["classes"] for r in b]


def test_min_classes_is_validated():
    with pytest.raises(ValueError, match="min_classes"):
        greedy_backward_selection([1, 2, 3], _fake_confusion({}), min_classes = 5)
