import json

import numpy as np
import pandas as pd
import pytest

from src.v2_data import build_arrays


@pytest.fixture
def feature_dir(tmp_path):
    encoding = {"rest": 0, "2_1": 1, "2_2": 2, "3_1": 3}
    columns = [f"mav_{i}" for i in range(2)] + ["zc_0", "zc_1"]
    (tmp_path / "label_encoding.json").write_text(json.dumps(encoding))
    (tmp_path / "feature_columns.json").write_text(json.dumps(columns))
    rng = np.random.default_rng(0)
    next_index = 0
    for split, subjects in {"train": [1, 2], "validation": [3], "test": [4]}.items():
        rows = []
        for subject in subjects:
            for label in (0, 1, 2, 3):
                for _ in range(3):
                    rows.append((subject, label, next_index))
                    next_index += 1
        subject_col = np.array([r[0] for r in rows])
        np.savez(
            tmp_path / f"{split}.npz",
            X = rng.normal(size = (len(rows), 4)),
            y = np.array([r[1] for r in rows]),
            subject = subject_col,
            window_index = np.array([r[2] for r in rows])[::-1],  # deliberately not in order
        )
    return tmp_path


@pytest.fixture
def repetition_path(tmp_path, feature_dir):
    n = sum(len(np.load(feature_dir / f"{s}.npz")["y"]) for s in ("train", "validation", "test"))
    path = tmp_path / "windows_repetition.parquet"
    pd.DataFrame({"window_index": np.arange(n), "rerepetition": 1, "repetition": 1}).to_parquet(path, index = False)
    return path


def test_zc_columns_are_dropped_and_labels_are_remapped(feature_dir, repetition_path):
    data = build_arrays(
        feature_dir = feature_dir, repetition_path = repetition_path,
        splits = ["train"], vocabulary = ["3_1", "2_1"],
    )
    assert data.X.shape[1] == 2
    assert data.class_names == ["rest", "3_1", "2_1"]
    assert set(np.unique(data.y)) == {0, 1, 2}      # 2_2 dropped, 3_1 -> 1, 2_1 -> 2


def test_output_is_sorted_by_subject_then_window_index(feature_dir, repetition_path):
    data = build_arrays(
        feature_dir = feature_dir, repetition_path = repetition_path,
        splits = ["train", "validation"], vocabulary = ["2_1"],
    )
    for subject in np.unique(data.subject):
        indices = data.window_index[data.subject == subject]
        assert np.all(np.diff(indices) > 0)


def test_test_split_is_refused_unless_explicitly_allowed(feature_dir, repetition_path):
    with pytest.raises(ValueError, match="test split"):
        build_arrays(feature_dir = feature_dir, repetition_path = repetition_path, splits = ["train", "test"], vocabulary = ["2_1"])
    data = build_arrays(
        feature_dir = feature_dir, repetition_path = repetition_path,
        splits = ["test"], vocabulary = ["2_1"], allow_test = True,
    )
    assert set(np.unique(data.subject)) == {4}


def test_subject_filter_and_unknown_inputs(feature_dir, repetition_path):
    data = build_arrays(
        feature_dir = feature_dir, repetition_path = repetition_path,
        splits = ["train", "validation"], vocabulary = ["2_1"], subjects = [2, 3],
    )
    assert set(np.unique(data.subject)) == {2, 3}
    with pytest.raises(ValueError, match="not in splits"):
        build_arrays(feature_dir = feature_dir, repetition_path = repetition_path, splits = ["train"], vocabulary = ["2_1"], subjects = [3])
    with pytest.raises(ValueError, match="label encoding"):
        build_arrays(feature_dir = feature_dir, repetition_path = repetition_path, splits = ["train"], vocabulary = ["9_9"])


def test_include_rest_false_drops_rest(feature_dir, repetition_path):
    data = build_arrays(
        feature_dir = feature_dir, repetition_path = repetition_path,
        splits = ["train"], vocabulary = ["2_1", "2_2"], include_rest = False,
    )
    assert 0 not in data.y
