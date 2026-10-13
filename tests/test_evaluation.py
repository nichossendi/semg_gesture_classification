import numpy as np
import pytest

from src.evaluation import (
    build_final_results_table,
    collapse_confusion_matrix,
    exercise_group_for_label,
    extract_lda_validation_macro_f1,
    get_first_present,
    score_predictions,
)

# A trimmed version of the real reports/lda_baseline_results.json structure
# (confirmed against the actual file), used as a regression test
# so a future refactor cannot silently break this lookup again.
REAL_LDA_RESULTS_SHAPE = {
    "model": "LDA (solver = svd)",
    "empirical_priors": {
        "validation_accuracy": 0.6259511776485173,
        "validation_macro_f1": 0.10992662658476422,
    },
    "uniform_priors": {
        "validation_accuracy": 0.4050967864975684,
        "validation_macro_f1": 0.12021193993673955,
    },
    "saved_model_priors": "empirical",
}

def test_exercise_group_for_label_rest():
    assert exercise_group_for_label("rest") == "rest"

def test_exercise_group_for_label_exercise_b():
    assert exercise_group_for_label("2_5") == "exercise_B"

def test_exercise_group_for_label_exercise_c():
    assert exercise_group_for_label("3_12") == "exercise_C"

def test_exercise_group_for_label_rejects_unknown_format():
    with pytest.raises(ValueError, match = "Unrecognized label name format"):
        exercise_group_for_label("bogus_1")

def test_collapse_confusion_matrix_sums_within_groups():
    # 4 labels: rest, 2_1, 2_2, 3_1 -> groups rest, exercise_B, exercise_B, exercise_C
    target_names = ["rest", "2_1", "2_2", "3_1"]
    cm = np.array(
        [
            [10, 1, 0, 0],
            [2, 5, 3, 0],
            [0, 1, 4, 1],
            [0, 0, 0, 8],
        ]
    )
    collapsed, groups = collapse_confusion_matrix(cm, target_names)

    assert groups == ["rest", "exercise_B", "exercise_C"]
    assert collapsed[0].tolist() == [10, 1, 0]
    assert collapsed[1].tolist() == [2, 13, 1]
    assert collapsed[2].tolist() == [0, 0, 8]

def test_score_predictions_perfect_predictions_score_one():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 1, 1, 2, 2])
    subject = np.array([1, 1, 1, 2, 2, 2])
    label_names = {0: "rest", 1: "2_1", 2: "2_2"}

    results, cm, target_names = score_predictions(y_true, y_pred, subject, label_names, "perfect_model")

    assert results["accuracy"] == 1.0
    assert results["macro_f1"] == 1.0
    assert results["model"] == "perfect_model"
    assert set(results["per_subject"].keys()) == {"1", "2"}
    assert results["per_subject"]["1"]["accuracy"] == 1.0
    assert target_names == ["rest", "2_1", "2_2"]
    assert cm.shape == (3, 3)

def test_score_predictions_flags_a_fully_confused_subject():
    # Subject 1's predictions are all correct, subject 2's are all wrong.
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 0])
    subject = np.array([1, 1, 2, 2])
    label_names = {0: "rest", 1: "2_1"}

    results, _, _ = score_predictions(y_true, y_pred, subject, label_names, "model")

    assert results["per_subject"]["1"]["accuracy"] == 1.0
    assert results["per_subject"]["2"]["accuracy"] == 0.0

def test_get_first_present_returns_first_matching_key():
    assert get_first_present({"a": 1, "b": 2}, "x", "b") == 2

def test_get_first_present_returns_default_when_dict_is_none():
    assert get_first_present(None, "a") == "N/A"

def test_get_first_present_returns_default_when_no_key_matches():
    assert get_first_present({"a": 1}, "x", "y") == "N/A"

def test_build_final_results_table_includes_both_models():
    lda_val = {"macro_f1": 0.1099}
    cnn_val = {"best_val_macro_f1": 0.1327}
    lda_holdout = {"macro_f1": 0.11, "accuracy": 0.6}
    cnn_holdout = {"macro_f1": 0.12, "accuracy": 0.55}

    table = build_final_results_table(lda_val, cnn_val, lda_holdout, cnn_holdout)

    assert "LDA (empirical priors)" in table
    assert "CNN (lr = 3e-4)" in table
    assert "0.1099" in table
    assert "0.1327" in table

def test_build_final_results_table_falls_back_to_na_when_val_results_missing():
    lda_holdout = {"macro_f1": 0.11, "accuracy": 0.6}
    cnn_holdout = {"macro_f1": 0.12, "accuracy": 0.55}

    table = build_final_results_table(None, None, lda_holdout, cnn_holdout)

    assert "N/A" in table

def test_extract_lda_validation_macro_f1_follows_saved_model_priors():
    # saved_model_priors == "empirical" -> must read empirical_priors'
    # validation_macro_f1, NOT uniform_priors', even though uniform's is
    # also present and numerically different (0.1202 vs 0.1099).
    result = extract_lda_validation_macro_f1(REAL_LDA_RESULTS_SHAPE)
    assert result == 0.10992662658476422

def test_extract_lda_validation_macro_f1_follows_uniform_when_thats_saved():
    variant = dict(REAL_LDA_RESULTS_SHAPE, saved_model_priors = "uniform")
    result = extract_lda_validation_macro_f1(variant)
    assert result == 0.12021193993673955

def test_extract_lda_validation_macro_f1_returns_default_when_missing():
    assert extract_lda_validation_macro_f1(None) == "N/A"
    assert extract_lda_validation_macro_f1({"some_other_shape": True}) == "N/A"

def test_build_final_results_table_resolves_real_lda_shape():
    lda_holdout = {"macro_f1": 0.0623, "accuracy": 0.4961}
    cnn_holdout = {"macro_f1": 0.1072, "accuracy": 0.5999}
    cnn_val = {"best_val_macro_f1": 0.1327}

    table = build_final_results_table(REAL_LDA_RESULTS_SHAPE, cnn_val, lda_holdout, cnn_holdout)

    assert "0.10992662658476422" in table
    assert "0.1327" in table
    assert "N/A" not in table