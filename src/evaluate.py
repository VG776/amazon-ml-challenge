"""
Official Evaluation Metric for Amazon ML Challenge 2026: Macro-averaged F_0.5 score.

Formula per entity:
F_0.5 = (1.25 * Precision * Recall) / (0.25 * Precision + Recall)

Special cases:
- If ground truth is empty (singleton):
    - Predicted empty -> score = 1.0, Precision = 1.0, Recall = 1.0
    - Predicted non-empty -> score = 0.0, Precision = 0.0, Recall = 0.0
- If ground truth is non-empty:
    - Predicted empty -> score = 0.0, Precision = 0.0, Recall = 0.0
    - If Precision == 0 and Recall == 0 -> score = 0.0

The final challenge score is the macro-average across all Source 1 entities in the evaluation set.
"""

from typing import Dict, Set, Any


def compute_f05_per_entity(truth_set: Set[str], pred_set: Set[str]) -> Dict[str, float]:
    """
    Computes precision, recall, and F0.5 for a single Source 1 entity.
    """
    # Ground truth is empty (singleton entity)
    if len(truth_set) == 0:
        if len(pred_set) == 0:
            return {"f05": 1.0, "precision": 1.0, "recall": 1.0, "tp": 0}
        else:
            return {"f05": 0.0, "precision": 0.0, "recall": 0.0, "tp": 0}

    # Ground truth is non-empty, but no predictions made
    if len(pred_set) == 0:
        return {"f05": 0.0, "precision": 0.0, "recall": 0.0, "tp": 0}

    intersection = len(truth_set & pred_set)
    if intersection == 0:
        return {"f05": 0.0, "precision": 0.0, "recall": 0.0, "tp": 0}

    precision = intersection / len(pred_set)
    recall = intersection / len(truth_set)

    denominator = 0.25 * precision + recall
    f05 = (1.25 * precision * recall) / denominator if denominator > 0 else 0.0

    return {"f05": f05, "precision": precision, "recall": recall, "tp": intersection}


def evaluate_macro_f05(ground_truth: Dict[str, Set[str]], predictions: Dict[str, Set[str]]) -> Dict[str, Any]:
    """
    ground_truth: dict mapping source1_entity_id -> set of true matched candidate IDs
    predictions: dict mapping source1_entity_id -> set of predicted matched candidate IDs
    All s1_ids in ground_truth are evaluated. Missing keys in predictions are treated as empty sets.
    """
    total_f05 = 0.0
    total_macro_precision = 0.0
    total_macro_recall = 0.0

    total_true_matches = 0
    total_predicted_matches = 0
    total_tp = 0

    s1_zero_predictions = 0
    s1_multiple_predictions = 0

    singleton_count = 0
    singleton_correct = 0

    n = len(ground_truth)

    for s1_id, truth_set in ground_truth.items():
        pred_set = predictions.get(s1_id, set())

        pred_count = len(pred_set)
        truth_count = len(truth_set)

        total_true_matches += truth_count
        total_predicted_matches += pred_count

        if pred_count == 0:
            s1_zero_predictions += 1
        elif pred_count > 1:
            s1_multiple_predictions += 1

        if truth_count == 0:
            singleton_count += 1
            if pred_count == 0:
                singleton_correct += 1

        metrics = compute_f05_per_entity(truth_set, pred_set)
        total_f05 += metrics["f05"]
        total_macro_precision += metrics["precision"]
        total_macro_recall += metrics["recall"]
        total_tp += metrics["tp"]

    micro_precision = total_tp / total_predicted_matches if total_predicted_matches > 0 else 0.0
    micro_recall = total_tp / total_true_matches if total_true_matches > 0 else 0.0
    micro_denom = 0.25 * micro_precision + micro_recall
    micro_f05 = (1.25 * micro_precision * micro_recall) / micro_denom if micro_denom > 0 else 0.0

    return {
        "num_s1_records": n,
        "num_predicted_matches": total_predicted_matches,
        "num_true_matches": total_true_matches,
        "true_positives": total_tp,
        "macro_precision": total_macro_precision / n if n > 0 else 0.0,
        "macro_recall": total_macro_recall / n if n > 0 else 0.0,
        "macro_f05": total_f05 / n if n > 0 else 0.0,
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f05": micro_f05,
        "s1_zero_predictions": s1_zero_predictions,
        "s1_multiple_predictions": s1_multiple_predictions,
        "singleton_count": singleton_count,
        "singleton_correct": singleton_correct,
        "singleton_accuracy": singleton_correct / singleton_count if singleton_count > 0 else 1.0,
    }
