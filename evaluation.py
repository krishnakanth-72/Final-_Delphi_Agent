import argparse
import json
import os
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from confidence_scoring import (
    evaluate_prediction_confidence,
    reliability_diagram_svg,
)


DATASET_DIR = "dataset/RAWFC/test"
PREDICTION_DIR = "results/prediction/RAWFC/test"
LABELS = ("true", "half-true", "false")


def normalize_label(label):
    if not isinstance(label, str):
        return None

    normalized = label.lower().strip().replace("_", "-").replace(" ", "-")
    if normalized == "true":
        return "true"
    if normalized in {"half", "half-true", "halftrue"}:
        return "half-true"
    if normalized == "false":
        return "false"
    return None


def calculate_metrics(y_true, y_pred):
    if not isinstance(y_true, (list, tuple)) or not isinstance(
        y_pred, (list, tuple)
    ):
        raise ValueError("Ground-truth and prediction values must be lists or tuples.")

    if len(y_true) == 0 or len(y_pred) == 0:
        raise ValueError("Cannot evaluate an empty set of predictions.")
    if len(y_true) != len(y_pred):
        raise ValueError(
            "Ground-truth and prediction lists must have equal lengths."
        )

    normalized_true = [normalize_label(label) for label in y_true]
    normalized_pred = [normalize_label(label) for label in y_pred]
    if any(label is None for label in normalized_true):
        raise ValueError("Ground-truth labels contain an invalid RAWFC label.")
    if any(label is None for label in normalized_pred):
        raise ValueError("Predictions contain an invalid RAWFC label.")

    precision, recall, f1, _ = precision_recall_fscore_support(
        normalized_true,
        normalized_pred,
        labels=LABELS,
        average="macro",
        zero_division=0,
    )
    return {
        "accuracy": accuracy_score(normalized_true, normalized_pred),
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
        "confusion_matrix": confusion_matrix(
            normalized_true,
            normalized_pred,
            labels=LABELS,
        ),
    }


def evaluate_directories(dataset_dir, prediction_dir):
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    if not os.path.isdir(prediction_dir):
        raise FileNotFoundError(
            f"Prediction directory not found: {prediction_dir}"
        )

    prediction_files = sorted(
        file_name
        for file_name in os.listdir(prediction_dir)
        if file_name.endswith(".json")
    )
    y_true = []
    y_pred = []
    valid_prediction_data = []
    missing_dataset_files = []
    invalid_files = []

    for filename in prediction_files:
        prediction_path = os.path.join(prediction_dir, filename)
        dataset_path = os.path.join(dataset_dir, filename)

        if not os.path.isfile(dataset_path):
            missing_dataset_files.append(filename)
            print(f"WARNING: Dataset file not found: {filename}")
            continue

        try:
            with open(prediction_path, "r", encoding="utf-8") as file:
                prediction_data = json.load(file)
            with open(dataset_path, "r", encoding="utf-8") as file:
                dataset_data = json.load(file)

            if not isinstance(prediction_data, dict) or not isinstance(
                dataset_data, dict
            ):
                raise ValueError("Both files must contain JSON objects.")

            file_event_id = os.path.splitext(filename)[0]
            true_event_id = dataset_data.get("event_id")
            predicted_event_id = prediction_data.get("event_id")
            if not isinstance(true_event_id, str) or not isinstance(
                predicted_event_id, str
            ):
                raise ValueError("Both files must include a string event_id.")
            if (
                true_event_id.removesuffix(".json") != file_event_id
                or predicted_event_id.removesuffix(".json") != file_event_id
            ):
                raise ValueError("Prediction event_id does not match RAWFC claim.")

            true_label = normalize_label(dataset_data.get("label"))
            predicted_label = normalize_label(
                prediction_data.get("prediction")
            )
            if true_label is None or predicted_label is None:
                raise ValueError("Missing or invalid RAWFC label.")

            y_true.append(true_label)
            y_pred.append(predicted_label)
            valid_prediction_data.append(prediction_data)
            status = "CORRECT" if true_label == predicted_label else "WRONG"
            print(
                f"{filename}: Ground Truth = {true_label}, "
                f"Prediction = {predicted_label}, {status}"
            )
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            invalid_files.append(filename)
            print(f"ERROR processing {filename}: {exc}")

    if not y_true:
        raise ValueError(
            "No valid predictions found; evaluation requires at least one "
            "matched claim with valid labels."
        )

    metrics = calculate_metrics(y_true, y_pred)

    # Confidence calibration is supplementary. A malformed confidence payload
    # must not invalidate otherwise usable prediction/ground-truth pairs.
    try:
        confidence_metrics = evaluate_prediction_confidence(
            valid_prediction_data,
            y_true,
        )
    except (KeyError, TypeError, ValueError, OSError) as exc:
        confidence_metrics = {
            "status": "unavailable_invalid_confidence_data",
            "reason": str(exc),
        }

    return {
        "prediction_files": prediction_files,
        "y_true": y_true,
        "y_pred": y_pred,
        "metrics": metrics,
        "confidence_metrics": confidence_metrics,
        "missing_dataset_files": missing_dataset_files,
        "invalid_files": invalid_files,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate prediction and optional confidence metrics."
    )
    parser.add_argument(
        "--reliability_diagram_dir",
        type=Path,
        default=None,
        help="Optional directory for per-agent raw/calibrated reliability SVGs",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("STAGE-3 RESULTS EVALUATION")
    print("=" * 60)
    print(f"Dataset directory: {DATASET_DIR}")
    print(f"Prediction directory: {PREDICTION_DIR}")

    results = evaluate_directories(DATASET_DIR, PREDICTION_DIR)
    metrics = results["metrics"]
    matrix = metrics["confusion_matrix"]

    print(f"Prediction files found: {len(results['prediction_files'])}")
    print("=" * 60)
    print("FINAL STAGE-3 EVALUATION RESULTS")
    print("=" * 60)
    print(f"Successfully evaluated        : {len(results['y_true'])}")
    print(
        f"Correct predictions           : "
        f"{sum(a == b for a, b in zip(results['y_true'], results['y_pred']))}"
    )
    print(
        f"Incorrect predictions         : "
        f"{sum(a != b for a, b in zip(results['y_true'], results['y_pred']))}"
    )
    print(f"Accuracy                      : {metrics['accuracy']:.4f}")
    print(f"Macro Precision               : {metrics['macro_precision']:.4f}")
    print(f"Macro Recall                  : {metrics['macro_recall']:.4f}")
    print(f"Macro F1                      : {metrics['macro_f1']:.4f}")
    print("=" * 60)

    print("\nCONFUSION MATRIX")
    print("Rows = Ground Truth; Columns = Prediction")
    print(f"{'':15}{LABELS[0]:12}{LABELS[1]:12}{LABELS[2]:12}")
    for index, label in enumerate(LABELS):
        print(
            f"{label:15}"
            f"{matrix[index][0]:<12}"
            f"{matrix[index][1]:<12}"
            f"{matrix[index][2]:<12}"
        )

    confidence_metrics = results["confidence_metrics"]
    print("\nCONFIDENCE / RELIABILITY EVALUATION")
    if confidence_metrics["status"] != "available":
        reason = confidence_metrics.get(
            "reason", "No valid confidence records were available."
        )
        print(f"Unavailable: {reason}")
    else:
        print(
            "Prediction metrics above remain separate from confidence "
            "calibration metrics."
        )
        print(
            f"Mean agent agreement: "
            f"{confidence_metrics['mean_agent_agreement']}"
        )
        print(
            f"Mean selected agent confidence: "
            f"{confidence_metrics['mean_selected_agent_confidence']}"
        )
        print(
            f"Mean evidence strength: "
            f"{confidence_metrics['mean_evidence_strength']}"
        )
        print(
            f"Mean reliability index (not a calibrated probability): "
            f"{confidence_metrics['mean_reliability_index']}"
        )
        for role, scores in confidence_metrics["agent_calibration"].items():
            raw = scores["raw"]
            if raw.get("status") == "unavailable_no_probability_records":
                print(f"Fact Checker {role} calibration: unavailable")
            else:
                print(
                    f"Fact Checker {role} raw ECE: "
                    f"{raw['ece']['ece']:.4f}; multiclass Brier: "
                    f"{raw['multiclass_brier_score']:.4f}"
                )
                if args.reliability_diagram_dir is not None:
                    args.reliability_diagram_dir.mkdir(
                        parents=True, exist_ok=True
                    )
                    reliability_diagram_svg(
                        raw,
                        args.reliability_diagram_dir
                        / f"fact_checker_{role}_raw.svg",
                    )
            calibrated = scores["calibrated"]
            if calibrated.get("status") == "not_fitted_or_unavailable":
                print(f"Fact Checker {role} calibrated metrics: not fitted")
            else:
                print(
                    f"Fact Checker {role} calibrated ECE: "
                    f"{calibrated['ece']['ece']:.4f}; multiclass Brier: "
                    f"{calibrated['multiclass_brier_score']:.4f}"
                )
                if args.reliability_diagram_dir is not None:
                    args.reliability_diagram_dir.mkdir(
                        parents=True, exist_ok=True
                    )
                    reliability_diagram_svg(
                        calibrated,
                        args.reliability_diagram_dir
                        / f"fact_checker_{role}_calibrated.svg",
                    )
        print(
            "Reliability category distribution and observed correctness: "
            f"{confidence_metrics['reliability_category_distribution']}"
        )

    if results["missing_dataset_files"]:
        print(
            f"Missing RAWFC files: "
            f"{len(results['missing_dataset_files'])}"
        )
    if results["invalid_files"]:
        print(f"Invalid prediction files: {len(results['invalid_files'])}")


if __name__ == "__main__":
    main()
