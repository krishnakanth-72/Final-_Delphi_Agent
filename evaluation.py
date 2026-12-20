import argparse
from collections import Counter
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


def evaluate_directories(dataset_dir, prediction_dir, verbose=False):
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
            if verbose:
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
            if verbose:
                status = "CORRECT" if true_label == predicted_label else "WRONG"
                print(
                    f"{filename}: Ground Truth = {true_label}, "
                    f"Prediction = {predicted_label}, {status}"
                )
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            invalid_files.append(filename)
            if verbose:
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


def _format_score(value):
    return f"{value:.4f}" if isinstance(value, (int, float)) else "N/A"


def _print_section(title):
    print(f"\n{title}")
    print("-" * max(60, len(title)))


def _build_dashboard(results, output_path):
    if results is None:
        zero_categories = {
            category: {"count": 0, "correct": 0, "accuracy": 0}
            for category in ("HIGH", "MEDIUM", "LOW")
        }
        zero_agent_metrics = {
            "status": "placeholder",
            "ece": {"ece": 0},
            "multiclass_brier_score": 0,
        }
        data = {
            "labels": list(LABELS),
            "evaluated": 0,
            "correct": 0,
            "incorrect": 0,
            "metrics": {
                "accuracy": 0,
                "precision": 0,
                "recall": 0,
                "f1": 0,
            },
            "actualCounts": {label: 0 for label in LABELS},
            "predictedCounts": {label: 0 for label in LABELS},
            "confidence": {
                "status": "placeholder",
                "agreement": 0,
                "selectedConfidence": 0,
                "evidenceStrength": 0,
                "reliabilityIndex": 0,
                "categories": zero_categories,
                "agents": {
                    role: {
                        "raw": dict(zero_agent_metrics),
                        "calibrated": dict(zero_agent_metrics),
                    }
                    for role in ("P", "M", "N")
                },
            },
            "confusionMatrix": [[0 for _ in LABELS] for _ in LABELS],
        }
    else:
        metrics = results["metrics"]
        confidence = results["confidence_metrics"]
        y_true = results["y_true"]
        y_pred = results["y_pred"]
        correct = sum(
            actual == predicted for actual, predicted in zip(y_true, y_pred)
        )
        data = {
            "labels": list(LABELS),
            "evaluated": len(y_true),
            "correct": correct,
            "incorrect": len(y_true) - correct,
            "metrics": {
                "accuracy": metrics["accuracy"],
                "precision": metrics["macro_precision"],
                "recall": metrics["macro_recall"],
                "f1": metrics["macro_f1"],
            },
            "actualCounts": dict(Counter(y_true)),
            "predictedCounts": dict(Counter(y_pred)),
            "confidence": {
                "status": confidence["status"],
                "agreement": confidence.get("mean_agent_agreement"),
                "selectedConfidence": confidence.get(
                    "mean_selected_agent_confidence"
                ),
                "evidenceStrength": confidence.get("mean_evidence_strength"),
                "reliabilityIndex": confidence.get("mean_reliability_index"),
                "categories": confidence.get(
                    "reliability_category_distribution", {}
                ),
                "agents": confidence.get("agent_calibration", {}),
            },
            "confusionMatrix": metrics["confusion_matrix"].tolist(),
        }
    data_json = json.dumps(data, ensure_ascii=True).replace("<", "\\u003c")
    document = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RAWFC Evaluation Dashboard</title>
<style>
:root{color-scheme:light;--ink:#172b4d;--muted:#60718a;--line:#e4eaf2;--blue:#3569c8;--teal:#159b8a;--red:#d45b67;--surface:#fff;--bg:#f4f7fb}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 "Segoe UI",Arial,sans-serif}
main{max-width:1180px;margin:0 auto;padding:36px 26px 56px}.top{margin-bottom:26px}.eyebrow{color:var(--blue);font-size:12px;font-weight:700;letter-spacing:.13em;text-transform:uppercase}
h1{font-size:30px;line-height:1.2;margin:7px 0;color:#142744}h2{font-size:18px;margin:0 0 18px}.subtitle{color:var(--muted);margin:0}
.cards{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:14px;margin:22px 0}
.card,.panel{background:var(--surface);border:1px solid var(--line);border-radius:13px;box-shadow:0 4px 14px #253c5b0a}
.card{padding:18px}.card-label{color:var(--muted);font-size:13px}.card-value{font-size:27px;font-weight:700;margin-top:8px;letter-spacing:-.03em}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}.panel{padding:22px;margin-bottom:18px}.chart-wrap{min-height:220px;display:flex;align-items:center;justify-content:center}
.legend{display:flex;justify-content:center;gap:22px;color:var(--muted);font-size:13px;margin-top:10px}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:7px}
.metric-bars,.confidence-list,.reliability-list{display:grid;gap:13px}.bar-row{display:grid;grid-template-columns:112px 1fr 54px;gap:12px;align-items:center;font-size:13px}
.bar-track{height:12px;background:#edf1f7;border-radius:9px;overflow:hidden}.bar-fill{height:100%;border-radius:9px;background:var(--blue)}
.matrix{width:100%;border-collapse:separate;border-spacing:5px;text-align:center}.matrix th{font-weight:600;color:var(--muted);font-size:13px;padding:8px}.matrix td{height:55px;border-radius:8px;font-weight:700}
.distribution{display:grid;gap:15px}.distribution-row{display:grid;grid-template-columns:90px 1fr 1fr;gap:10px;align-items:center;font-size:13px}
.dist-pair{display:flex;align-items:center;gap:8px}.dist-track{height:9px;flex:1;background:#edf1f7;border-radius:8px;overflow:hidden}.dist-fill{height:100%;border-radius:8px}
.confidence-list{grid-template-columns:repeat(2,minmax(0,1fr))}.confidence-item{padding:14px;background:#f7f9fc;border-radius:9px}.confidence-item span{display:block;color:var(--muted);font-size:12px}.confidence-item strong{display:block;font-size:20px;margin-top:4px}
.agent-table{width:100%;border-collapse:collapse;font-size:13px;margin-top:18px}.agent-table th,.agent-table td{text-align:left;padding:9px;border-bottom:1px solid var(--line)}.agent-table th{color:var(--muted);font-weight:600}
.note{color:var(--muted);font-size:12px;margin:14px 0 0}.empty{color:var(--muted);text-align:center;padding:30px}.placeholder-note{display:inline-block;margin-top:12px;padding:8px 12px;border-radius:8px;background:#fff3cd;color:#755f16;font-size:13px;font-weight:600}
footer{text-align:center;color:var(--muted);font-size:12px;margin-top:12px}
@media(max-width:850px){.cards{grid-template-columns:repeat(2,minmax(0,1fr))}.grid{grid-template-columns:1fr}}
@media(max-width:480px){main{padding:24px 14px}.cards{gap:9px}.card{padding:14px}.card-value{font-size:22px}.panel{padding:16px}.bar-row{grid-template-columns:90px 1fr 45px}.distribution-row{grid-template-columns:70px 1fr 1fr}.confidence-list{grid-template-columns:1fr}}
@media print{body{background:#fff}.card,.panel{box-shadow:none;break-inside:avoid}main{max-width:none;padding:12px}}
</style>
</head>
<body>
<main>
<header class="top"><div class="eyebrow">Stage 3 | Evaluation</div><h1>RAWFC Evaluation Dashboard</h1><p class="subtitle" id="report-status">Prediction quality, class-level outcomes, and reliability overview</p></header>
<section class="cards" id="summary-cards" aria-label="Summary metrics"></section>
<div class="grid">
<section class="panel"><h2>Correct vs. incorrect predictions</h2><div class="chart-wrap" id="outcome-chart"></div><div class="legend"><span><i class="dot" style="background:#159b8a"></i>Correct</span><span><i class="dot" style="background:#d45b67"></i>Incorrect</span></div></section>
<section class="panel"><h2>Overall performance metrics</h2><div class="metric-bars" id="performance-chart"></div></section>
</div>
<div class="grid">
<section class="panel"><h2>Confusion matrix</h2><div id="confusion-chart"></div><p class="note">Rows are actual classes; columns are predicted classes. Cells show actual counts.</p></section>
<section class="panel"><h2>Ground truth vs. predicted distribution</h2><div class="distribution" id="distribution-chart"></div><div class="legend"><span><i class="dot" style="background:#3569c8"></i>Ground truth</span><span><i class="dot" style="background:#54b9ab"></i>Predicted</span></div></section>
</div>
<section class="panel"><h2>Agent confidence and agreement</h2><div id="confidence-chart"></div><p class="note">Reliability index is a composite index, not a calibrated probability.</p></section>
<section class="panel"><h2>Reliability category accuracy</h2><div class="reliability-list" id="reliability-chart"></div></section>
<footer>Generated locally by evaluation.py | No external chart libraries or server required</footer>
</main>
<script>
const DATA = __EVALUATION_DATA__;
const labels = {"true":"True","half-true":"Half-true","false":"False"};
const metricNames = [["accuracy","Accuracy"],["precision","Precision"],["recall","Recall"],["f1","F1-score"]];
const pct = value => value == null ? "N/A" : `${(value*100).toFixed(2)}%`;
const score = value => value == null ? "N/A" : Number(value).toFixed(4);
const escapeHTML = value => String(value).replace(/[&<>"']/g, character => ({
  "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"
}[character]));
document.getElementById("summary-cards").innerHTML = [
  ["Accuracy",pct(DATA.metrics.accuracy)],["Precision",pct(DATA.metrics.precision)],
  ["Recall",pct(DATA.metrics.recall)],["F1-score",pct(DATA.metrics.f1)],
  ["Evaluated claims",DATA.evaluated.toLocaleString()]
].map(([label,value])=>`<div class="card"><div class="card-label">${label}</div><div class="card-value">${value}</div></div>`).join("");
const circumference = 2*Math.PI*76;
const correctFraction = DATA.evaluated ? DATA.correct/DATA.evaluated : 0;
document.getElementById("outcome-chart").innerHTML = `<svg viewBox="0 0 220 190" role="img" aria-label="${DATA.correct} correct and ${DATA.incorrect} incorrect predictions" width="220" height="190"><circle cx="110" cy="94" r="76" fill="none" stroke="#edf1f7" stroke-width="24"/><circle cx="110" cy="94" r="76" fill="none" stroke="#159b8a" stroke-width="24" stroke-dasharray="${circumference*correctFraction} ${circumference}" transform="rotate(-90 110 94)"/><text x="110" y="91" text-anchor="middle" fill="#172b4d" font-size="29" font-weight="700">${pct(DATA.metrics.accuracy)}</text><text x="110" y="115" text-anchor="middle" fill="#60718a" font-size="12">accuracy</text></svg>`;
document.getElementById("performance-chart").innerHTML = metricNames.map(([key,label])=>`<div class="bar-row"><span>${label}</span><div class="bar-track"><div class="bar-fill" style="width:${Math.max(0,Math.min(1,DATA.metrics[key]||0))*100}%"></div></div><strong>${pct(DATA.metrics[key])}</strong></div>`).join("");
const maximum = Math.max(1,...DATA.confusionMatrix.flat());
document.getElementById("confusion-chart").innerHTML = `<table class="matrix"><thead><tr><th>Actual / Predicted</th>${DATA.labels.map(label=>`<th>${labels[label]}</th>`).join("")}</tr></thead><tbody>${DATA.confusionMatrix.map((row,index)=>`<tr><th>${labels[DATA.labels[index]]}</th>${row.map(value=>`<td style="background:rgba(53,105,200,${0.08+0.48*value/maximum})">${value}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
const distributionMax = Math.max(1,...DATA.labels.flatMap(label=>[DATA.actualCounts[label]||0,DATA.predictedCounts[label]||0]));
document.getElementById("distribution-chart").innerHTML = DATA.labels.map(label=>`<div class="distribution-row"><strong>${labels[label]}</strong><div class="dist-pair"><div class="dist-track"><div class="dist-fill" style="width:${100*(DATA.actualCounts[label]||0)/distributionMax}%;background:#3569c8"></div></div><span>${DATA.actualCounts[label]||0}</span></div><div class="dist-pair"><div class="dist-track"><div class="dist-fill" style="width:${100*(DATA.predictedCounts[label]||0)/distributionMax}%;background:#54b9ab"></div></div><span>${DATA.predictedCounts[label]||0}</span></div></div>`).join("");
const confidence = DATA.confidence;
if (DATA.evaluated === 0) {
  const status = document.getElementById("report-status");
  status.classList.add("placeholder-note");
  status.textContent = "No evaluation results yet. All displayed zeros are placeholders; run evaluation.py to populate this dashboard.";
}
const confidenceItems = [["Mean agent agreement",confidence.agreement],["Mean selected agent confidence",confidence.selectedConfidence],["Mean evidence strength",confidence.evidenceStrength],["Mean reliability index",confidence.reliabilityIndex]];
const agentRows = Object.entries(confidence.agents||{}).map(([role,values])=>`<tr><td>Fact Checker ${escapeHTML(role)}</td><td>${values.raw?.status==="unavailable_no_probability_records"?"N/A":score(values.raw?.ece?.ece)}</td><td>${score(values.raw?.multiclass_brier_score)}</td><td>${values.calibrated?.status==="not_fitted_or_unavailable"?"N/A":score(values.calibrated?.ece?.ece)}</td><td>${score(values.calibrated?.multiclass_brier_score)}</td></tr>`).join("");
document.getElementById("confidence-chart").innerHTML = confidence.status.startsWith("unavailable_") ? `<div class="empty">Confidence and agreement data unavailable.</div>` : `<div class="confidence-list">${confidenceItems.map(([label,value])=>`<div class="confidence-item"><span>${label}</span><strong>${score(value)}</strong></div>`).join("")}</div><table class="agent-table"><thead><tr><th>Agent</th><th>Raw ECE</th><th>Raw Brier</th><th>Calibrated ECE</th><th>Calibrated Brier</th></tr></thead><tbody>${agentRows||'<tr><td colspan="5">No per-agent calibration records</td></tr>'}</tbody></table>`;
const categories = Object.entries(confidence.categories||{});
document.getElementById("reliability-chart").innerHTML = confidence.status.startsWith("unavailable_") || !categories.length ? `<div class="empty">Reliability category results unavailable.</div>` : categories.map(([category,stats])=>`<div class="bar-row"><span>${escapeHTML(category)}</span><div class="bar-track"><div class="bar-fill" style="width:${Math.max(0,Math.min(1,stats.accuracy||0))*100}%;background:${category==="HIGH"?"#159b8a":category==="LOW"?"#d45b67":"#d4a437"}"></div></div><strong>${pct(stats.accuracy)}</strong><span style="grid-column:2/4;color:#60718a;font-size:12px">${stats.correct} correct of ${stats.count} claims</span></div>`).join("");
</script>
</body>
</html>
"""
    output_path.write_text(
        document.replace("__EVALUATION_DATA__", data_json),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate prediction and optional confidence metrics."
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print individual claim results and file-level warnings.",
    )
    parser.add_argument(
        "--reliability_diagram_dir",
        type=Path,
        default=None,
        help="Optional directory for per-agent raw/calibrated reliability SVGs",
    )
    args = parser.parse_args()

    dashboard_path = Path(__file__).resolve().with_name(
        "evaluation_dashboard.html"
    )
    _build_dashboard(None, dashboard_path)

    print("=" * 68)
    print("STAGE 3  |  RAWFC EVALUATION")
    print("=" * 68)
    if args.verbose:
        _print_section("Verbose Claim Details")
    results = evaluate_directories(
        DATASET_DIR, PREDICTION_DIR, verbose=args.verbose
    )
    metrics = results["metrics"]
    matrix = metrics["confusion_matrix"]
    evaluated = len(results["y_true"])
    correct = sum(
        actual == predicted
        for actual, predicted in zip(results["y_true"], results["y_pred"])
    )
    incorrect = evaluated - correct
    confidence_metrics = results["confidence_metrics"]

    _print_section("Dataset Overview")
    print(f"{'Dataset directory':<28} {DATASET_DIR}")
    print(f"{'Prediction directory':<28} {PREDICTION_DIR}")
    print(f"{'Prediction files found':<28} {len(results['prediction_files']):,}")
    print(f"{'Claims successfully evaluated':<28} {evaluated:,}")
    print(f"{'Missing dataset files':<28} {len(results['missing_dataset_files']):,}")
    print(f"{'Invalid prediction files':<28} {len(results['invalid_files']):,}")

    _print_section("Overall Performance Metrics")
    print(f"{'Metric':<26}{'Score':>12}")
    print(f"{'-' * 38}")
    for label, key in (
        ("Accuracy", "accuracy"),
        ("Macro precision", "macro_precision"),
        ("Macro recall", "macro_recall"),
        ("Macro F1-score", "macro_f1"),
    ):
        print(f"{label:<26}{_format_score(metrics[key]):>12}")

    _print_section("Confusion Matrix")
    print("Rows = actual class; columns = predicted class")
    column_width = 13
    print(f"{'Actual':<14}" + "".join(
        f"{label:>{column_width}}" for label in LABELS
    ))
    for index, label in enumerate(LABELS):
        print(f"{label:<14}" + "".join(
            f"{int(matrix[index][column]):>{column_width},}"
            for column in range(len(LABELS))
        ))

    _print_section("Agent Confidence and Agreement")
    if confidence_metrics["status"] != "available":
        reason = confidence_metrics.get(
            "reason", "No valid confidence records were available."
        )
        print(f"Unavailable: {reason}")
    else:
        for label, key in (
            ("Mean agent agreement", "mean_agent_agreement"),
            ("Mean selected agent confidence", "mean_selected_agent_confidence"),
            ("Mean evidence strength", "mean_evidence_strength"),
            ("Mean reliability index (composite)", "mean_reliability_index"),
        ):
            print(f"{label:<42}{_format_score(confidence_metrics.get(key)):>10}")

    _print_section("Reliability Analysis")
    if confidence_metrics["status"] != "available":
        print("Reliability and calibration results unavailable.")
    else:
        print(
            f"{'Agent':<21}{'Raw ECE':>12}{'Raw Brier':>13}"
            f"{'Calibrated ECE':>17}{'Calibrated Brier':>19}"
        )
        for role, scores in confidence_metrics["agent_calibration"].items():
            raw = scores["raw"]
            calibrated = scores["calibrated"]
            raw_available = (
                raw.get("status") != "unavailable_no_probability_records"
            )
            calibrated_available = (
                calibrated.get("status") != "not_fitted_or_unavailable"
            )
            raw_ece = raw.get("ece", {}).get("ece") if raw_available else None
            raw_brier = raw.get("multiclass_brier_score") if raw_available else None
            calibrated_ece = (
                calibrated.get("ece", {}).get("ece")
                if calibrated_available else None
            )
            calibrated_brier = (
                calibrated.get("multiclass_brier_score")
                if calibrated_available else None
            )
            print(
                f"{'Fact Checker ' + role:<21}"
                f"{_format_score(raw_ece):>12}"
                f"{_format_score(raw_brier):>13}"
                f"{_format_score(calibrated_ece):>17}"
                f"{_format_score(calibrated_brier):>19}"
            )
            if args.reliability_diagram_dir is not None:
                args.reliability_diagram_dir.mkdir(parents=True, exist_ok=True)
                if raw_available:
                    reliability_diagram_svg(
                        raw,
                        args.reliability_diagram_dir
                        / f"fact_checker_{role}_raw.svg",
                    )
                if calibrated_available:
                    reliability_diagram_svg(
                        calibrated,
                        args.reliability_diagram_dir
                        / f"fact_checker_{role}_calibrated.svg",
                    )

        print(f"\n{'Category':<16}{'Claims':>10}{'Correct':>10}{'Accuracy':>12}")
        for category, values in confidence_metrics[
            "reliability_category_distribution"
        ].items():
            print(
                f"{category:<16}{values['count']:>10,}"
                f"{values['correct']:>10,}"
                f"{_format_score(values['accuracy']):>12}"
            )
        print("ECE = expected calibration error; Brier = multiclass Brier score.")
        print(
            "Reliability index is a composite index, "
            "not a calibrated probability."
        )

    _print_section("Final Summary")
    print(f"{'Correct predictions':<28}{correct:>8,} / {evaluated:,}")
    print(f"{'Incorrect predictions':<28}{incorrect:>8,} / {evaluated:,}")
    print(f"{'Accuracy':<28}{_format_score(metrics['accuracy']):>8}")

    _build_dashboard(results, dashboard_path)
    print(f"\nDashboard generated: {dashboard_path}")


if __name__ == "__main__":
    main()
