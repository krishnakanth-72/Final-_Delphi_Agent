"""Confidence and evidence-based reliability scoring utilities.

The composite reliability score is a provisional index, not a probability of
correctness. Calibration and weight fitting require genuine labeled
prediction records from the appropriate RAWFC split.
"""

import argparse
import json
import math
from pathlib import Path


LABELS = ("True", "Half", "False")
AGENT_ROLES = ("P", "M", "N")
DEFAULT_WEIGHTS = {
    "agreement": 1 / 3,
    "confidence": 1 / 3,
    "evidence_strength": 1 / 3,
}
DEFAULT_THRESHOLDS = {
    "low_below": 0.50,
    "high_at_or_above": 0.75,
}
SCOPE_WEIGHTS = {"FULL": 1.0, "PARTIAL": 0.5, "UNCLEAR": 0.0}
DEFAULT_BREADTH_SATURATION = 3
PROVISIONAL_MIN_TRAINING_RECORDS = 30


def normalize_label(label):
    if not isinstance(label, str):
        raise ValueError("Class label must be a string.")
    normalized = label.strip().lower().replace("_", "-").replace(" ", "-")
    if normalized == "true":
        return "True"
    if normalized in {"half", "half-true", "halftrue"}:
        return "Half"
    if normalized == "false":
        return "False"
    raise ValueError(
        f"Unsupported class label {label!r}; expected True, Half, or False."
    )


def validate_class_probabilities(probabilities, tolerance=1e-6):
    if not isinstance(probabilities, dict):
        raise ValueError("class_probabilities must be a JSON object.")
    if set(probabilities) != set(LABELS):
        raise ValueError(
            "class_probabilities must contain exactly True, Half, and False."
        )

    validated = {}
    for label in LABELS:
        value = probabilities[label]
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise ValueError(
                f"Probability for {label} must be a finite number from 0 to 1."
            )
        validated[label] = float(value)

    if not math.isclose(sum(validated.values()), 1.0, abs_tol=tolerance):
        raise ValueError("class_probabilities must sum to 1.")
    return validated


def validate_prediction_probabilities(prediction, probabilities):
    normalized_prediction = normalize_label(prediction)
    validated = validate_class_probabilities(probabilities)
    maximum = max(validated.values())
    if not math.isclose(
        validated[normalized_prediction], maximum, abs_tol=1e-12
    ):
        raise ValueError(
            "Prediction must match a class with the highest probability."
        )
    return normalized_prediction, validated


def predicted_class_confidence(prediction, probabilities):
    if probabilities is None:
        return None
    normalized_prediction, validated = validate_prediction_probabilities(
        prediction, probabilities
    )
    return validated[normalized_prediction]


def validate_weights(weights):
    if not isinstance(weights, dict):
        raise ValueError("Reliability weights must be an object.")
    required = set(DEFAULT_WEIGHTS)
    if set(weights) != required:
        raise ValueError(
            "Weights must contain agreement, confidence, and evidence_strength."
        )
    validated = {}
    for name in DEFAULT_WEIGHTS:
        value = weights[name]
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"Weight {name!r} must be a finite non-negative number.")
        validated[name] = float(value)
    if not math.isclose(sum(validated.values()), 1.0, abs_tol=1e-9):
        raise ValueError("Reliability weights must sum to 1.")
    return validated


def validate_thresholds(thresholds):
    if not isinstance(thresholds, dict) or set(thresholds) != set(
        DEFAULT_THRESHOLDS
    ):
        raise ValueError(
            "Thresholds must contain low_below and high_at_or_above."
        )
    low = thresholds["low_below"]
    high = thresholds["high_at_or_above"]
    if any(
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or not 0 <= value <= 1
        for value in (low, high)
    ):
        raise ValueError("Reliability thresholds must be between 0 and 1.")
    if low >= high:
        raise ValueError("The low threshold must be less than the high threshold.")
    return {"low_below": float(low), "high_at_or_above": float(high)}


def calculate_agent_agreement(agent_responses):
    if not isinstance(agent_responses, dict):
        raise ValueError("Agent responses must be an object keyed by role.")
    predictions = {}
    for role in AGENT_ROLES:
        response = agent_responses.get(role)
        if response is None:
            continue
        if not isinstance(response, dict):
            raise ValueError(f"Fact Checker {role} response must be an object.")
        predictions[role] = normalize_label(response.get("prediction"))

    if not predictions:
        return {
            "score": None,
            "unanimous": None,
            "valid_agent_count": 0,
            "predictions": predictions,
            "status": "unavailable_no_valid_agent_predictions",
        }

    counts = {}
    for prediction in predictions.values():
        counts[prediction] = counts.get(prediction, 0) + 1
    score = max(counts.values()) / len(predictions)
    return {
        "score": score,
        "unanimous": len(counts) == 1 and len(predictions) == len(AGENT_ROLES),
        "valid_agent_count": len(predictions),
        "predictions": predictions,
        "status": (
            "complete"
            if len(predictions) == len(AGENT_ROLES)
            else "incomplete_missing_agent_predictions"
        ),
    }


def average_agent_confidence(agent_scores):
    if not isinstance(agent_scores, dict):
        raise ValueError("Agent scores must be an object keyed by role.")
    values = []
    for role in AGENT_ROLES:
        role_scores = agent_scores.get(role)
        if role_scores is None:
            values.append(None)
            continue
        if not isinstance(role_scores, dict):
            raise ValueError(f"Agent scores for role {role} must be an object.")
        values.append(role_scores.get("raw_confidence"))
    if any(value is None for value in values):
        return None
    if any(
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or not 0 <= value <= 1
        for value in values
    ):
        raise ValueError("Agent confidence values must be between 0 and 1.")
    return sum(values) / len(AGENT_ROLES)


def apply_temperature_scaling(probabilities, temperature):
    validated = validate_class_probabilities(probabilities)
    if (
        not isinstance(temperature, (int, float))
        or isinstance(temperature, bool)
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError("Calibration temperature must be a positive number.")

    epsilon = 1e-12
    logits = [
        math.log(max(validated[label], epsilon)) / temperature
        for label in LABELS
    ]
    maximum = max(logits)
    exponentials = [math.exp(value - maximum) for value in logits]
    denominator = sum(exponentials)
    return {
        label: value / denominator
        for label, value in zip(LABELS, exponentials)
    }


def _report_group_keys(assessment):
    keys = set()
    report_index = assessment.get("report_index")
    duplicate_indices = assessment.get("duplicate_report_indices", [])
    if not isinstance(duplicate_indices, list) or any(
        not isinstance(index, (str, int)) or isinstance(index, bool)
        for index in duplicate_indices
    ):
        raise ValueError("duplicate_report_indices must be a list of IDs.")
    if report_index is not None:
        if not isinstance(report_index, (str, int)) or isinstance(report_index, bool):
            raise ValueError("report_index must be a string or integer.")
        keys.add(f"report:{report_index}")
        keys.update(f"report:{index}" for index in duplicate_indices)
    report_id = assessment.get("report_id")
    if isinstance(report_id, str) and report_id.strip():
        keys.add(f"report_id:{report_id.strip()}")
    source_link = assessment.get("source_link")
    if isinstance(source_link, str) and source_link.strip():
        keys.add(f"source_link:{source_link.strip().casefold()}")
    return keys or {"unknown_source"}


def calculate_evidence_strength(
    evidence_assessments,
    contradictions=None,
    verification_status=None,
    verification_summary=None,
    breadth_saturation=DEFAULT_BREADTH_SATURATION,
):
    if (
        not isinstance(breadth_saturation, int)
        or isinstance(breadth_saturation, bool)
        or breadth_saturation <= 0
    ):
        raise ValueError("breadth_saturation must be a positive integer.")
    if contradictions is not None and not isinstance(contradictions, list):
        raise ValueError("Contradictions must be a list.")

    if verification_status in {"failed", "error"}:
        return {
            "score": None,
            "components": None,
            "status": "unavailable_verification_failed",
            "limitations": ["Evidence verification failed."],
            "details": {},
        }
    if not isinstance(evidence_assessments, list):
        return {
            "score": None,
            "components": None,
            "status": "unavailable_structured_assessments_missing",
            "limitations": ["Structured evidence assessments are unavailable."],
            "details": {},
        }
    if not evidence_assessments:
        explicitly_empty = (
            verification_status == "no_evidence"
            or (
                isinstance(verification_summary, dict)
                and verification_summary.get("overall_status") == "no_evidence"
            )
        )
        if not explicitly_empty:
            return {
                "score": None,
                "components": None,
                "status": "unavailable_empty_assessments",
                "limitations": ["No verification status confirms an empty result."],
                "details": {},
            }
        return {
            "score": 0.0,
            "components": {
                "direct_evidence_coverage": 0.0,
                "scope_quality": 0.0,
                "report_breadth": 0.0,
                "evidence_consistency": 1.0,
            },
            "status": "complete_no_evidence",
            "limitations": ["No evidence was available for verification."],
            "details": {
                "relevant_report_groups": 0,
                "direct_evidence_report_groups": 0,
                "contradiction_pairs": 0,
                "source_provenance_incomplete": True,
            },
        }
    if contradictions is None:
        return {
            "score": None,
            "components": None,
            "status": "unavailable_contradiction_metadata_missing",
            "limitations": [
                "Contradiction metadata was not supplied; consistency cannot "
                "be assumed."
            ],
            "details": {},
        }
    if not isinstance(contradictions, list):
        raise ValueError("Contradictions must be a list.")

    assessments_by_index = {}
    group_sets = {}
    provenance_incomplete = False
    for assessment in evidence_assessments:
        if not isinstance(assessment, dict):
            raise ValueError("Each evidence assessment must be an object.")
        index = assessment.get("evidence_index")
        if (
            not isinstance(index, int)
            or isinstance(index, bool)
            or index <= 0
            or index in assessments_by_index
        ):
            raise ValueError("Evidence indices must be unique positive integers.")
        if assessment.get("verification_status") != "success":
            return {
                "score": None,
                "components": None,
                "status": "unavailable_assessment_not_successfully_verified",
                "limitations": [
                    f"Evidence assessment {index} is not marked successful."
                ],
                "details": {},
            }
        relevance = assessment.get("relevance")
        classification = assessment.get("classification")
        scope = assessment.get("scope")
        if relevance not in {"RELEVANT", "IRRELEVANT", "UNCERTAIN"}:
            raise ValueError(f"Invalid evidence relevance {relevance!r}.")
        if classification not in {
            "SUPPORTS",
            "REFUTES",
            "NEUTRAL",
            "INSUFFICIENT",
        }:
            raise ValueError(f"Invalid evidence classification {classification!r}.")
        if scope not in SCOPE_WEIGHTS:
            raise ValueError(f"Invalid evidence scope {scope!r}.")
        if (
            relevance != "RELEVANT"
            and classification in {"SUPPORTS", "REFUTES"}
        ):
            raise ValueError("Only relevant evidence may directly support or refute.")
        group_sets[index] = _report_group_keys(assessment)
        assessments_by_index[index] = assessment
        if not any(
            assessment.get(field)
            for field in ("report_id", "source_domain", "source_link")
        ):
            provenance_incomplete = True

    parent = {}

    def find(value):
        parent.setdefault(value, value)
        if parent[value] != value:
            parent[value] = find(parent[value])
        return parent[value]

    def union(left, right):
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for keys in group_sets.values():
        key_list = sorted(keys)
        for key in key_list:
            find(key)
        for key in key_list[1:]:
            union(key_list[0], key)

    group_for_evidence = {
        index: find(next(iter(keys)))
        for index, keys in group_sets.items()
    }
    relevant_groups = set()
    direct_groups = set()
    scope_by_group = {}
    supporting_groups = set()
    refuting_groups = set()
    for index, assessment in assessments_by_index.items():
        group = group_for_evidence[index]
        if assessment["relevance"] == "RELEVANT":
            relevant_groups.add(group)
        if (
            assessment["relevance"] == "RELEVANT"
            and assessment["classification"] in {"SUPPORTS", "REFUTES"}
        ):
            direct_groups.add(group)
            scope_by_group[group] = max(
                scope_by_group.get(group, 0.0),
                SCOPE_WEIGHTS[assessment["scope"]],
            )
            if assessment["classification"] == "SUPPORTS":
                supporting_groups.add(group)
            else:
                refuting_groups.add(group)

    coverage = (
        len(direct_groups) / len(relevant_groups)
        if relevant_groups
        else 0.0
    )
    scope_quality = (
        sum(scope_by_group.values()) / len(scope_by_group)
        if scope_by_group
        else 0.0
    )
    breadth = min(1.0, len(direct_groups) / breadth_saturation)

    possible_opposing_group_pairs = len(supporting_groups) * len(refuting_groups)
    assessment_indices = set(assessments_by_index)
    contradiction_pairs = set()
    for contradiction in contradictions:
        if not isinstance(contradiction, dict):
            raise ValueError("Each contradiction must be an object.")
        indices = contradiction.get("evidence_indices")
        if (
            not isinstance(indices, list)
            or len(indices) != 2
            or any(
                not isinstance(index, int)
                or isinstance(index, bool)
                or index not in assessment_indices
                for index in indices
            )
            or indices[0] == indices[1]
        ):
            raise ValueError("Contradictions must reference two assessed items.")
        left, right = indices
        left_group = group_for_evidence[left]
        right_group = group_for_evidence[right]
        if (
            assessments_by_index[left]["classification"] == "SUPPORTS"
            and assessments_by_index[right]["classification"] == "REFUTES"
        ) or (
            assessments_by_index[left]["classification"] == "REFUTES"
            and assessments_by_index[right]["classification"] == "SUPPORTS"
        ):
            contradiction_pairs.add(frozenset((left_group, right_group)))

    consistency = (
        max(
            0.0,
            1.0 - len(contradiction_pairs) / possible_opposing_group_pairs,
        )
        if possible_opposing_group_pairs
        else 1.0
    )
    components = {
        "direct_evidence_coverage": coverage,
        "scope_quality": scope_quality,
        "report_breadth": breadth,
        "evidence_consistency": consistency,
    }
    score = math.prod(components.values())
    limitations = []
    if provenance_incomplete:
        limitations.append(
            "Some evidence has no source ID, domain, or link; distinct report "
            "indices are not proof of independent sources."
        )
    if not contradictions:
        limitations.append(
            "Consistency reflects only contradictions recorded by the verifier."
        )
    return {
        "score": score,
        "components": components,
        "status": "complete",
        "limitations": limitations,
        "details": {
            "relevant_report_groups": len(relevant_groups),
            "direct_evidence_report_groups": len(direct_groups),
            "supporting_report_groups": len(supporting_groups),
            "refuting_report_groups": len(refuting_groups),
            "contradiction_pairs": len(contradiction_pairs),
            "possible_opposing_group_pairs": possible_opposing_group_pairs,
            "source_provenance_incomplete": provenance_incomplete,
            "breadth_saturation": breadth_saturation,
        },
    }


def classify_reliability(score, thresholds=DEFAULT_THRESHOLDS):
    validated = validate_thresholds(thresholds)
    if score is None:
        return None
    if (
        not isinstance(score, (int, float))
        or isinstance(score, bool)
        or not math.isfinite(score)
        or not 0 <= score <= 1
    ):
        raise ValueError("Reliability score must be between 0 and 1.")
    if score >= validated["high_at_or_above"]:
        return "HIGH"
    if score >= validated["low_below"]:
        return "MEDIUM"
    return "LOW"


def compute_reliability_assessment(
    agent_responses,
    evidence_assessments,
    contradictions=None,
    verification_status=None,
    verification_summary=None,
    final_prediction=None,
    claim_id=None,
    weights=DEFAULT_WEIGHTS,
    thresholds=DEFAULT_THRESHOLDS,
    calibration_temperatures=None,
    breadth_saturation=DEFAULT_BREADTH_SATURATION,
    weight_status="provisional_equal_weights",
    threshold_status="provisional",
):
    validated_weights = validate_weights(weights)
    validated_thresholds = validate_thresholds(thresholds)
    if not isinstance(agent_responses, dict):
        raise ValueError("Latest agent responses must be an object.")
    if final_prediction is not None:
        normalize_label(final_prediction)

    temperatures = calibration_temperatures or {}
    if not isinstance(temperatures, dict):
        raise ValueError("Calibration temperatures must be an object.")
    agent_scores = {}
    missing_predictions = []
    missing_confidence = []
    for role in AGENT_ROLES:
        response = agent_responses.get(role)
        if not isinstance(response, dict):
            missing_predictions.append(role)
            agent_scores[role] = {
                "prediction": None,
                "raw_probabilities": None,
                "raw_confidence": None,
                "calibrated_probabilities": None,
                "calibrated_confidence": None,
            }
            missing_confidence.append(role)
            continue

        prediction = normalize_label(response.get("prediction"))
        raw_probabilities = response.get("class_probabilities")
        if raw_probabilities is None:
            raw_confidence = None
            calibrated_probabilities = None
            calibrated_confidence = None
            missing_confidence.append(role)
        else:
            prediction, raw_probabilities = validate_prediction_probabilities(
                prediction, raw_probabilities
            )
            raw_confidence = raw_probabilities[prediction]
            temperature = temperatures.get(role)
            calibrated_probabilities = (
                apply_temperature_scaling(raw_probabilities, temperature)
                if temperature is not None
                else None
            )
            calibrated_confidence = (
                calibrated_probabilities[prediction]
                if calibrated_probabilities is not None
                else None
            )
        agent_scores[role] = {
            "prediction": prediction,
            "raw_probabilities": raw_probabilities,
            "raw_confidence": raw_confidence,
            "calibrated_probabilities": calibrated_probabilities,
            "calibrated_confidence": calibrated_confidence,
        }

    agreement = calculate_agent_agreement(agent_responses)
    raw_average = average_agent_confidence(agent_scores)
    has_all_calibrated = all(
        agent_scores[role]["calibrated_confidence"] is not None
        for role in AGENT_ROLES
    )
    calibrated_average = (
        sum(
            agent_scores[role]["calibrated_confidence"]
            for role in AGENT_ROLES
        ) / len(AGENT_ROLES)
        if has_all_calibrated
        else None
    )
    selected_average = (
        calibrated_average if has_all_calibrated else raw_average
    )
    confidence_source = (
        "calibrated"
        if has_all_calibrated
        else "raw_uncalibrated"
        if raw_average is not None
        else "unavailable"
    )
    evidence_strength = calculate_evidence_strength(
        evidence_assessments,
        contradictions,
        verification_status,
        verification_summary,
        breadth_saturation,
    )

    incomplete_reasons = []
    if missing_predictions:
        incomplete_reasons.append(
            f"missing agent predictions: {', '.join(missing_predictions)}"
        )
    if missing_confidence:
        incomplete_reasons.append(
            f"missing agent probabilities: {', '.join(missing_confidence)}"
        )
    if agreement["score"] is None:
        incomplete_reasons.append("agent agreement unavailable")
    if evidence_strength["score"] is None:
        incomplete_reasons.append(
            f"evidence strength unavailable ({evidence_strength['status']})"
        )
    complete = not incomplete_reasons and selected_average is not None
    reliability_score = (
        validated_weights["agreement"] * agreement["score"]
        + validated_weights["confidence"] * selected_average
        + validated_weights["evidence_strength"] * evidence_strength["score"]
        if complete
        else None
    )
    score_status = "provisional" if complete else "incomplete"
    if incomplete_reasons:
        score_status += ": " + "; ".join(incomplete_reasons)

    calibrated_agent_count = sum(
        agent_scores[role]["calibrated_confidence"] is not None
        for role in AGENT_ROLES
    )
    return {
        "claim_id": claim_id,
        "final_prediction": final_prediction,
        "agent_scores": agent_scores,
        "agent_agreement": agreement,
        "average_agent_confidence": {
            "raw": raw_average,
            "calibrated": calibrated_average,
            "selected": selected_average,
            "source": confidence_source,
            "status": "complete" if selected_average is not None else "unavailable",
        },
        "evidence_strength": evidence_strength,
        "weights": validated_weights,
        "weight_status": weight_status,
        "thresholds": validated_thresholds,
        "threshold_status": threshold_status,
        "calibration_status": (
            "fitted_all_agents"
            if calibrated_agent_count == len(AGENT_ROLES)
            else "partially_fitted"
            if calibrated_agent_count
            else "not_fitted"
        ),
        "score_interpretation": "provisional_composite_index_not_probability",
        "reliability_score": reliability_score,
        "reliability_category": classify_reliability(
            reliability_score, validated_thresholds
        ),
        "score_status": score_status,
    }


def _negative_log_likelihood(records, temperature):
    total = 0.0
    for record in records:
        probabilities = apply_temperature_scaling(
            record["class_probabilities"], temperature
        )
        label = normalize_label(record["ground_truth"])
        total -= math.log(max(probabilities[label], 1e-12))
    return total / len(records)


def fit_temperature(records, min_samples=PROVISIONAL_MIN_TRAINING_RECORDS):
    if not isinstance(records, list):
        raise ValueError("Calibration records must be a list.")
    if (
        not isinstance(min_samples, int)
        or isinstance(min_samples, bool)
        or min_samples <= 0
    ):
        raise ValueError("min_samples must be a positive integer.")
    if len(records) < min_samples:
        raise ValueError(
            f"At least {min_samples} genuine training records are required "
            "to fit a temperature."
        )
    validated_records = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Each calibration record must be an object.")
        probabilities = validate_class_probabilities(
            record.get("class_probabilities")
        )
        validated_records.append({
            "class_probabilities": probabilities,
            "ground_truth": normalize_label(record.get("ground_truth")),
        })

    candidates = [
        math.exp(math.log(0.05) + index * (math.log(20.0 / 0.05) / 400))
        for index in range(401)
    ]
    best_temperature = min(
        candidates,
        key=lambda value: (
            _negative_log_likelihood(validated_records, value),
            abs(math.log(value)),
        ),
    )
    return {
        "temperature": best_temperature,
        "sample_count": len(validated_records),
        "training_objective": "multiclass_negative_log_likelihood",
        "training_nll": _negative_log_likelihood(
            validated_records, best_temperature
        ),
    }


def fit_agent_temperatures(records, split, min_samples=PROVISIONAL_MIN_TRAINING_RECORDS):
    if split != "train":
        raise ValueError("Calibration may only be fitted on the training split.")
    if not isinstance(records, list):
        raise ValueError("Calibration records must be a list.")
    by_agent = {role: [] for role in AGENT_ROLES}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Each calibration record must be an object.")
        role = record.get("agent")
        if role not in by_agent:
            raise ValueError(f"Unknown calibration agent role: {role!r}.")
        by_agent[role].append(record)
    fitted = {
        role: fit_temperature(agent_records, min_samples)
        for role, agent_records in by_agent.items()
    }
    return {
        "method": "per_agent_temperature_scaling",
        "fitted_on_split": "train",
        "label_order": list(LABELS),
        "agents": fitted,
    }


def expected_calibration_error(
    probability_vectors,
    true_labels,
    bins=10,
    predictions=None,
):
    if (
        not isinstance(bins, int)
        or isinstance(bins, bool)
        or bins <= 0
    ):
        raise ValueError("ECE bin count must be a positive integer.")
    if (
        not isinstance(probability_vectors, list)
        or not isinstance(true_labels, list)
        or len(probability_vectors) != len(true_labels)
        or not true_labels
    ):
        raise ValueError("ECE requires equal, non-empty probability and label lists.")
    if predictions is not None and len(predictions) != len(true_labels):
        raise ValueError("ECE prediction and label lists must have equal lengths.")
    observations = []
    for index, (probabilities, true_label) in enumerate(
        zip(probability_vectors, true_labels)
    ):
        probabilities = validate_class_probabilities(probabilities)
        if predictions is None:
            prediction = max(LABELS, key=lambda label: probabilities[label])
        else:
            prediction = normalize_label(predictions[index])
            validate_prediction_probabilities(prediction, probabilities)
        confidence = probabilities[prediction]
        observations.append((confidence, prediction == normalize_label(true_label)))

    ece = 0.0
    bin_results = []
    for bin_index in range(bins):
        lower = bin_index / bins
        upper = (bin_index + 1) / bins
        members = [
            item
            for item in observations
            if lower <= item[0] < upper
            or (bin_index == bins - 1 and item[0] == 1.0)
        ]
        if members:
            average_confidence = sum(item[0] for item in members) / len(members)
            accuracy = sum(item[1] for item in members) / len(members)
            ece += len(members) / len(observations) * abs(
                average_confidence - accuracy
            )
        else:
            average_confidence = None
            accuracy = None
        bin_results.append({
            "lower": lower,
            "upper": upper,
            "count": len(members),
            "average_confidence": average_confidence,
            "accuracy": accuracy,
        })
    return {"ece": ece, "bins": bins, "bin_results": bin_results}


def multiclass_brier_score(probability_vectors, true_labels):
    if (
        not isinstance(probability_vectors, list)
        or not isinstance(true_labels, list)
        or len(probability_vectors) != len(true_labels)
        or not true_labels
    ):
        raise ValueError("Brier score requires equal, non-empty input lists.")
    losses = []
    for probabilities, true_label in zip(probability_vectors, true_labels):
        probabilities = validate_class_probabilities(probabilities)
        expected = normalize_label(true_label)
        losses.append(sum(
            (probabilities[label] - float(label == expected)) ** 2
            for label in LABELS
        ))
    return sum(losses) / len(losses)


def evaluate_agent_calibration(records, bins=10):
    if not isinstance(records, list) or not records:
        raise ValueError("Calibration evaluation requires a non-empty record list.")
    if any(not isinstance(record, dict) for record in records):
        raise ValueError("Each calibration evaluation record must be an object.")
    vectors = [
        validate_class_probabilities(record.get("class_probabilities"))
        for record in records
    ]
    labels = [normalize_label(record["ground_truth"]) for record in records]
    predictions = [
        record.get("prediction")
        for record in records
    ]
    if any(prediction is None for prediction in predictions):
        predictions = None
    return {
        "sample_count": len(records),
        "ece": expected_calibration_error(
            vectors, labels, bins, predictions=predictions
        ),
        "multiclass_brier_score": multiclass_brier_score(vectors, labels),
    }


def evaluate_prediction_confidence(prediction_records, true_labels, bins=10):
    if (
        not isinstance(prediction_records, list)
        or not isinstance(true_labels, list)
    ):
        raise ValueError("Prediction records and true labels must be lists.")
    if len(prediction_records) != len(true_labels):
        raise ValueError("Prediction records and true labels must have equal lengths.")
    if any(not isinstance(record, dict) for record in prediction_records):
        raise ValueError("Each prediction record must be an object.")
    for label in true_labels:
        normalize_label(label)
    if not prediction_records:
        return {"status": "unavailable_no_prediction_records"}

    per_agent = {}
    for role in AGENT_ROLES:
        raw_records = []
        calibrated_records = []
        for prediction_record, true_label in zip(
            prediction_records, true_labels
        ):
            responses = prediction_record.get("agent_responses", {})
            response = responses.get(role) if isinstance(responses, dict) else None
            if not isinstance(response, dict):
                continue
            probabilities = response.get("class_probabilities")
            if probabilities is not None:
                raw_records.append({
                    "class_probabilities": probabilities,
                    "ground_truth": true_label,
                    "prediction": response.get("prediction"),
                })
            reliability = prediction_record.get("reliability_assessment", {})
            if not isinstance(reliability, dict):
                reliability = {}
            agent_score_rows = reliability.get("agent_scores", {})
            score = (
                agent_score_rows.get(role, {})
                if isinstance(agent_score_rows, dict)
                else {}
            )
            if not isinstance(score, dict):
                score = {}
            calibrated = score.get("calibrated_probabilities")
            if calibrated is not None:
                calibrated_records.append({
                    "class_probabilities": calibrated,
                    "ground_truth": true_label,
                    "prediction": score.get("prediction"),
                })
        per_agent[role] = {
            "raw": (
                evaluate_agent_calibration(raw_records, bins)
                if raw_records
                else {"status": "unavailable_no_probability_records"}
            ),
            "calibrated": (
                evaluate_agent_calibration(calibrated_records, bins)
                if calibrated_records
                else {"status": "not_fitted_or_unavailable"}
            ),
        }

    agreements = []
    selected_confidences = []
    evidence_strengths = []
    reliability_scores = []
    categories = {}
    for prediction_record in prediction_records:
        assessment = prediction_record.get("reliability_assessment", {})
        if not isinstance(assessment, dict):
            assessment = {}
        agreement_data = assessment.get("agent_agreement", {})
        agreement = (
            agreement_data.get("score")
            if isinstance(agreement_data, dict)
            else None
        )
        if agreement is not None:
            agreements.append(agreement)
        confidence_data = assessment.get("average_agent_confidence", {})
        confidence = (
            confidence_data.get("selected")
            if isinstance(confidence_data, dict)
            else None
        )
        if confidence is not None:
            selected_confidences.append(confidence)
        evidence_data = assessment.get("evidence_strength", {})
        evidence = (
            evidence_data.get("score")
            if isinstance(evidence_data, dict)
            else None
        )
        if evidence is not None:
            evidence_strengths.append(evidence)
        reliability = assessment.get("reliability_score")
        if reliability is not None:
            reliability_scores.append(reliability)
            category = assessment.get("reliability_category")
            categories.setdefault(category, {"count": 0, "correct": 0})

    for prediction_record, true_label in zip(prediction_records, true_labels):
        assessment = prediction_record.get("reliability_assessment", {})
        if not isinstance(assessment, dict):
            assessment = {}
        category = assessment.get("reliability_category")
        if category not in categories:
            continue
        categories[category]["count"] += 1
        categories[category]["correct"] += int(
            normalize_label(prediction_record.get("prediction")) ==
            normalize_label(true_label)
        )

    for category_stats in categories.values():
        category_stats["accuracy"] = (
            category_stats["correct"] / category_stats["count"]
            if category_stats["count"]
            else None
        )

    return {
        "status": "available",
        "sample_count": len(prediction_records),
        "agent_calibration": per_agent,
        "mean_agent_agreement": (
            sum(agreements) / len(agreements) if agreements else None
        ),
        "mean_selected_agent_confidence": (
            sum(selected_confidences) / len(selected_confidences)
            if selected_confidences
            else None
        ),
        "mean_evidence_strength": (
            sum(evidence_strengths) / len(evidence_strengths)
            if evidence_strengths
            else None
        ),
        "mean_reliability_index": (
            sum(reliability_scores) / len(reliability_scores)
            if reliability_scores
            else None
        ),
        "reliability_category_distribution": categories,
        "reliability_index_interpretation": (
            "Composite-index summaries only; not probability calibration."
        ),
    }


def reliability_diagram_svg(calibration_result, output_path):
    bins = calibration_result["ece"]["bin_results"]
    width = 520
    height = 520
    margin = 60
    plot_size = width - 2 * margin

    def point(x, y):
        return (
            margin + x * plot_size,
            margin + (1 - y) * plot_size,
        )

    marks = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<line x1="{margin}" y1="{margin}" '
        f'x2="{margin}" y2="{margin + plot_size}" stroke="black"/>',
        f'<line x1="{margin}" y1="{margin + plot_size}" '
        f'x2="{margin + plot_size}" y2="{margin + plot_size}" stroke="black"/>',
    ]
    start = point(0, 0)
    end = point(1, 1)
    marks.append(
        f'<line x1="{start[0]:.1f}" y1="{start[1]:.1f}" '
        f'x2="{end[0]:.1f}" y2="{end[1]:.1f}" stroke="#777" '
        'stroke-dasharray="5,5"/>'
    )
    plotted = []
    for entry in bins:
        if entry["count"] == 0:
            continue
        x, y = point(entry["average_confidence"], entry["accuracy"])
        plotted.append(f"{x:.1f},{y:.1f}")
        marks.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="#1769aa">'
            f'<title>n={entry["count"]}, confidence='
            f'{entry["average_confidence"]:.3f}, accuracy='
            f'{entry["accuracy"]:.3f}</title></circle>'
        )
    if plotted:
        marks.append(
            f'<polyline points="{" ".join(plotted)}" fill="none" '
            'stroke="#1769aa" stroke-width="2"/>'
        )
    marks.extend([
        f'<text x="{width / 2}" y="{height - 12}" text-anchor="middle">'
        "Mean predicted confidence</text>",
        f'<text x="16" y="{height / 2}" '
        'transform="rotate(-90 16 ' + str(height / 2) + ')" '
        'text-anchor="middle">Observed accuracy</text>',
        "</svg>",
    ])
    Path(output_path).write_text("\n".join(marks), encoding="utf-8")


def optimize_reliability_weights(
    validation_records,
    split,
    step=0.05,
    min_records=20,
):
    if split != "val":
        raise ValueError("Reliability weights may only be tuned on validation data.")
    if not isinstance(validation_records, list) or len(validation_records) < min_records:
        raise ValueError(
            f"At least {min_records} complete validation records are required."
        )
    if (
        not isinstance(step, (int, float))
        or isinstance(step, bool)
        or not math.isfinite(step)
        or not 0 < step <= 1
    ):
        raise ValueError("Weight search step must be between 0 and 1.")
    ticks = round(1 / step)
    if not math.isclose(ticks * step, 1.0, abs_tol=1e-9):
        raise ValueError("Weight search step must divide 1 evenly.")

    records = []
    for record in validation_records:
        components = {
            "agreement": record.get("agreement"),
            "confidence": record.get("confidence"),
            "evidence_strength": record.get("evidence_strength"),
        }
        target = record.get("correct")
        if any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or not 0 <= value <= 1
            for value in components.values()
        ) or not isinstance(target, (bool, int, float)) or target not in (
            True, False, 0, 1, 0.0, 1.0
        ):
            raise ValueError("Validation records require complete [0,1] signals.")
        records.append((components, float(target)))

    candidates = []
    for agreement_tick in range(ticks + 1):
        for confidence_tick in range(ticks - agreement_tick + 1):
            evidence_tick = ticks - agreement_tick - confidence_tick
            weights = {
                "agreement": agreement_tick / ticks,
                "confidence": confidence_tick / ticks,
                "evidence_strength": evidence_tick / ticks,
            }
            loss = 0.0
            for components, target in records:
                score = sum(
                    weights[name] * components[name]
                    for name in weights
                )
                loss += (score - target) ** 2
            loss /= len(records)
            equal_distance = sum(
                (weights[name] - 1 / 3) ** 2 for name in weights
            )
            candidates.append((loss, equal_distance, weights))
    loss, _, best_weights = min(
        candidates,
        key=lambda candidate: (
            candidate[0],
            candidate[1],
            tuple(candidate[2][name] for name in DEFAULT_WEIGHTS),
        ),
    )
    return {
        "weights": best_weights,
        "validation_brier_score": loss,
        "sample_count": len(records),
        "fitted_on_split": "val",
        "search_step": step,
        "optimization_objective": "squared_error_of_final_prediction_correctness",
    }


def optimize_reliability_thresholds(
    validation_records,
    split,
    min_bucket_size=10,
):
    if split != "val":
        raise ValueError("Reliability thresholds may only be selected on validation data.")
    if not isinstance(validation_records, list):
        raise ValueError("Validation records must be a list.")
    if (
        not isinstance(min_bucket_size, int)
        or isinstance(min_bucket_size, bool)
        or min_bucket_size <= 0
    ):
        raise ValueError("min_bucket_size must be a positive integer.")

    records = []
    for record in validation_records:
        if not isinstance(record, dict):
            raise ValueError("Each validation record must be an object.")
        score = record.get("score")
        correct = record.get("correct")
        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not math.isfinite(score)
            or not 0 <= score <= 1
            or not isinstance(correct, (bool, int, float))
            or correct not in (True, False, 0, 1, 0.0, 1.0)
        ):
            raise ValueError(
                "Threshold records require a [0,1] score and binary correctness."
            )
        records.append((float(score), float(correct)))
    if len(records) < min_bucket_size * 3:
        raise ValueError(
            "Validation data is too small to populate three reliability "
            f"categories with at least {min_bucket_size} records each."
        )

    distinct_scores = sorted({score for score, _ in records})
    candidates = {0.0, 1.0}
    for score in distinct_scores:
        candidates.add(score)
    for left, right in zip(distinct_scores, distinct_scores[1:]):
        candidates.add((left + right) / 2)
    candidates = sorted(candidates)

    best = None
    for low_threshold in candidates:
        for high_threshold in candidates:
            if low_threshold >= high_threshold:
                continue
            buckets = {"LOW": [], "MEDIUM": [], "HIGH": []}
            for score, correct in records:
                category = (
                    "HIGH"
                    if score >= high_threshold
                    else "MEDIUM"
                    if score >= low_threshold
                    else "LOW"
                )
                buckets[category].append(correct)
            if any(
                len(bucket) < min_bucket_size
                for bucket in buckets.values()
            ):
                continue
            accuracies = {
                category: sum(values) / len(values)
                for category, values in buckets.items()
            }
            if not (
                accuracies["LOW"]
                <= accuracies["MEDIUM"]
                <= accuracies["HIGH"]
            ):
                continue
            separation = accuracies["HIGH"] - accuracies["LOW"]
            distance_from_provisional = (
                abs(low_threshold - DEFAULT_THRESHOLDS["low_below"])
                + abs(
                    high_threshold
                    - DEFAULT_THRESHOLDS["high_at_or_above"]
                )
            )
            candidate = (
                separation,
                -distance_from_provisional,
                -low_threshold,
                -high_threshold,
                {
                    "low_below": low_threshold,
                    "high_at_or_above": high_threshold,
                },
                accuracies,
                {category: len(values) for category, values in buckets.items()},
            )
            if best is None or candidate[:4] > best[:4]:
                best = candidate
    if best is None:
        raise ValueError(
            "Validation scores cannot form three sufficiently populated "
            "reliability categories with non-decreasing observed accuracy."
        )
    return {
        "thresholds": validate_thresholds(best[4]),
        "threshold_status": "validation_selected",
        "fitted_on_split": "val",
        "sample_count": len(records),
        "category_accuracy": best[5],
        "category_counts": best[6],
        "optimization_objective": (
            "maximize_high_minus_low_accuracy_with_monotonic_categories"
        ),
    }


def validate_split_paths(prediction_dir, dataset_dir, split):
    if split not in {"train", "val", "test"}:
        raise ValueError("Split must be train, val, or test.")
    for directory in (Path(prediction_dir), Path(dataset_dir)):
        resolved = directory.resolve()
        if resolved.name.casefold() != split:
            raise ValueError(
                f"Directory {resolved} must end with the {split!r} split name."
            )
        if split != "test" and any(
            part.casefold() == "test" for part in resolved.parts
        ):
            raise ValueError(
                "Test-split paths cannot be used to fit scoring parameters."
            )


def _load_split_records(prediction_dir, dataset_dir):
    prediction_dir = Path(prediction_dir)
    dataset_dir = Path(dataset_dir)
    if not prediction_dir.is_dir():
        raise FileNotFoundError(f"Prediction directory not found: {prediction_dir}")
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    rows = []
    for prediction_path in sorted(prediction_dir.glob("*.json")):
        dataset_path = dataset_dir / prediction_path.name
        if not dataset_path.is_file():
            continue
        prediction = json.loads(prediction_path.read_text(encoding="utf-8"))
        truth = json.loads(dataset_path.read_text(encoding="utf-8"))
        if not isinstance(prediction, dict) or not isinstance(truth, dict):
            raise ValueError("Prediction and dataset records must be JSON objects.")
        if not isinstance(prediction.get("agent_responses"), dict):
            continue
        rows.append((prediction, normalize_label(truth.get("label"))))
    return rows


def _records_from_prediction_rows(rows):
    calibration_rows = []
    weight_rows = []
    threshold_rows = []
    for prediction, ground_truth in rows:
        for role in AGENT_ROLES:
            response = prediction["agent_responses"].get(role)
            if not isinstance(response, dict):
                continue
            probabilities = response.get("class_probabilities")
            if probabilities is not None:
                calibration_rows.append({
                    "agent": role,
                    "class_probabilities": probabilities,
                    "ground_truth": ground_truth,
                })
        assessment = prediction.get("reliability_assessment", {})
        if not isinstance(assessment, dict):
            raise ValueError(
                "Prediction reliability_assessment must be a JSON object."
            )
        agreement = assessment.get("agent_agreement", {}).get("score")
        confidence = assessment.get("average_agent_confidence", {}).get("selected")
        evidence_strength = assessment.get("evidence_strength", {}).get("score")
        if (
            assessment.get("score_status") == "provisional"
            and assessment.get("reliability_score") is not None
            and all(value is not None for value in (
                agreement, confidence, evidence_strength
            ))
        ):
            weight_rows.append({
                "agreement": agreement,
                "confidence": confidence,
                "evidence_strength": evidence_strength,
                "correct": normalize_label(prediction.get("prediction"))
                == ground_truth,
            })
            threshold_rows.append({
                "score": assessment["reliability_score"],
                "correct": normalize_label(prediction.get("prediction"))
                == ground_truth,
            })
    return calibration_rows, weight_rows, threshold_rows


def main():
    parser = argparse.ArgumentParser(
        description="Fit calibration or validation-only scoring weights."
    )
    parser.add_argument(
        "action",
        choices=(
            "fit-calibration",
            "optimize-weights",
            "optimize-thresholds",
        ),
    )
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--prediction_dir", type=Path, required=True)
    parser.add_argument("--dataset_dir", type=Path, required=True)
    parser.add_argument("--output_file", type=Path, required=True)
    parser.add_argument(
        "--min_samples",
        type=int,
        default=PROVISIONAL_MIN_TRAINING_RECORDS,
    )
    parser.add_argument("--min_bucket_size", type=int, default=10)
    args = parser.parse_args()

    required_split = "train" if args.action == "fit-calibration" else "val"
    if args.split != required_split:
        parser.error(
            f"{args.action} requires --split {required_split}; test data is never "
            "used to fit scoring parameters."
        )
    try:
        validate_split_paths(
            args.prediction_dir,
            args.dataset_dir,
            args.split,
        )
    except ValueError as exc:
        parser.error(str(exc))
    rows = _load_split_records(args.prediction_dir, args.dataset_dir)
    calibration_rows, weight_rows, threshold_rows = (
        _records_from_prediction_rows(rows)
    )
    if args.action == "fit-calibration":
        result = fit_agent_temperatures(
            calibration_rows, split="train", min_samples=args.min_samples
        )
    elif args.action == "optimize-weights":
        result = optimize_reliability_weights(
            weight_rows, split="val", min_records=args.min_samples
        )
    else:
        result = optimize_reliability_thresholds(
            threshold_rows,
            split="val",
            min_bucket_size=args.min_bucket_size,
        )
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved scoring configuration to {args.output_file}")


if __name__ == "__main__":
    main()
