"""Bounded adaptive verification over unused claim-associated RAWFC reports."""

import re
from copy import deepcopy
from math import isfinite

from report_ranking import rank_reports


DEFAULT_MAX_ADAPTIVE_ROUNDS = 2
DEFAULT_ADDITIONAL_REPORTS = 3
DEFAULT_QUERY_VARIANTS = 3
DEFAULT_LOW_RELIABILITY_THRESHOLD = 0.50
DEFAULT_AGREEMENT_THRESHOLD = 1.0
INSUFFICIENT_CLASSIFICATIONS = {"INSUFFICIENT", "NEUTRAL"}
_WORD_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9'-]*")
_DATE_PATTERN = re.compile(
    r"\b(?:19|20)\d{2}\b|\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|"
    r"Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|"
    r"Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:,\s*\d{4})?\b",
    re.IGNORECASE,
)


def _used_report_indices(item):
    used = set()
    assessments = item.get("evidence_assessments")
    if not isinstance(assessments, list):
        return used
    for assessment in assessments:
        if not isinstance(assessment, dict):
            continue
        report_index = assessment.get("report_index")
        if (
            isinstance(report_index, int)
            and not isinstance(report_index, bool)
            and report_index > 0
        ):
            used.add(report_index)
        duplicates = assessment.get("duplicate_report_indices", [])
        if isinstance(duplicates, list):
            used.update(
                index
                for index in duplicates
                if (
                    isinstance(index, int)
                    and not isinstance(index, bool)
                    and index > 0
                )
            )
    return used


def _evidence_summary(evidence_assessments):
    if not isinstance(evidence_assessments, list):
        return {
            "supporting": [],
            "refuting": [],
            "relevant": [],
            "unresolved": [],
            "partial_or_unclear": [],
            "insufficient_ratio": None,
        }
    supporting = []
    refuting = []
    relevant = []
    unresolved = []
    partial_or_unclear = []
    for assessment in evidence_assessments:
        if not isinstance(assessment, dict):
            continue
        classification = assessment.get("classification")
        relevance = assessment.get("relevance")
        if relevance == "RELEVANT":
            relevant.append(assessment)
        if classification == "SUPPORTS":
            supporting.append(assessment)
        elif classification == "REFUTES":
            refuting.append(assessment)
        if classification in INSUFFICIENT_CLASSIFICATIONS:
            unresolved.append(assessment)
        if (
            classification in {"SUPPORTS", "REFUTES"}
            and assessment.get("scope") in {"PARTIAL", "UNCLEAR"}
        ):
            partial_or_unclear.append(assessment)

    denominator = len(evidence_assessments)
    ratio = (
        len(unresolved) / denominator
        if denominator
        else None
    )
    return {
        "supporting": supporting,
        "refuting": refuting,
        "relevant": relevant,
        "unresolved": unresolved,
        "partial_or_unclear": partial_or_unclear,
        "insufficient_ratio": ratio,
    }


def evaluate_adaptive_triggers(
    item,
    reliability_assessment,
    low_reliability_threshold=DEFAULT_LOW_RELIABILITY_THRESHOLD,
    agreement_threshold=DEFAULT_AGREEMENT_THRESHOLD,
    insufficient_ratio_threshold=0.5,
):
    """Return all evidence/score triggers; operational failures stay separate."""
    for value, name in (
        (low_reliability_threshold, "low_reliability_threshold"),
        (agreement_threshold, "agreement_threshold"),
        (insufficient_ratio_threshold, "insufficient_ratio_threshold"),
    ):
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not 0 <= value <= 1
        ):
            raise ValueError(f"{name} must be between 0 and 1.")

    if not isinstance(item, dict):
        raise ValueError("Claim verification item must be an object.")
    reasons = []
    evidence_refs = set()
    assessment = reliability_assessment or {}
    if not isinstance(assessment, dict):
        raise ValueError("Reliability assessment must be an object.")

    score = assessment.get("reliability_score")
    if score is not None and (
        not isinstance(score, (int, float))
        or isinstance(score, bool)
        or not isfinite(score)
        or not 0 <= score <= 1
    ):
        raise ValueError("Reliability score must be null or between 0 and 1.")
    if score is not None and score < low_reliability_threshold:
        reasons.append({
            "code": "LOW_RELIABILITY_INDEX",
            "message": (
                f"Composite reliability index {score:.4f} is below the "
                f"configured threshold {low_reliability_threshold:.4f}."
            ),
        })

    agreement = assessment.get("agent_agreement", {})
    agreement_score = (
        agreement.get("score") if isinstance(agreement, dict) else None
    )
    if agreement_score is not None and (
        not isinstance(agreement_score, (int, float))
        or isinstance(agreement_score, bool)
        or not isfinite(agreement_score)
        or not 0 <= agreement_score <= 1
    ):
        raise ValueError("Agent agreement score must be null or between 0 and 1.")
    if (
        agreement_score is not None
        and agreement_score < agreement_threshold
    ):
        reasons.append({
            "code": "AGENT_DISAGREEMENT",
            "message": (
                f"Agent agreement {agreement_score:.4f} is below "
                f"{agreement_threshold:.4f}."
            ),
        })
    elif agreement_score is None:
        reasons.append({
            "code": "AGENT_AGREEMENT_UNAVAILABLE",
            "message": "Valid agreement information is unavailable.",
        })

    status = item.get("verification_status")
    if status in {"failed", "error", "incomplete", "partial"}:
        return {
            "required": False,
            "operational_failure": True,
            "reasons": reasons + [{
                "code": "VERIFICATION_EXECUTION_INCOMPLETE",
                "message": (
                    "Verification status indicates an execution or processing "
                    "failure; this is not evidence about claim truth."
                ),
            }],
            "relevant_evidence_references": [],
            "affected_claim_components": [],
            "required_additional_information": [],
            "current_reliability_score": score,
            "verification_status": status,
        }

    evidence = item.get("evidence_assessments")
    if not isinstance(evidence, list):
        reasons.append({
            "code": "EVIDENCE_ASSESSMENTS_MISSING",
            "message": "Structured evidence assessments are missing.",
        })
        return {
            "required": True,
            "operational_failure": False,
            "reasons": reasons,
            "relevant_evidence_references": [],
            "affected_claim_components": [],
            "required_additional_information": [
                "Successfully verify the existing evidence before assessing "
                "its factual implications."
            ],
            "current_reliability_score": score,
            "verification_status": status,
        }

    summary = _evidence_summary(evidence)
    contradictions = item.get("contradictions")
    if contradictions is None:
        contradictions = []
    if not isinstance(contradictions, list):
        raise ValueError("Contradictions must be a list.")
    if contradictions:
        reasons.append({
            "code": "UNRESOLVED_EVIDENCE_CONTRADICTION",
            "message": (
                f"{len(contradictions)} verifier-reported contradiction(s) "
                "remain unresolved."
            ),
        })
        for contradiction in contradictions:
            if isinstance(contradiction, dict):
                evidence_refs.update(
                    index
                    for index in contradiction.get("evidence_indices", [])
                    if isinstance(index, int) and not isinstance(index, bool)
                )

    insufficient_ratio = summary["insufficient_ratio"]
    if (
        insufficient_ratio is not None
        and insufficient_ratio >= insufficient_ratio_threshold
    ):
        reasons.append({
            "code": "MOSTLY_NEUTRAL_OR_INSUFFICIENT",
            "message": (
                f"{insufficient_ratio:.1%} of assessed items are NEUTRAL or "
                "INSUFFICIENT."
            ),
        })
        evidence_refs.update(
            evidence_item["evidence_index"]
            for evidence_item in summary["unresolved"]
            if isinstance(evidence_item.get("evidence_index"), int)
        )

    if summary["partial_or_unclear"]:
        reasons.append({
            "code": "PARTIAL_OR_UNCLEAR_COVERAGE",
            "message": (
                "Direct evidence has PARTIAL or UNCLEAR scope; additional "
                "claim components may remain unverified."
            ),
        })
        evidence_refs.update(
            evidence_item["evidence_index"]
            for evidence_item in summary["partial_or_unclear"]
            if isinstance(evidence_item.get("evidence_index"), int)
        )

    if not summary["supporting"] and not summary["refuting"]:
        reasons.append({
            "code": "NO_DIRECT_SUPPORT_OR_REFUTATION",
            "message": "No successfully assessed direct support or refutation exists.",
        })

    return {
        "required": bool(reasons),
        "operational_failure": False,
        "reasons": reasons,
        "relevant_evidence_references": sorted(evidence_refs),
        "affected_claim_components": [],
        "required_additional_information": _derive_gaps(summary),
        "current_reliability_score": score,
        "verification_status": status,
    }


def _derive_gaps(summary):
    gaps = []
    if not summary["supporting"]:
        gaps.append("Direct evidence supporting the claim.")
    if not summary["refuting"]:
        gaps.append("Direct evidence testing possible refutation of the claim.")
    if summary["partial_or_unclear"]:
        gaps.append("Evidence addressing the claim's uncovered components.")
    if summary["unresolved"]:
        gaps.append("Specific facts absent from neutral or insufficient items.")
    return gaps


def _ordered_unique(values, limit):
    seen = set()
    result = []
    for value in values:
        normalized = " ".join(value.split())
        key = normalized.casefold()
        if normalized and key not in seen:
            seen.add(key)
            result.append(normalized)
        if len(result) >= limit:
            break
    return result


def reformulate_queries(
    claim,
    original_query=None,
    evidence_assessments=None,
    contradictions=None,
    missing_information=None,
    synthesizer_feedback=None,
    query_variants=DEFAULT_QUERY_VARIANTS,
):
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("Original claim must be a non-empty string.")
    if (
        not isinstance(query_variants, int)
        or isinstance(query_variants, bool)
        or query_variants <= 0
    ):
        raise ValueError("query_variants must be a positive integer.")

    evidence_assessments = (
        [] if evidence_assessments is None else evidence_assessments
    )
    contradictions = [] if contradictions is None else contradictions
    missing_information = [] if missing_information is None else missing_information
    if not isinstance(evidence_assessments, list):
        raise ValueError("Evidence assessments must be a list.")
    if not isinstance(contradictions, list):
        raise ValueError("Contradictions must be a list.")
    if not isinstance(missing_information, list) or any(
        not isinstance(value, str) for value in missing_information
    ):
        raise ValueError("Missing-information items must be strings.")

    entities = []
    for match in _DATE_PATTERN.findall(claim):
        entities.append(match)
    for word in _WORD_PATTERN.findall(claim):
        if word[:1].isupper() or any(character.isdigit() for character in word):
            entities.append(word)
    entities = _ordered_unique(entities, 8)
    claim_terms = _ordered_unique(_WORD_PATTERN.findall(claim), 10)
    query_seed = original_query if isinstance(original_query, str) else claim
    query_terms = _ordered_unique(
        _WORD_PATTERN.findall(query_seed) + claim_terms,
        14,
    )
    entity_terms = _ordered_unique(entities + claim_terms[:4], 10)
    query_text = " ".join(query_terms) or claim.strip()
    entity_text = " ".join(entity_terms) or query_text

    evidence_summary = _evidence_summary(evidence_assessments)
    variants = []
    if contradictions:
        variants.append({
            "query": f"{entity_text} conflicting reports verify actual facts",
            "reason": (
                "Target the unresolved supporting/refuting conflict using "
                "entities and dates present in the claim."
            ),
        })
    if evidence_summary["supporting"] and evidence_summary["refuting"]:
        variants.append({
            "query": f"{entity_text} independent confirmation or refutation",
            "reason": "Seek independent corroboration for both sides.",
        })
    if missing_information:
        gap_text = " ".join(_WORD_PATTERN.findall(" ".join(missing_information)))
        variants.append({
            "query": f"{entity_text} {gap_text}".strip(),
            "reason": "Target the explicitly identified missing information.",
        })
    elif evidence_summary["partial_or_unclear"]:
        variants.append({
            "query": f"{query_text} details scope timeline official records",
            "reason": "Find details addressing the partial or unclear coverage.",
        })
    if synthesizer_feedback and isinstance(synthesizer_feedback, str):
        feedback_terms = _ordered_unique(
            _WORD_PATTERN.findall(synthesizer_feedback),
            5,
        )
        if feedback_terms:
            variants.append({
                "query": f"{entity_text} {' '.join(feedback_terms)}",
                "reason": "Address the Synthesizer's specific evidence gap.",
            })
    variants.append({
        "query": f"{query_text} evidence source date details",
        "reason": "Search for additional sources and missing details.",
    })

    original_key_source = (
        original_query if isinstance(original_query, str) else claim
    )
    original_key = " ".join(original_key_source.split()).casefold()
    unique = []
    for variant in variants:
        variant_key = " ".join(variant["query"].split()).casefold()
        if variant_key == original_key:
            continue
        if all(
            variant_key != " ".join(existing["query"].split()).casefold()
            for existing in unique
        ):
            unique.append(variant)
        if len(unique) >= query_variants:
            break
    return unique


def retrieve_unused_reports(
    reports,
    claim,
    queries,
    used_report_indices,
    top_k=DEFAULT_ADDITIONAL_REPORTS,
):
    if not isinstance(reports, list):
        raise ValueError("The claim's report pool must be a list.")
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("Original claim must be a non-empty string.")
    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k <= 0
    ):
        raise ValueError("top_k must be a positive integer.")
    if not isinstance(queries, list) or not queries or any(
        not isinstance(query, dict)
        or not isinstance(query.get("query"), str)
        or not query["query"].strip()
        for query in queries
    ):
        raise ValueError("Queries must be a non-empty list of objects with query text.")

    if not isinstance(used_report_indices, (set, list, tuple)) or any(
        not isinstance(index, int)
        or isinstance(index, bool)
        or index <= 0
        or index > len(reports)
        for index in used_report_indices
    ):
        raise ValueError("Used report indices must be valid one-based report indices.")
    used = set(used_report_indices)
    claim_ranking = rank_reports(reports, claim)
    blocked_indices = set(used)
    for record in claim_ranking:
        group_indices = {
            record["report_index"],
            *record["duplicate_report_indices"],
        }
        if group_indices & used:
            blocked_indices.update(group_indices)

    candidate_original_indices = [
        index
        for index in range(1, len(reports) + 1)
        if index not in blocked_indices
    ]
    candidate_reports = [
        reports[index - 1] for index in candidate_original_indices
    ]
    score_lookup = {}
    duplicate_lookup = {}
    query_rankings = {
        query["query"]: rank_reports(candidate_reports, query["query"])
        for query in queries
    }
    for query in queries:
        query_ranking = query_rankings[query["query"]]
        for ranked in query_ranking:
            index = candidate_original_indices[ranked["report_index"] - 1]
            score_lookup[index] = max(
                score_lookup.get(index, 0.0),
                ranked["relevance_score"],
            )
            duplicate_indices = {
                candidate_original_indices[duplicate_index - 1]
                for duplicate_index in ranked["duplicate_report_indices"]
            }
            duplicate_lookup.setdefault(index, set()).update(duplicate_indices)

    ordered = sorted(
        score_lookup,
        key=lambda index: (
            -score_lookup.get(index, 0.0),
            index,
        )
    )
    selected = []
    for index in ordered:
        duplicate_indices = sorted(duplicate_lookup.get(index, set()))
        selected.append({
            "report": reports[index - 1],
            "report_index": index,
            "relevance_score": score_lookup.get(index, 0.0),
            "duplicate_report_indices": duplicate_indices,
            "duplicate_reports": [
                {
                    key: value
                    for key, value in reports[duplicate_index - 1].items()
                    if key != "tokenized"
                } | {"report_index": duplicate_index}
                for duplicate_index in duplicate_indices
            ],
            "query_scores": {
                query["query"]: next(
                    (
                        ranked["relevance_score"]
                        for ranked in query_rankings[query["query"]]
                        if candidate_original_indices[
                            ranked["report_index"] - 1
                        ] == index
                    ),
                    0.0,
                )
                for query in queries
            },
        })
        if len(selected) >= top_k:
            break
    return {
        "reports": selected,
        "used_report_indices": sorted(used),
        "status": "retrieved" if selected else "no_unused_reports",
    }


def merge_report_evidence(previous_assessments, new_report_results):
    """Merge previously verified sentences and newly extracted report evidence."""
    if not isinstance(previous_assessments, list):
        raise ValueError("Previous evidence assessments must be a list.")
    if not isinstance(new_report_results, list):
        raise ValueError("New report results must be a list.")
    merged = []
    seen_sources = set()

    def append_evidence(text, report_index=None, report_id=None,
                        source_domain=None, source_link=None,
                        duplicate_report_indices=None):
        if not isinstance(text, str) or not text.strip():
            return
        normalized = " ".join(text.split()).casefold()
        key = (normalized, report_index, report_id, source_domain, source_link)
        if key in seen_sources:
            return
        seen_sources.add(key)
        row = {
            "evidence": text,
            "report_index": report_index,
            "report_id": report_id,
            "domain": source_domain,
            "link": source_link,
        }
        if duplicate_report_indices:
            row["duplicate_report_indices"] = duplicate_report_indices
        merged.append(row)

    for assessment in previous_assessments:
        if not isinstance(assessment, dict):
            raise ValueError("Each previous assessment must be an object.")
        append_evidence(
            assessment.get("evidence_text"),
            assessment.get("report_index"),
            assessment.get("report_id"),
            assessment.get("source_domain"),
            assessment.get("source_link"),
            assessment.get("duplicate_report_indices"),
        )
    for report in new_report_results:
        if not isinstance(report, dict):
            raise ValueError("Each new report result must be an object.")
        texts = report.get("evidence", [])
        if isinstance(texts, str):
            texts = [texts] if texts else []
        if not isinstance(texts, list):
            raise ValueError("Extracted evidence must be a string or list.")
        report_index = report.get("report_index")
        if report_index is not None and (
            not isinstance(report_index, int)
            or isinstance(report_index, bool)
            or report_index <= 0
        ):
            raise ValueError("Report indices must be positive one-based integers.")
        duplicate_indices = report.get("duplicate_report_indices", [])
        if not isinstance(duplicate_indices, list) or any(
            not isinstance(index, int)
            or isinstance(index, bool)
            or index <= 0
            for index in duplicate_indices
        ):
            raise ValueError("Duplicate report indices must be positive integers.")
        for text in texts:
            append_evidence(
                text,
                report_index,
                report.get("report_id"),
                report.get("domain"),
                report.get("link"),
                duplicate_indices,
            )
    return merged


def evaluate_stopping_conditions(
    round_number,
    max_rounds,
    reliability_assessment,
    trigger_result,
    retrieval_status,
    new_evidence_found,
    meaningful_improvement,
    unresolved_contradictions,
    reliability_target,
):
    if (
        not isinstance(round_number, int)
        or isinstance(round_number, bool)
        or round_number < 0
    ):
        raise ValueError("round_number must be a non-negative integer.")
    if (
        not isinstance(max_rounds, int)
        or isinstance(max_rounds, bool)
        or max_rounds < 0
    ):
        raise ValueError("max_rounds must be a non-negative integer.")
    if (
        not isinstance(reliability_target, (int, float))
        or isinstance(reliability_target, bool)
        or not isfinite(reliability_target)
        or not 0 <= reliability_target <= 1
    ):
        raise ValueError("reliability_target must be between 0 and 1.")
    if not isinstance(trigger_result, dict):
        raise ValueError("trigger_result must be an object.")
    if retrieval_status == "failed":
        return {"stop": True, "reason": "retrieval_execution_failure"}
    if retrieval_status == "no_unused_reports":
        return {"stop": True, "reason": "no_unused_reports_available"}
    if not new_evidence_found:
        return {"stop": True, "reason": "no_new_evidence_extracted"}
    score = (
        reliability_assessment.get("reliability_score")
        if isinstance(reliability_assessment, dict)
        else None
    )
    score_complete = (
        isinstance(reliability_assessment, dict)
        and reliability_assessment.get("score_status") == "provisional"
        and score is not None
    )
    if score_complete and score >= reliability_target:
        return {"stop": True, "reason": "reliability_target_reached"}
    agreement = (
        reliability_assessment.get("agent_agreement", {}).get("score")
        if isinstance(reliability_assessment, dict)
        and isinstance(reliability_assessment.get("agent_agreement"), dict)
        else None
    )
    if (
        agreement == 1.0
        and not unresolved_contradictions
        and trigger_result
        and not trigger_result.get("required")
    ):
        return {"stop": True, "reason": "disagreement_and_contradictions_resolved"}
    if not meaningful_improvement:
        return {"stop": True, "reason": "no_meaningful_improvement"}
    if round_number >= max_rounds:
        return {"stop": True, "reason": "maximum_adaptive_rounds_reached"}
    return {"stop": False, "reason": "continue"}


def run_adaptive_verification(
    item,
    raw_reports,
    initial_reliability_assessment,
    callbacks,
    max_rounds=DEFAULT_MAX_ADAPTIVE_ROUNDS,
    additional_reports_per_round=DEFAULT_ADDITIONAL_REPORTS,
    reliability_target=0.75,
    low_reliability_threshold=DEFAULT_LOW_RELIABILITY_THRESHOLD,
    agreement_threshold=DEFAULT_AGREEMENT_THRESHOLD,
):
    """Coordinate bounded adaptive attempts via injected pipeline callbacks."""
    if (
        not isinstance(max_rounds, int)
        or isinstance(max_rounds, bool)
        or max_rounds < 0
    ):
        raise ValueError("max_rounds must be a non-negative integer.")
    if (
        not isinstance(additional_reports_per_round, int)
        or isinstance(additional_reports_per_round, bool)
        or additional_reports_per_round <= 0
    ):
        raise ValueError("additional_reports_per_round must be a positive integer.")
    if (
        not isinstance(reliability_target, (int, float))
        or isinstance(reliability_target, bool)
        or not isfinite(reliability_target)
        or not 0 <= reliability_target <= 1
    ):
        raise ValueError("reliability_target must be between 0 and 1.")
    if not isinstance(item, dict):
        raise ValueError("Claim verification item must be an object.")
    if not isinstance(raw_reports, list):
        raise ValueError("The claim's report pool must be a list.")
    if not isinstance(initial_reliability_assessment, dict):
        raise ValueError("Initial reliability assessment must be an object.")
    required_callbacks = {
        "extract_reports",
        "verify_reports",
        "reassess",
        "score",
    }
    if (
        not isinstance(callbacks, dict)
        or not required_callbacks.issubset(callbacks)
        or any(not callable(callbacks[name]) for name in required_callbacks)
    ):
        raise ValueError("Adaptive verification callbacks are incomplete or not callable.")

    current_item = deepcopy(item)
    original_prediction = current_item.get("prediction")
    original_reliability = deepcopy(initial_reliability_assessment)
    current_reliability = deepcopy(initial_reliability_assessment)
    initial_triggers = evaluate_adaptive_triggers(
        current_item,
        current_reliability,
        low_reliability_threshold,
        agreement_threshold,
    )
    original_trigger_assessment = deepcopy(initial_triggers)
    history = []
    if initial_triggers.get("operational_failure"):
        stop_reason = "initial_verification_execution_failure"
        current_item["adaptive_verification"] = _build_adaptive_summary(
            original_prediction,
            original_reliability,
            current_item,
            current_reliability,
            history,
            stop_reason,
            original_trigger_assessment,
        )
        return {
            "item": current_item,
            "reliability_assessment": current_reliability,
            "history": history,
            "stopped": True,
            "stop_reason": stop_reason,
            "adaptive_rounds": 0,
        }
    if not initial_triggers["required"] or max_rounds == 0:
        stop_reason = (
            "no_adaptive_trigger"
            if not initial_triggers["required"]
            else "maximum_adaptive_rounds_disabled"
        )
        current_item["adaptive_verification"] = _build_adaptive_summary(
            original_prediction,
            original_reliability,
            current_item,
            current_reliability,
            history,
            stop_reason,
            original_trigger_assessment,
        )
        return {
            "item": current_item,
            "reliability_assessment": current_reliability,
            "history": history,
            "stopped": True,
            "stop_reason": stop_reason,
            "adaptive_rounds": 0,
        }

    used_indices = _used_report_indices(current_item)
    previous_agent_responses = current_item.get("agent_responses")
    previous_synthesizer = current_item.get("synthesizer_analysis")
    stop_reason = "maximum_adaptive_rounds_reached"

    for round_number in range(1, max_rounds + 1):
        try:
            queries = reformulate_queries(
                current_item["claim"],
                current_item.get("search_query"),
                current_item.get("evidence_assessments"),
                current_item.get("contradictions"),
                initial_triggers.get("required_additional_information"),
                (
                    previous_synthesizer.get("feedback")
                    if isinstance(previous_synthesizer, dict)
                    else None
                ),
            )
            retrieval = retrieve_unused_reports(
                raw_reports,
                current_item["claim"],
                queries,
                used_indices,
                top_k=additional_reports_per_round,
            )
        except Exception as exc:
            history.append({
                "claim_id": current_item.get("event_id"),
                "adaptive_round": round_number,
                "trigger": initial_triggers,
                "original_claim": current_item.get("claim"),
                "original_query": current_item.get("search_query"),
                "reformulated_queries": [],
                "previously_used_report_indices": sorted(used_indices),
                "newly_retrieved_report_indices": [],
                "newly_extracted_evidence": [],
                "new_verification_assessments": [],
                "execution_status": "failed",
                "failure": {
                    "type": type(exc).__name__,
                    "message": (
                        "Adaptive query generation or local report ranking "
                        "failed."
                    ),
                },
                "stop_reason": "query_or_retrieval_failure",
            })
            stop_reason = "query_or_retrieval_failure"
            break
        round_record = {
            "claim_id": current_item.get("event_id"),
            "adaptive_round": round_number,
            "trigger": initial_triggers,
            "original_claim": current_item["claim"],
            "original_query": current_item.get("search_query"),
            "reformulated_queries": queries,
            "previously_used_report_indices": sorted(used_indices),
            "newly_retrieved_report_indices": [
                report["report_index"] for report in retrieval["reports"]
            ],
            "newly_extracted_evidence": [],
            "new_verification_assessments": [],
            "execution_status": "started",
        }
        if retrieval["status"] == "no_unused_reports":
            round_record["execution_status"] = "no_unused_reports"
            round_record["stop_reason"] = "no_unused_reports_available"
            history.append(round_record)
            stop_reason = "no_unused_reports_available"
            break

        try:
            new_report_results = callbacks["extract_reports"](
                retrieval["reports"], current_item["claim"]
            )
            if not isinstance(new_report_results, list):
                raise ValueError("Report extractor callback must return a list.")
            round_record["newly_extracted_evidence"] = deepcopy(
                new_report_results
            )
            combined_reports = merge_report_evidence(
                current_item.get("evidence_assessments", []),
                new_report_results,
            )
            verified = callbacks["verify_reports"](
                current_item["claim"], combined_reports
            )
            if not isinstance(verified, dict):
                raise ValueError("Verifier callback must return an object.")
            required = {
                "evidence_assessments",
                "contradictions",
                "consistency_groups",
                "verification_summary",
            }
            if not required.issubset(verified):
                raise ValueError("Verifier callback returned incomplete results.")
            if not isinstance(verified["evidence_assessments"], list) or any(
                not isinstance(assessment, dict)
                or not isinstance(assessment.get("evidence_index"), int)
                or isinstance(assessment.get("evidence_index"), bool)
                or assessment["evidence_index"] <= 0
                for assessment in verified["evidence_assessments"]
            ):
                raise ValueError(
                    "Verifier evidence assessments must contain valid one-based indices."
                )
            if not isinstance(verified["contradictions"], list):
                raise ValueError("Verifier contradictions must be a list.")
            if not isinstance(verified["consistency_groups"], list):
                raise ValueError("Verifier consistency groups must be a list.")
            if not isinstance(verified["verification_summary"], dict):
                raise ValueError("Verifier summary must be an object.")
            round_record["verification_status"] = verified.get(
                "verification_status", "success"
            )
        except Exception as exc:
            round_record["execution_status"] = "failed"
            round_record["failure"] = {
                "type": type(exc).__name__,
                "message": (
                    "Adaptive extraction or verification failed; no new "
                    "evidence was accepted."
                ),
            }
            round_record["stop_reason"] = "extraction_or_verification_failure"
            history.append(round_record)
            stop_reason = "extraction_or_verification_failure"
            break

        previous_assessments = current_item.get("evidence_assessments", [])
        if not isinstance(previous_assessments, list) or any(
            not isinstance(assessment, dict)
            for assessment in previous_assessments
        ):
            round_record["execution_status"] = "failed"
            round_record["failure"] = {
                "type": "ValueError",
                "message": "Previous evidence assessments are malformed.",
            }
            round_record["stop_reason"] = "invalid_previous_evidence"
            history.append(round_record)
            stop_reason = "invalid_previous_evidence"
            break
        old_indices = {
            assessment["evidence_index"]
            for assessment in previous_assessments
            if isinstance(assessment.get("evidence_index"), int)
            and not isinstance(assessment.get("evidence_index"), bool)
        }
        new_assessments = [
            assessment
            for assessment in verified["evidence_assessments"]
            if assessment["evidence_index"] not in old_indices
        ]
        round_record["new_verification_assessments"] = deepcopy(
            new_assessments
        )
        round_record["execution_status"] = "verified"
        if not new_assessments:
            round_record["stop_reason"] = "no_new_evidence_verified"
            history.append(round_record)
            stop_reason = "no_new_evidence_verified"
            break

        previous_evidence_summary = _evidence_summary(
            current_item.get("evidence_assessments", [])
        )
        candidate_item = deepcopy(current_item)
        candidate_item.update(verified)
        existing_reports = candidate_item.get("reports", [])
        if not isinstance(existing_reports, list):
            round_record["execution_status"] = "failed"
            round_record["failure"] = {
                "type": "ValueError",
                "message": "Existing report collection is malformed.",
            }
            round_record["stop_reason"] = "invalid_existing_reports"
            history.append(round_record)
            stop_reason = "invalid_existing_reports"
            break
        candidate_item["reports"] = existing_reports + new_report_results
        try:
            reassessed = callbacks["reassess"](
                candidate_item,
                previous_agent_responses,
                previous_synthesizer,
                round_number,
            )
            if not isinstance(reassessed, dict) or not {
                "agent_responses",
                "prediction",
                "synthesizer_analysis",
            }.issubset(reassessed):
                raise ValueError(
                    "Reassessment callback returned incomplete results."
                )
            candidate_item["agent_responses"] = reassessed["agent_responses"]
            candidate_item["synthesizer_analysis"] = reassessed[
                "synthesizer_analysis"
            ]
            candidate_item["prediction"] = reassessed["prediction"]
            adaptive_round_history = reassessed.get("round_history", [])
            if not isinstance(adaptive_round_history, list):
                raise ValueError("Reassessment round_history must be a list.")
            adaptive_round_history = deepcopy(adaptive_round_history)
            existing_round_history = candidate_item.get("round_history", [])
            if not isinstance(existing_round_history, list):
                raise ValueError("Existing round_history must be a list.")
            for entry in adaptive_round_history:
                if isinstance(entry, dict):
                    entry["adaptive_cycle"] = round_number
            candidate_item["round_history"] = (
                existing_round_history + adaptive_round_history
            )
            candidate_item["finalizer_response"] = reassessed.get(
                "finalizer_response"
            )
            updated_reliability = callbacks["score"](
                candidate_item,
                candidate_item["agent_responses"],
                candidate_item["prediction"],
            )
            if not isinstance(updated_reliability, dict):
                raise ValueError("Scoring callback must return an object.")
        except Exception as exc:
            round_record["execution_status"] = "failed"
            round_record["failure"] = {
                "type": type(exc).__name__,
                "message": (
                    "Adaptive reassessment or scoring failed; the previous "
                    "finalized result was retained."
                ),
            }
            round_record["stop_reason"] = (
                "reassessment_or_scoring_failure"
            )
            history.append(round_record)
            stop_reason = "reassessment_or_scoring_failure"
            break

        new_evidence_summary = _evidence_summary(
            candidate_item["evidence_assessments"]
        )
        meaningful_improvement = (
            len(new_evidence_summary["relevant"])
            > len(previous_evidence_summary["relevant"])
            or len(new_evidence_summary["supporting"])
            > len(previous_evidence_summary["supporting"])
            or len(new_evidence_summary["refuting"])
            > len(previous_evidence_summary["refuting"])
            or (
                len(candidate_item.get("contradictions", []))
                < len(current_item.get("contradictions", []))
            )
        )
        unresolved = bool(candidate_item.get("contradictions"))
        trigger_result = evaluate_adaptive_triggers(
            candidate_item,
            updated_reliability,
            low_reliability_threshold,
            agreement_threshold,
        )
        stopping = evaluate_stopping_conditions(
            round_number,
            max_rounds,
            updated_reliability,
            trigger_result,
            retrieval["status"],
            bool(new_assessments),
            meaningful_improvement,
            unresolved,
            reliability_target,
        )

        old_score = current_reliability.get("reliability_score")
        new_score = updated_reliability.get("reliability_score")
        score_delta = (
            new_score - old_score
            if isinstance(old_score, (int, float))
            and isinstance(new_score, (int, float))
            else None
        )
        round_record.update({
            "updated_agent_predictions": {
                role: response.get("prediction")
                for role, response in reassessed["agent_responses"].items()
                if isinstance(response, dict)
            },
            "synthesizer_findings": reassessed["synthesizer_analysis"],
            "updated_finalizer_prediction": reassessed["prediction"],
            "finalizer_response": deepcopy(
                reassessed.get("finalizer_response")
            ),
            "reliability_assessment": deepcopy(updated_reliability),
            "previous_reliability_score": old_score,
            "updated_reliability_score": new_score,
            "reliability_score_delta": score_delta,
            "reliability_component_deltas": _component_deltas(
                current_reliability, updated_reliability
            ),
            "unresolved_contradictions": unresolved,
            "stop_decision": stopping["stop"],
            "stop_reason": stopping["reason"],
        })
        history.append(round_record)
        current_item = candidate_item
        for report in retrieval["reports"]:
            used_indices.add(report["report_index"])
            used_indices.update(report["duplicate_report_indices"])
        previous_agent_responses = reassessed["agent_responses"]
        previous_synthesizer = reassessed["synthesizer_analysis"]
        current_reliability = updated_reliability
        current_item["reliability_assessment"] = updated_reliability
        initial_triggers = trigger_result
        if stopping["stop"]:
            stop_reason = stopping["reason"]
            break

    current_item["adaptive_verification"] = _build_adaptive_summary(
        original_prediction,
        original_reliability,
        current_item,
        current_reliability,
        history,
        stop_reason,
        original_trigger_assessment,
    )
    return {
        "item": current_item,
        "reliability_assessment": current_reliability,
        "history": history,
        "stopped": True,
        "stop_reason": stop_reason,
        "adaptive_rounds": len(history),
    }


def _build_adaptive_summary(
    original_prediction,
    original_reliability,
    current_item,
    current_reliability,
    history,
    stop_reason,
    trigger_assessment,
):
    original_reliability = (
        original_reliability if isinstance(original_reliability, dict) else {}
    )
    current_reliability = (
        current_reliability if isinstance(current_reliability, dict) else {}
    )
    original_score = original_reliability.get("reliability_score")
    current_score = current_reliability.get("reliability_score")
    return {
        "enabled": True,
        "original_prediction": original_prediction,
        "final_prediction": current_item.get("prediction", original_prediction),
        "original_reliability_assessment": original_reliability,
        "final_reliability_assessment": current_reliability,
        "score_change": _delta(original_score, current_score),
        "adaptive_rounds": len(history),
        "new_reports_retrieved": sum(
            len(entry.get("newly_retrieved_report_indices", []))
            for entry in history
        ),
        "new_evidence_found": any(
            entry.get("new_verification_assessments") for entry in history
        ),
        "unresolved_contradictions": bool(current_item.get("contradictions")),
        "stopped": True,
        "stop_reason": stop_reason,
        "trigger_assessment": trigger_assessment,
        "history": history,
    }


def _component_deltas(previous, current):
    old_evidence = (
        previous.get("evidence_strength", {}).get("components")
        if isinstance(previous.get("evidence_strength"), dict)
        else None
    )
    new_evidence = (
        current.get("evidence_strength", {}).get("components")
        if isinstance(current.get("evidence_strength"), dict)
        else None
    )
    old_agent_confidence = (
        previous.get("average_agent_confidence", {}).get("selected")
        if isinstance(previous.get("average_agent_confidence"), dict)
        else None
    )
    new_agent_confidence = (
        current.get("average_agent_confidence", {}).get("selected")
        if isinstance(current.get("average_agent_confidence"), dict)
        else None
    )
    old_agreement = (
        previous.get("agent_agreement", {}).get("score")
        if isinstance(previous.get("agent_agreement"), dict)
        else None
    )
    new_agreement = (
        current.get("agent_agreement", {}).get("score")
        if isinstance(current.get("agent_agreement"), dict)
        else None
    )
    deltas = {
        "agreement": _delta(old_agreement, new_agreement),
        "average_agent_confidence": _delta(
            old_agent_confidence, new_agent_confidence
        ),
        "evidence_strength": _delta(
            previous.get("evidence_strength", {}).get("score"),
            current.get("evidence_strength", {}).get("score"),
        ),
        "evidence_strength_components": {},
    }
    if isinstance(old_evidence, dict) and isinstance(new_evidence, dict):
        for key in old_evidence.keys() & new_evidence.keys():
            deltas["evidence_strength_components"][key] = _delta(
                old_evidence[key], new_evidence[key]
            )
    return deltas


def _delta(old, new):
    if (
        isinstance(old, (int, float))
        and not isinstance(old, bool)
        and isinstance(new, (int, float))
        and not isinstance(new, bool)
    ):
        return new - old
    return None
