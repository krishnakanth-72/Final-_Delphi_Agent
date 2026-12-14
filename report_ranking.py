"""Deterministic, dependency-free report relevance ranking for RAWFC."""

import math
import re
import argparse
import json
from collections import Counter
from pathlib import Path


_TOKEN_PATTERN = re.compile(r"[a-z0-9]+|[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
_STOP_WORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because
    been before being below between both but by can did do does doing down
    during each few for from further had has have having he her here hers
    herself him himself his how i if in into is it its itself just me more
    most my myself no nor not of off on once only or other our ours ourselves
    out over own same she should so some such than that the their theirs them
    themselves then there these they this those through to too under until up
    very was we were what when where which while who whom why will with you
    your yours yourself yourselves
    """.split()
)
_BM25_K1 = 1.5
_BM25_B = 0.75
_NEAR_DUPLICATE_THRESHOLD = 0.8
_SHINGLE_SIZE = 5


def tokenize(text):
    """Return normalized, non-stopword tokens for text matching."""
    if not isinstance(text, str):
        return []
    tokens = []
    for match in _TOKEN_PATTERN.findall(text.casefold()):
        # Keep Latin words intact. Split Chinese/Japanese/Korean text into
        # overlapping bigrams so related terms can match without whitespace.
        if re.fullmatch(r"[a-z0-9]+", match):
            if match not in _STOP_WORDS:
                tokens.append(match)
            continue

        if len(match) == 1:
            tokens.append(match)
        else:
            tokens.extend(
                match[index:index + 2]
                for index in range(len(match) - 1)
            )
    return tokens


def _shingles(tokens):
    if len(tokens) < _SHINGLE_SIZE:
        return set(tokens)
    return {
        tuple(tokens[index:index + _SHINGLE_SIZE])
        for index in range(len(tokens) - _SHINGLE_SIZE + 1)
    }


def _jaccard_similarity(left, right):
    if not left or not right:
        return 0.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def _is_near_duplicate(candidate, existing):
    candidate_text = candidate["normalized_text"]
    existing_text = existing["normalized_text"]
    if not candidate_text or not existing_text:
        return False
    if candidate_text == existing_text:
        return True
    return (
        _jaccard_similarity(candidate["shingles"], existing["shingles"])
        >= _NEAR_DUPLICATE_THRESHOLD
    )


def rank_reports(reports, claim):
    """Rank report dictionaries by BM25 relevance, collapsing near duplicates.

    Each returned record retains the original one-based report index and
    duplicate indices. The original report mapping is not modified.
    """
    if not isinstance(reports, list):
        raise ValueError("Reports must be provided as a list.")
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("Claim must be a non-empty string.")

    query_tokens = set(tokenize(claim))
    candidates = []
    for index, report in enumerate(reports, start=1):
        if not isinstance(report, dict):
            raise ValueError(f"Report {index} must be a JSON object.")
        content = report.get("content")
        if not isinstance(content, str):
            raise ValueError(f"Report {index} must contain string content.")
        tokens = tokenize(content)
        candidates.append({
            "report": report,
            "report_index": index,
            "tokens": tokens,
            "normalized_text": " ".join(tokens),
            "shingles": _shingles(tokens),
            "length": len(tokens),
        })

    if not candidates:
        return []

    document_frequency = Counter()
    for candidate in candidates:
        document_frequency.update(set(candidate["tokens"]))
    average_length = (
        sum(candidate["length"] for candidate in candidates) / len(candidates)
    )
    average_length = average_length or 1.0

    for candidate in candidates:
        term_counts = Counter(candidate["tokens"])
        score = 0.0
        for term in sorted(query_tokens):
            frequency = term_counts[term]
            if not frequency:
                continue
            inverse_document_frequency = math.log(
                1
                + (
                    len(candidates) - document_frequency[term] + 0.5
                )
                / (document_frequency[term] + 0.5)
            )
            length_normalization = _BM25_K1 * (
                1 - _BM25_B
                + _BM25_B * candidate["length"] / average_length
            )
            score += (
                inverse_document_frequency
                * frequency
                * (_BM25_K1 + 1)
                / (frequency + length_normalization)
            )
        candidate["relevance_score"] = score

    candidates.sort(
        key=lambda candidate: (
            -candidate["relevance_score"],
            candidate["report_index"],
        )
    )

    unique_candidates = []
    for candidate in candidates:
        duplicate_of = next(
            (
                existing
                for existing in unique_candidates
                if _is_near_duplicate(candidate, existing)
            ),
            None,
        )
        if duplicate_of is not None:
            duplicate_of["duplicate_report_indices"].append(
                candidate["report_index"]
            )
            duplicate_of["duplicate_reports"].append({
                key: value
                for key, value in candidate["report"].items()
                if key != "tokenized"
            } | {"report_index": candidate["report_index"]})
            continue

        unique_candidates.append({
            "report": candidate["report"],
            "report_index": candidate["report_index"],
            "relevance_score": candidate["relevance_score"],
            "duplicate_report_indices": [],
            "duplicate_reports": [],
            "normalized_text": candidate["normalized_text"],
            "shingles": candidate["shingles"],
        })

    return [
        {
            key: value
            for key, value in candidate.items()
            if key not in {"normalized_text", "shingles"}
        }
        for candidate in unique_candidates
    ]


def select_reports(reports, claim, top_k=5, strategy="first"):
    """Select ranked or original-order reports, preserving source positions."""
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")
    if not isinstance(reports, list):
        raise ValueError("Reports must be provided as a list.")

    if strategy in {"bm25", "relevance"}:
        ranked = rank_reports(reports, claim)
        return ranked[:top_k]
    if strategy == "first":
        selected = []
        for index, report in enumerate(reports[:top_k], start=1):
            if not isinstance(report, dict):
                raise ValueError(f"Report {index} must be a JSON object.")
            if not isinstance(report.get("content"), str):
                raise ValueError(f"Report {index} must contain string content.")
            selected.append({
                "report": report,
                "report_index": index,
                "relevance_score": None,
                "duplicate_report_indices": [],
                "duplicate_reports": [],
                "normalized_text": " ".join(
                    tokenize(report["content"])
                ),
                "shingles": _shingles(tokenize(report["content"])),
            })

        duplicate_groups = []
        for candidate in selected:
            matching_group = next(
                (
                    group
                    for group in duplicate_groups
                    if _is_near_duplicate(candidate, group[0])
                ),
                None,
            )
            if matching_group is None:
                duplicate_groups.append([candidate])
            else:
                matching_group.append(candidate)

        for group in duplicate_groups:
            if len(group) < 2:
                continue
            group_indices = {
                candidate["report_index"] for candidate in group
            }
            for candidate in group:
                candidate["duplicate_report_indices"] = sorted(
                    group_indices - {candidate["report_index"]}
                )
        return [
            {
                key: value
                for key, value in candidate.items()
                if key not in {"normalized_text", "shingles"}
            }
            for candidate in selected
        ]
    raise ValueError(
        "strategy must be 'first' or 'bm25' ('relevance' is a legacy alias)."
    )


def report_has_annotated_evidence(report):
    """Return whether a RAWFC report has any sentence marked as evidence."""
    tokenized = report.get("tokenized", [])
    if not isinstance(tokenized, list):
        return False
    return any(
        isinstance(sentence, dict) and sentence.get("is_evidence") == 1
        for sentence in tokenized
    )


def evaluate_annotated_selection(claims, top_k=5):
    """Compare first-K with BM25 top-K using RAWFC sentence evidence tags.

    A report is relevant when any of its sentences has is_evidence == 1.
    For a BM25 duplicate group, the group is a precision hit if any member is
    relevant, and all relevant source indices in that group count toward recall.
    """
    if not isinstance(claims, list):
        raise ValueError("Claims must be provided as a list.")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    totals = {
        "first": {"precision": 0.0, "recall": 0.0},
        "relevance": {"precision": 0.0, "recall": 0.0},
    }
    evaluated_claims = 0
    duplicate_reports_removed = 0

    for claim_data in claims:
        if not isinstance(claim_data, dict):
            raise ValueError("Each claim must be a JSON object.")
        reports = claim_data.get("reports")
        claim = claim_data.get("claim")
        if not isinstance(reports, list) or not isinstance(claim, str):
            raise ValueError("Each claim requires claim text and reports.")

        relevant_indices = {
            index
            for index, report in enumerate(reports, start=1)
            if isinstance(report, dict) and report_has_annotated_evidence(report)
        }
        if not relevant_indices:
            continue

        evaluated_claims += 1
        baseline = select_reports(reports, claim, top_k, "first")
        ranked_candidates = rank_reports(reports, claim)
        ranked = ranked_candidates[:top_k]
        duplicate_reports_removed += sum(
            len(record["duplicate_report_indices"])
            for record in ranked_candidates
        )

        for strategy, selection in (("first", baseline), ("relevance", ranked)):
            # Precision is measured over the reports actually selected.
            # This avoids penalizing datasets with fewer than K reports and
            # accounts for duplicate groups collapsed by the ranking step.
            denominator = len(selection)
            selected_relevant = 0
            recalled_indices = set()
            for record in selection:
                indices = {
                    record["report_index"],
                    *record.get("duplicate_report_indices", []),
                }
                group_is_relevant = bool(indices & relevant_indices)
                selected_relevant += int(group_is_relevant)
                if group_is_relevant:
                    recalled_indices.update(indices & relevant_indices)

            totals[strategy]["precision"] += (
                selected_relevant / denominator if denominator else 0.0
            )
            totals[strategy]["recall"] += (
                len(recalled_indices) / len(relevant_indices)
            )

    if evaluated_claims == 0:
        raise ValueError(
            "No claims with RAWFC tokenized is_evidence annotations found."
        )

    return {
        strategy: {
            "claims": evaluated_claims,
            "precision_at_k": values["precision"] / evaluated_claims,
            "recall_at_k": values["recall"] / evaluated_claims,
        }
        for strategy, values in totals.items()
    } | {"duplicate_reports_removed": duplicate_reports_removed}


def main():
    parser = argparse.ArgumentParser(
        description="Compare first-K and BM25 report selection on RAWFC tags."
    )
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        default=Path("dataset/RAWFC/test"),
        help="Directory containing RAWFC claim JSON files",
    )
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()
    if args.top_k <= 0:
        parser.error("--top_k must be greater than zero")
    if not args.dataset_dir.is_dir():
        parser.error(f"Dataset directory not found: {args.dataset_dir}")

    dataset_files = sorted(args.dataset_dir.glob("*.json"))
    if not dataset_files:
        parser.error(f"No claim JSON files found in {args.dataset_dir}")

    claims = []
    for path in dataset_files:
        try:
            claim_data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            parser.error(f"Could not read {path}: {exc}")
        if not isinstance(claim_data, dict):
            parser.error(f"Claim file must contain a JSON object: {path}")
        claims.append(claim_data)

    results = evaluate_annotated_selection(claims, args.top_k)
    print(f"Claims with evidence annotations: {results['first']['claims']}")
    print(f"Selection limit (K): {args.top_k}")
    for strategy in ("first", "relevance"):
        result = results[strategy]
        print(
            f"{strategy}: Precision@{args.top_k}="
            f"{result['precision_at_k']:.4f}, "
            f"Recall@{args.top_k}={result['recall_at_k']:.4f}"
        )
    print(f"Duplicate reports collapsed: {results['duplicate_reports_removed']}")


if __name__ == "__main__":
    main()
