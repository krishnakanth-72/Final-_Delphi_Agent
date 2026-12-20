import os
from autogen import AssistantAgent, UserProxyAgent
from PromptH import PromptHandler
import argparse
from config import ModelConfig
from database import (
    DEFAULT_DATABASE_PATH,
    ensure_claim_run,
    get_or_resume_claim_run,
    get_run_configuration,
    get_run_status,
    get_verification_stage,
    initialize_database,
    record_failed_claim,
    store_extraction_stage,
    store_verification_stage,
    update_run_status,
    validate_experiment_id,
)
import json
from pathlib import Path
import sys
import re


FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
MAX_RESPONSE_ATTEMPTS = 3


class InvalidVerificationResponse(ValueError):
    def __init__(self, message, attempts):
        super().__init__(message)
        self.attempts = attempts

if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

# Keep ROOT absolute; relative paths break when this script is launched elsewhere.


def extract_outermost_json(text):
    if not isinstance(text, str) or not text.strip():
        return None

    decoder = json.JSONDecoder()
    for start_index, char in enumerate(text):
        if char == "{":
            try:
                _, end_index = decoder.raw_decode(text[start_index:])
                return text[start_index:start_index + end_index]
            except json.JSONDecodeError:
                continue

    return None


def load_dataset(data_dir, task):
    data_dir = Path(data_dir) / task
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Evidence directory not found: {data_dir}")

    json_files = sorted(
        file_name
        for file_name in os.listdir(data_dir)
        if file_name.endswith(".json")
    )
    if not json_files:
        raise ValueError(f"No extraction result JSON files found in {data_dir}")

    data_list = []

    for file_name in json_files:
        file_path = data_dir / file_name

        with open(file_path, 'r', encoding='utf-8') as file:
            data = json.load(file)

        if not isinstance(data, dict):
            raise ValueError(
                f"Evidence data must be a JSON object: {file_path}"
            )

        for field in ("event_id", "claim", "label"):
            if not isinstance(data.get(field), str) or not data[field].strip():
                raise ValueError(
                    f"Missing or invalid {field!r} in evidence file: {file_path}"
                )

        if not isinstance(data.get("reports"), list):
            raise ValueError(
                f"Missing or invalid 'reports' list in evidence file: "
                f"{file_path}"
            )

        for report_index, report in enumerate(data["reports"], start=1):
            if not isinstance(report, dict):
                raise ValueError(
                    f"Report {report_index} must be a JSON object: {file_path}"
                )
            if "evidence" not in report:
                raise ValueError(
                    f"Report {report_index} is missing evidence: {file_path}"
                )
            evidence = report["evidence"]
            if isinstance(evidence, str):
                continue
            if isinstance(evidence, list) and all(
                isinstance(item, str) and item.strip() for item in evidence
            ):
                continue
            raise ValueError(
                f"Report {report_index} evidence must be a string or "
                f"list of strings: {file_path}"
            )

        data_list.append(data)

    return data_list


def save_data_to_json(data, output_file):
    os.makedirs(output_file.parent, exist_ok=True)
    temporary_file = output_file.with_name(
        f".{output_file.name}.{os.getpid()}.tmp"
    )
    try:
        with open(temporary_file, 'w', encoding='utf-8') as file:
            json.dump(data, file, ensure_ascii=False, indent=4)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_file, output_file)
    except Exception:
        if temporary_file.exists():
            temporary_file.unlink()
        raise

    print('Save completed\n')


def setup_agents(model_name, dataset):
    handler = PromptHandler()

    model_config = ModelConfig()
    llm_config = model_config.get_config(model_name)

    if dataset == "RAWFC":
        evi_ver_sys_message = handler.handle_prompt('Evidence_Verifier_en')
        name = "Evidence Verifier"
    else:
        evi_ver_sys_message = handler.handle_prompt('Evidence_Verifier_ch')
        name = "证据审核员"

    evidence_verifier = AssistantAgent(
        name=name,
        system_message=evi_ver_sys_message,
        llm_config=llm_config,
        human_input_mode="NEVER",
        is_termination_msg=lambda msg: "TERMINATE" in msg.get("content", "")
    )

    user_proxy = UserProxyAgent(
        "user_proxy",
        code_execution_config=False
    )

    return evidence_verifier, user_proxy


def clean_message(message):
    if not message:
        return ""

    message = re.sub(r'\\+', r'\\', message)

    message = (
        message
        .replace("\u201c", "")
        .replace("\u201d", "")
        .replace('\\"', '"')
        .replace("\u2013", "")
        .replace("\u2227", "")
    )

    return message


def extract_values(json_string, expected_claim=None):
    """Parse the legacy claim/evidence response shape for compatibility."""
    json_object = extract_outermost_json(json_string)
    if json_object is None:
        raise ValueError("Evidence verifier response contains no JSON object.")

    try:
        data = json.loads(json_object)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Evidence verifier response is not valid JSON: {exc.msg}"
        ) from exc

    if not isinstance(data, dict):
        raise ValueError("Evidence verifier response must be a JSON object.")
    if "claim" not in data or "evidence" not in data:
        raise ValueError(
            "Evidence verifier response must include 'claim' and 'evidence'."
        )

    claim = data["claim"]
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("'claim' must be a non-empty string.")
    if expected_claim is not None and claim.strip() != expected_claim.strip():
        raise ValueError("Evidence verifier response claim does not match input.")

    evidence = data["evidence"]
    if not isinstance(evidence, list) or any(
        not isinstance(item, str) or not item.strip() for item in evidence
    ):
        raise ValueError("'evidence' must be a list of non-empty strings.")

    return evidence


def parse_json_object(text, context):
    json_object = extract_outermost_json(text)
    if json_object is None:
        raise ValueError(f"{context} response contains no JSON object.")
    try:
        data = json.loads(json_object)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"{context} response is not valid JSON: {exc.msg}"
        ) from exc
    if not isinstance(data, dict):
        raise ValueError(f"{context} response must be a JSON object.")
    return data


_RELEVANCE_LABELS = {"RELEVANT", "IRRELEVANT", "UNCERTAIN"}
_CLASSIFICATION_LABELS = {"SUPPORTS", "REFUTES", "NEUTRAL", "INSUFFICIENT"}
_SCOPE_LABELS = {"FULL", "PARTIAL", "UNCLEAR"}


def collect_evidence_items(item):
    """Flatten extracted evidence while retaining only supplied provenance."""
    if not isinstance(item, dict):
        raise ValueError("Claim data must be a JSON object.")

    claim = item.get("claim")
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("Claim must be a non-empty string.")
    reports = item.get("reports")
    if not isinstance(reports, list):
        raise ValueError("Claim reports must be a list.")

    evidence_items = []
    for report_position, report in enumerate(reports, start=1):
        if not isinstance(report, dict):
            raise ValueError(f"Report {report_position} must be a JSON object.")
        evidence = report.get("evidence")
        if isinstance(evidence, str):
            report_evidence = [evidence]
        elif isinstance(evidence, list) and all(
            isinstance(text, str) for text in evidence
        ):
            report_evidence = evidence
        else:
            raise ValueError(
                f"Report {report_position} evidence must be a string "
                "or a list of strings."
            )

        for evidence_ordinal, text in enumerate(report_evidence, start=1):
            if not text.strip() or text.strip().casefold() == "none":
                continue
            evidence_item = {
                "evidence_index": len(evidence_items) + 1,
                "evidence_text": text,
                "evidence_ordinal": evidence_ordinal,
            }
            if (
                "report_index" in report
                and report["report_index"] is not None
                and report["report_index"] != ""
            ):
                if (
                    not isinstance(report["report_index"], int)
                    or isinstance(report["report_index"], bool)
                    or report["report_index"] <= 0
                ):
                    raise ValueError(
                        f"Report {report_position} report_index must be a "
                        "positive integer."
                    )
                evidence_item["report_index"] = report["report_index"]
                evidence_item["evidence_key"] = (
                    f"{report['report_index']}:{evidence_ordinal}"
                )
            if (
                "report_id" in report
                and report["report_id"] is not None
                and report["report_id"] != ""
            ):
                evidence_item["report_id"] = report["report_id"]
            if report.get("domain"):
                evidence_item["source_domain"] = report["domain"]
            if report.get("link"):
                evidence_item["source_link"] = report["link"]
            if report.get("duplicate_report_indices"):
                evidence_item["duplicate_report_indices"] = (
                    report["duplicate_report_indices"]
                )
            evidence_items.append(evidence_item)

    return evidence_items


def _required_text(data, field, context):
    value = data.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} '{field}' must be a non-empty string.")
    return value.strip()


def parse_verification_response(text, expected_claim, evidence_items):
    """Validate structured assessments and preserve the original evidence."""
    if not isinstance(expected_claim, str) or not expected_claim.strip():
        raise ValueError("Expected claim must be a non-empty string.")
    if not isinstance(evidence_items, list):
        raise ValueError("Evidence items must be provided as a list.")

    data = parse_json_object(text, "Evidence verifier")
    if not {
        "claim",
        "assessments",
        "contradictions",
        "consistency_groups",
    }.issubset(data):
        raise ValueError(
            "Evidence verifier response must include 'claim', "
            "'assessments', 'contradictions', and 'consistency_groups'."
        )

    claim = _required_text(data, "claim", "Evidence verifier response")
    if claim != expected_claim.strip():
        raise ValueError("Evidence verifier response claim does not match input.")

    returned_assessments = data["assessments"]
    if not isinstance(returned_assessments, list):
        raise ValueError("'assessments' must be a list.")
    if len(returned_assessments) != len(evidence_items):
        raise ValueError(
            "Evidence verifier returned an incomplete set of assessments."
        )

    input_by_index = {
        evidence_item["evidence_index"]: evidence_item
        for evidence_item in evidence_items
    }
    parsed_by_index = {}
    for assessment in returned_assessments:
        if not isinstance(assessment, dict):
            raise ValueError("Each evidence assessment must be a JSON object.")

        evidence_index = assessment.get("evidence_index")
        if (
            not isinstance(evidence_index, int)
            or isinstance(evidence_index, bool)
            or evidence_index not in input_by_index
        ):
            raise ValueError(
                "Each assessment must reference a supplied evidence_index."
            )
        if evidence_index in parsed_by_index:
            raise ValueError(
                f"Duplicate assessment for evidence_index {evidence_index}."
            )

        relevance = _required_text(
            assessment, "relevance", "Evidence assessment"
        ).upper()
        classification = _required_text(
            assessment, "classification", "Evidence assessment"
        ).upper()
        scope = _required_text(assessment, "scope", "Evidence assessment").upper()
        if relevance not in _RELEVANCE_LABELS:
            raise ValueError(
                f"Invalid relevance label {relevance!r}; expected "
                f"{sorted(_RELEVANCE_LABELS)}."
            )
        if classification not in _CLASSIFICATION_LABELS:
            raise ValueError(
                f"Invalid classification label {classification!r}; expected "
                f"{sorted(_CLASSIFICATION_LABELS)}."
            )
        if scope not in _SCOPE_LABELS:
            raise ValueError(
                f"Invalid scope label {scope!r}; expected {sorted(_SCOPE_LABELS)}."
            )
        if (
            relevance != "RELEVANT"
            and classification in {"SUPPORTS", "REFUTES"}
        ):
            raise ValueError(
                "Only relevant evidence may be classified as SUPPORTS or REFUTES."
            )
        explanation = _required_text(
            assessment, "explanation", "Evidence assessment"
        )

        validated = {
            "evidence_index": evidence_index,
            "evidence_text": input_by_index[evidence_index]["evidence_text"],
            "relevance": relevance,
            "classification": classification,
            "scope": scope,
            "explanation": explanation,
            "verification_status": "success",
        }
        for source_field in (
            "report_index",
            "report_id",
            "source_domain",
            "source_link",
            "duplicate_report_indices",
            "evidence_ordinal",
            "evidence_key",
        ):
            if source_field in input_by_index[evidence_index]:
                validated[source_field] = input_by_index[evidence_index][
                    source_field
                ]
        parsed_by_index[evidence_index] = validated

    if set(parsed_by_index) != set(input_by_index):
        raise ValueError(
            "Evidence verifier returned an incomplete set of assessments."
        )

    contradictions = data["contradictions"]
    if not isinstance(contradictions, list):
        raise ValueError("'contradictions' must be a list.")
    parsed_contradictions = []
    seen_pairs = set()
    for contradiction in contradictions:
        if not isinstance(contradiction, dict):
            raise ValueError("Each contradiction must be a JSON object.")
        indices = contradiction.get("evidence_indices")
        if (
            not isinstance(indices, list)
            or len(indices) != 2
            or any(
                not isinstance(index, int)
                or isinstance(index, bool)
                or index not in parsed_by_index
                for index in indices
            )
            or indices[0] == indices[1]
        ):
            raise ValueError(
                "Each contradiction must reference two distinct "
                "evidence_indices."
            )
        pair = tuple(sorted(indices))
        if pair in seen_pairs:
            raise ValueError("Duplicate contradiction pair.")
        seen_pairs.add(pair)

        left, right = (parsed_by_index[index] for index in indices)
        if (
            left["relevance"] != "RELEVANT"
            or right["relevance"] != "RELEVANT"
            or {left["classification"], right["classification"]}
            != {"SUPPORTS", "REFUTES"}
        ):
            raise ValueError(
                "Contradictions must link relevant evidence with opposing "
                "SUPPORTS and REFUTES classifications."
            )

        parsed_contradictions.append({
            "evidence_indices": indices,
            "report_indices": [
                assessment["report_index"]
                for assessment in (left, right)
                if "report_index" in assessment
            ],
            "sources": [
                {
                    field: assessment[field]
                    for field in (
                        "evidence_index",
                        "report_index",
                        "report_id",
                        "source_domain",
                        "source_link",
                        "evidence_ordinal",
                        "evidence_key",
                    )
                    if field in assessment
                }
                for assessment in (left, right)
            ],
            "explanation": _required_text(
                contradiction, "explanation", "Contradiction"
            ),
        })

    consistency_groups = data["consistency_groups"]
    if not isinstance(consistency_groups, list):
        raise ValueError("'consistency_groups' must be a list.")
    parsed_consistency_groups = []
    seen_groups = {}
    seen_explanations = {}
    valid_relationships = {"CORROBORATES", "SUPPORTS_DIFFERENT_PARTS"}
    for group in consistency_groups:
        if not isinstance(group, dict):
            raise ValueError("Each consistency group must be a JSON object.")
        relationship = _required_text(
            group, "relationship", "Consistency group"
        ).upper()
        if relationship not in valid_relationships:
            raise ValueError(
                f"Invalid consistency relationship {relationship!r}; expected "
                f"{sorted(valid_relationships)}."
            )
        indices = group.get("evidence_indices")
        if (
            not isinstance(indices, list)
            or len(indices) < 2
            or any(
                not isinstance(index, int)
                or isinstance(index, bool)
                or index not in parsed_by_index
                for index in indices
            )
            or len(set(indices)) != len(indices)
        ):
            raise ValueError(
                "Each consistency group must reference at least two distinct "
                "supplied evidence_indices."
            )
        canonical_indices = sorted(indices)
        group_key = (relationship, tuple(canonical_indices))
        members = [parsed_by_index[index] for index in indices]
        if any(member["relevance"] != "RELEVANT" for member in members):
            raise ValueError("Consistency groups may include only relevant evidence.")
        if relationship == "CORROBORATES":
            classifications = {member["classification"] for member in members}
            if (
                len(classifications) != 1
                or not classifications.issubset({"SUPPORTS", "REFUTES"})
            ):
                raise ValueError(
                    "CORROBORATES groups must contain evidence with the same "
                    "SUPPORTS or REFUTES classification."
                )
        elif any(
            member["classification"] != "SUPPORTS"
            or member["scope"] != "PARTIAL"
            for member in members
        ):
            raise ValueError(
                "SUPPORTS_DIFFERENT_PARTS groups must contain partial "
                "SUPPORTS assessments."
            )

        explanation = _required_text(
            group, "explanation", "Consistency group"
        )
        canonical_members = [parsed_by_index[index] for index in canonical_indices]
        parsed_group = {
            "relationship": relationship,
            "evidence_indices": canonical_indices,
            "sources": [
                {
                    field: member[field]
                    for field in (
                        "evidence_index",
                        "report_index",
                        "report_id",
                        "source_domain",
                        "source_link",
                        "evidence_ordinal",
                        "evidence_key",
                    )
                    if field in member
                }
                for member in canonical_members
            ],
            "explanation": explanation,
        }
        existing_group = seen_groups.get(group_key)
        if existing_group is None:
            seen_groups[group_key] = parsed_group
            seen_explanations[group_key] = {explanation}
            parsed_consistency_groups.append(parsed_group)
        elif explanation not in seen_explanations[group_key]:
            seen_explanations[group_key].add(explanation)
            existing_group["explanation"] += f"\n{explanation}"

    return (
        [parsed_by_index[index] for index in sorted(parsed_by_index)],
        parsed_contradictions,
        parsed_consistency_groups,
    )


def build_verification_summary(
    assessments, contradictions, consistency_groups=None
):
    classifications = {
        label: sum(
            assessment["classification"] == label
            for assessment in assessments
        )
        for label in _CLASSIFICATION_LABELS
    }
    irrelevant = sum(
        assessment["relevance"] == "IRRELEVANT"
        for assessment in assessments
    )
    uncertain_relevance = sum(
        assessment["relevance"] == "UNCERTAIN"
        for assessment in assessments
    )
    return {
        "supporting_evidence_items": classifications["SUPPORTS"],
        "refuting_evidence_items": classifications["REFUTES"],
        "neutral_evidence_items": classifications["NEUTRAL"],
        "insufficient_evidence_items": classifications["INSUFFICIENT"],
        "irrelevant_evidence_items": irrelevant,
        "uncertain_relevance_items": uncertain_relevance,
        "contradictions": contradictions,
        "consistency_groups": consistency_groups or [],
        "overall_status": "completed" if assessments else "no_evidence",
    }


def create_meta_message(item, dataset, evidence_items=None):
    if evidence_items is None:
        evidence_items = collect_evidence_items(item)

    if dataset == 'RAWFC':
        prompt = (
            "Assess each supplied evidence item independently against the "
            "claim. Use only the claim and supplied evidence; do not use "
            "general knowledge, add evidence, or correct source text. "
            "Return structured assessments in the requested JSON schema. "
            "Return exactly one assessment for every supplied evidence_index, "
            "with no missing or repeated indices. Use only relevance "
            "RELEVANT/IRRELEVANT/UNCERTAIN, classification "
            "SUPPORTS/REFUTES/NEUTRAL/INSUFFICIENT, and scope "
            "FULL/PARTIAL/UNCLEAR. Only RELEVANT evidence may be SUPPORTS "
            "or REFUTES. Every explanation must be non-empty. A contradiction "
            "must use two distinct, relevant evidence indices, one SUPPORTS "
            "and one REFUTES, and describe a direct conflict; do not duplicate "
            "an unordered pair. CORROBORATES groups need at least two distinct "
            "relevant indices with the same SUPPORTS or REFUTES classification. "
            "SUPPORTS_DIFFERENT_PARTS groups need at least two distinct "
            "relevant, PARTIAL SUPPORTS items. Never duplicate a group with "
            "the same relationship and unordered evidence indices; combine "
            "its points in one non-empty explanation. Use empty arrays when "
            "there are no qualifying items. Do not output a claim verdict.\n\n"
        )
        claim_prefix = "Claim:"
    else:
        prompt = (
            "请根据主张逐条独立评估提供的证据。只能使用主张和提供的"
            "证据，不得使用常识或外部知识，不得添加证据或修改原文。"
            "请按指定JSON结构返回评估。每个提供的evidence_index必须恰好"
            "评估一次，不得遗漏或重复。relevance只能是"
            "RELEVANT/IRRELEVANT/UNCERTAIN，classification只能是"
            "SUPPORTS/REFUTES/NEUTRAL/INSUFFICIENT，scope只能是"
            "FULL/PARTIAL/UNCLEAR。只有RELEVANT证据可以分类为SUPPORTS或"
            "REFUTES；每个解释必须非空。矛盾必须引用两个不同且相关的"
            "证据索引，其中一个为SUPPORTS、另一个为REFUTES，并说明直接"
            "冲突；无序索引对不得重复。CORROBORATES组至少包含两个不同且"
            "相关的证据索引，分类必须相同且为SUPPORTS或REFUTES。"
            "SUPPORTS_DIFFERENT_PARTS组至少包含两个不同、相关、PARTIAL的"
            "SUPPORTS证据。相同关系和无序证据索引不得重复分组，应合并"
            "说明。没有符合条件的项目时使用空数组。不得给出主张结论。\n\n"
        )
        claim_prefix = "主张:"

    evidence = json.dumps(
        evidence_items,
        ensure_ascii=False,
        indent=2,
    )

    message = (
        f"{prompt}"
        f"{claim_prefix} {item['claim']}\n\n"
        f"Evidence items (JSON):\n{evidence}"
    )

    return message, evidence


def verify_evidence_items(
    claim,
    claim_id,
    evidence_items,
    evidence_verifier,
    user_proxy,
    dataset,
    retry_callback=None,
):
    """Run the existing verifier against a supplied flattened evidence set."""
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("Claim must be a non-empty string.")
    if not isinstance(evidence_items, list):
        raise ValueError("Evidence items must be provided as a list.")

    seen_evidence_indices = set()
    for position, evidence_item in enumerate(evidence_items, start=1):
        if not isinstance(evidence_item, dict):
            raise ValueError(
                f"Evidence item {position} must be a JSON object."
            )
        evidence_index = evidence_item.get("evidence_index")
        if (
            not isinstance(evidence_index, int)
            or isinstance(evidence_index, bool)
            or evidence_index < 1
        ):
            raise ValueError(
                f"Evidence item {position} must have a positive integer "
                "'evidence_index'."
            )
        if evidence_index in seen_evidence_indices:
            raise ValueError(
                f"Duplicate evidence_index {evidence_index} in input."
            )
        seen_evidence_indices.add(evidence_index)
        evidence_text = evidence_item.get("evidence_text")
        if not isinstance(evidence_text, str) or not evidence_text.strip():
            raise ValueError(
                f"Evidence item {position} must have non-empty evidence_text."
            )

    if evidence_items:
        meta_message, _ = create_meta_message(
            {"claim": claim},
            dataset,
            evidence_items,
        )
        if dataset == "RAWFC":
            output_schema = (
                "Return ONLY a valid JSON object with this schema:\n"
                '{"claim":"<input_claim>","assessments":['
                '{"evidence_index":1,"relevance":"RELEVANT",'
                '"classification":"SUPPORTS","scope":"PARTIAL",'
                '"explanation":"<evidence-grounded explanation>"}],'
                '"contradictions":[{"evidence_indices":[1,2],'
                '"explanation":"<direct conflict in supplied evidence>"}],'
                '"consistency_groups":[{"relationship":"CORROBORATES",'
                '"evidence_indices":[1,2],'
                '"explanation":"<consistent information in supplied evidence>"}]}'
            )
        else:
            output_schema = (
                "请仅返回符合以下结构的有效JSON对象：\n"
                '{"claim":"<input_claim>","assessments":['
                '{"evidence_index":1,"relevance":"RELEVANT",'
                '"classification":"SUPPORTS","scope":"PARTIAL",'
                '"explanation":"<基于证据的解释>"}],'
                '"contradictions":[{"evidence_indices":[1,2],'
                '"explanation":"<所提供证据中的直接冲突>"}],'
                '"consistency_groups":[{"relationship":"CORROBORATES",'
                '"evidence_indices":[1,2],'
                '"explanation":"<所提供证据中的一致信息>"}]}'
            )
        validation_error = None
        verification_attempts = 0
        for attempt in range(1, MAX_RESPONSE_ATTEMPTS + 1):
            attempt_message = f"{meta_message}\n\n{output_schema}"
            if validation_error is not None:
                attempt_message += (
                    "\n\nYour previous response failed validation: "
                    f"{validation_error}\nCorrect the response while "
                    "preserving the evidence and satisfying every rule above."
                )
            try:
                response = user_proxy.initiate_chat(
                    recipient=evidence_verifier,
                    clear_history=True,
                    message=attempt_message,
                    cache=None,
                    summary_method="last_msg",
                    max_turns=1,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Evidence verification request failed for {claim_id} "
                    f"on attempt {attempt}."
                ) from exc
            try:
                assessments, contradictions, consistency_groups = (
                    parse_verification_response(
                        getattr(response, "summary", None),
                        claim,
                        evidence_items,
                    )
                )
                verification_attempts = attempt
                break
            except ValueError as exc:
                validation_error = str(exc)
                if attempt == MAX_RESPONSE_ATTEMPTS:
                    raise InvalidVerificationResponse(
                        f"Invalid verification response for {claim_id} after "
                        f"{attempt} attempts: {exc}",
                        attempts=attempt,
                    ) from exc
                if retry_callback is not None:
                    retry_callback()
    else:
        assessments = []
        contradictions = []
        consistency_groups = []
        verification_attempts = 0

    for assessment in assessments:
        assessment["claim_id"] = claim_id
    return {
        "verified_evidence": [
            evidence_item["evidence_text"] for evidence_item in evidence_items
        ],
        "evidence_assessments": assessments,
        "contradictions": contradictions,
        "consistency_groups": consistency_groups,
        "verification_summary": build_verification_summary(
            assessments,
            contradictions,
            consistency_groups,
        ),
        "verification_status": "success" if evidence_items else "no_evidence",
        "verification_attempts": verification_attempts,
    }


def restore_verification_output(item, evidence_items, saved_stage):
    """Rebuild the JSON stage shape from its committed database checkpoint."""
    input_by_index = {
        evidence_item["evidence_index"]: evidence_item
        for evidence_item in evidence_items
    }
    saved_by_index = {
        assessment["evidence_index"]: assessment
        for assessment in saved_stage["evidence_assessments"]
    }
    if set(input_by_index) != set(saved_by_index):
        raise ValueError(
            "Saved verification does not cover the current evidence set."
        )
    saved_identities = {
        identity["evidence_key"]: identity
        for identity in saved_stage["evidence_identities"]
    }
    for evidence_item in evidence_items:
        evidence_key = evidence_item.get("evidence_key")
        if not evidence_key or evidence_key not in saved_identities:
            raise ValueError(
                "Saved verification cannot be matched to the current evidence "
                "by stable report/ordinal identity."
            )
        identity = saved_identities[evidence_key]
        if identity["evidence_text"] != evidence_item["evidence_text"]:
            raise ValueError(
                f"Evidence text conflicts with saved identity {evidence_key}."
            )

    assessments = []
    for evidence_index in sorted(input_by_index):
        source = input_by_index[evidence_index]
        saved = saved_by_index[evidence_index]
        if (
            saved["evidence_text"] != source["evidence_text"]
            or saved["evidence_key"] != source.get("evidence_key")
        ):
            raise ValueError(
                f"Saved assessment {evidence_index} does not match its "
                "stable evidence identity."
            )
        assessment = {
            "evidence_index": evidence_index,
            "evidence_text": source["evidence_text"],
            "relevance": saved["relevance"],
            "classification": saved["classification"],
            "scope": saved["scope"],
            "explanation": saved["explanation"],
            "verification_status": saved["verification_status"],
        }
        for field in (
            "report_index",
            "report_id",
            "source_domain",
            "source_link",
            "duplicate_report_indices",
            "evidence_ordinal",
            "evidence_key",
        ):
            if field in source:
                assessment[field] = source[field]
        assessment["claim_id"] = item["event_id"]
        assessments.append(assessment)

    return {
        "verified_evidence": [
            evidence_item["evidence_text"] for evidence_item in evidence_items
        ],
        "evidence_assessments": assessments,
        "contradictions": saved_stage["contradictions"],
        "consistency_groups": saved_stage["consistency_groups"],
        "verification_summary": saved_stage["verification_summary"],
        "verification_status": saved_stage["verification_status"],
        "verification_attempts": 0,
    }


def main():

    parser = argparse.ArgumentParser(
        description="Load different model configurations and set up agents."
    )

    parser.add_argument(
        '--model_name',
        type=str,
        default='qwen-3.8-27b',
        help='Name of the model to load'
    )

    parser.add_argument(
        '--data_dir',
        type=str,
        default=ROOT / 'results' / 'evidence_extraction',
        help='Directory containing the evidence extraction results'
    )

    parser.add_argument(
        '--task',
        type=str,
        choices=['train', 'val', 'test'],
        default='test'
    )

    parser.add_argument(
        '--dataset',
        type=str,
        required=True,
        choices=['GuardEval', 'RAWFC']
    )

    parser.add_argument(
        '--output_dir',
        type=str,
        default=ROOT / 'results' / 'evidence_verify',
        help='Directory to save verification results'
    )
    parser.add_argument(
        "--db_path",
        type=Path,
        default=DEFAULT_DATABASE_PATH,
        help="SQLite database path for persistent claim history",
    )
    parser.add_argument(
        "--experiment_id",
        type=validate_experiment_id,
        default=None,
        help="Optional isolated experiment subdirectory",
    )

    args = parser.parse_args()

    ModelConfig.prompt_for_api_key("Stage 2 - evidence verification")

    data_root = Path(args.data_dir)
    output_root = Path(args.output_dir)
    if args.experiment_id:
        data_root /= args.experiment_id
        output_root /= args.experiment_id

    if args.dataset == 'GuardEval':
        data_dir = data_root / 'GuardEval'
    elif args.dataset == 'RAWFC':
        data_dir = data_root / 'RAWFC'

    data = load_dataset(data_dir, args.task)
    initialize_database(args.db_path)

    output_dir = output_root / args.dataset / args.task
    evidence_verifier = None
    user_proxy = None
    summary = {
        "completed": 0,
        "resumed": 0,
        "failed": 0,
        "retried": 0,
    }

    for item in data:
        run = None
        retried_this_claim = False
        try:
            configuration = {
                "stage": "evidence_verification",
                "model_name": args.model_name,
            }
            if args.experiment_id:
                configuration["experiment_id"] = args.experiment_id
            if item.get("run_id") is not None:
                run = ensure_claim_run(
                    item["event_id"],
                    item["claim"],
                    item["label"],
                    item.get("dataset_name", args.dataset),
                    item.get("dataset_split", args.task),
                    run_id=item.get("run_id"),
                    configuration=configuration,
                    db_path=args.db_path,
                )
                if args.experiment_id:
                    run_configuration = get_run_configuration(
                        run["run_id"], args.db_path
                    )
                    if (
                        run_configuration.get("experiment_id")
                        != args.experiment_id
                    ):
                        raise ValueError(
                            "Input run does not belong to the requested "
                            "--experiment_id. Start the experiment from "
                            "evidence_extraction.py first."
                        )
            else:
                run = get_or_resume_claim_run(
                    item["event_id"],
                    item["claim"],
                    item["label"],
                    item.get("dataset_name", args.dataset),
                    item.get("dataset_split", args.task),
                    configuration=configuration,
                    allow_new_run=args.experiment_id is not None,
                    db_path=args.db_path,
                )
            output_file = output_dir / (
                item["event_id"].replace(".json", "") + ".json"
            )
            evidence_items = collect_evidence_items(item)
            has_source_reports = bool(item["reports"]) and all(
                isinstance(report.get("report"), str)
                for report in item["reports"]
            )
            persist_verification = (
                item.get("run_id") is not None
                or has_source_reports
                or not evidence_items
            )
            if get_run_status(run["run_id"], args.db_path) == "failed":
                update_run_status(
                    run["run_id"], "running", db_path=args.db_path
                )
            if has_source_reports:
                store_extraction_stage(
                    run["run_id"],
                    item["reports"],
                    selection_strategy=item.get("selection_strategy", "first"),
                    db_path=args.db_path,
                )

            saved_stage = (
                get_verification_stage(run["run_id"], args.db_path)
                if persist_verification
                else None
            )
            if saved_stage is not None:
                verification_output = restore_verification_output(
                    item, evidence_items, saved_stage
                )
                summary["resumed"] += 1
            else:
                if evidence_items and (
                    evidence_verifier is None or user_proxy is None
                ):
                    evidence_verifier, user_proxy = setup_agents(
                        args.model_name,
                        args.dataset,
                    )

                retry_state = {"retried": False}
                verification_output = verify_evidence_items(
                    item["claim"],
                    item["event_id"],
                    evidence_items,
                    evidence_verifier,
                    user_proxy,
                    args.dataset,
                    retry_callback=lambda: retry_state.update(
                        {"retried": True}
                    ),
                )
                retried_this_claim = retry_state["retried"]

            if persist_verification:
                store_verification_stage(
                    run["run_id"],
                    evidence_items,
                    verification_output["evidence_assessments"],
                    verification_output["contradictions"],
                    verification_output["consistency_groups"],
                    verification_output["verification_summary"],
                    verification_output["verification_status"],
                    db_path=args.db_path,
                )

            results_data = {
                "event_id": item["event_id"],
                "claim": item["claim"],
                "label": item["label"],
                "run_id": run["run_id"],
                "dataset_name": item.get("dataset_name", args.dataset),
                "dataset_split": item.get("dataset_split", args.task),
                "reports": item["reports"],
                **verification_output,
            }
            if output_file.is_file():
                try:
                    existing = json.loads(output_file.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    existing = None
                if (
                    isinstance(existing, dict)
                    and existing.get("run_id") not in {None, run["run_id"]}
                ):
                    raise ValueError(
                        f"Refusing to overwrite {output_file} from another run. "
                        "Use a separate --experiment_id/output directory."
                    )
            save_data_to_json(results_data, output_file)
            summary["completed"] += 1
        except Exception as exc:
            if run is not None:
                record_failed_claim(
                    run["run_id"],
                    "evidence_verification",
                    type(exc).__name__,
                    str(exc),
                    db_path=args.db_path,
                )
                update_run_status(
                    run["run_id"],
                    "failed",
                    db_path=args.db_path,
                    error_summary=f"{type(exc).__name__}: {exc}",
                )
            summary["failed"] += 1
            print(
                f"Claim {item.get('event_id', '<unknown>')} failed: "
                f"{type(exc).__name__}: {exc}"
            )
        finally:
            if retried_this_claim:
                summary["retried"] += 1

    print(
        "\nEvidence verification summary: "
        f"completed={summary['completed']}, resumed={summary['resumed']}, "
        f"failed={summary['failed']}, retried={summary['retried']}"
    )
    return summary


if __name__ == "__main__":
    result = main()
    if result["failed"]:
        sys.exit(1)