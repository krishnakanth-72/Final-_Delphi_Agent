import os
import argparse
import json
import math
from pathlib import Path
import sys

from autogen import AssistantAgent, UserProxyAgent
from PromptH import PromptHandler
from config import ModelConfig
from database import (
    DEFAULT_DATABASE_PATH,
    ensure_claim_run,
    get_agent_responses,
    get_confidence_scores,
    get_final_predictions,
    get_prediction_output,
    get_run_status,
    get_or_resume_claim_run,
    initialize_database,
    record_failed_claim,
    store_extraction_stage,
    store_prediction_stage,
    store_verification_stage,
    update_run_status,
)
from adaptive_verification import (
    DEFAULT_ADDITIONAL_REPORTS,
    DEFAULT_MAX_ADAPTIVE_ROUNDS,
    DEFAULT_LOW_RELIABILITY_THRESHOLD,
    run_adaptive_verification,
)
from confidence_scoring import (
    DEFAULT_THRESHOLDS,
    DEFAULT_WEIGHTS,
    compute_reliability_assessment,
    normalize_label as normalize_scoring_label,
    validate_class_probabilities,
    validate_thresholds,
    validate_weights,
)


FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]

if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

MAX_PREDICTION_ROUNDS = 3
MAX_PREDICTION_RESPONSE_ATTEMPTS = 3
_ACTIVE_DATABASE_RUN_ID = None
_ACTIVE_DATABASE_PATH = DEFAULT_DATABASE_PATH
_CURRENT_PREDICTION_EVENT_ID = None
_RETRIED_PREDICTION_CLAIMS = set()


# ============================================================
# JSON EXTRACTION
# ============================================================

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


# ============================================================
# LOAD ALL CLAIMS FROM STAGE-2 OUTPUT
# ============================================================

def load_dataset(data_dir, task):

    data_dir = Path(data_dir) / task

    if not data_dir.exists():

        raise FileNotFoundError(
            f"Evidence directory not found: {data_dir}"
        )

    # --------------------------------------------------------
    # Find all Stage-2 evidence JSON files
    # --------------------------------------------------------

    json_files = sorted(
        [
            file_name
            for file_name in os.listdir(data_dir)
            if file_name.endswith(".json")
        ]
    )
    if not json_files:
        raise ValueError(f"No verified evidence JSON files found in {data_dir}")

    print("\n" + "=" * 60)
    print("STAGE-2 EVIDENCE SELECTION")
    print("=" * 60)

    print(f"Evidence directory:")
    print(f"  {data_dir}")

    print(
        f"\nTotal Stage-2 evidence files found: "
        f"{len(json_files)}"
    )

    print(
        f"\nProcessing all "
        f"{len(json_files)} claims from Stage-2 output:"
    )

    for index, file_name in enumerate(
        json_files,
        start=1
    ):

        print(
            f"  {index}. {file_name}"
        )

    print("=" * 60)

    # --------------------------------------------------------
    # Load selected Stage-2 JSON files
    # --------------------------------------------------------

    data_list = []

    for file_name in json_files:

        file_path = data_dir / file_name

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        if not isinstance(data, dict):
            raise ValueError(f"Prediction input must be a JSON object: {file_path}")

        for field in ("event_id", "claim", "label"):
            if not isinstance(data.get(field), str) or not data[field].strip():
                raise ValueError(
                    f"Missing or invalid {field!r} in prediction input: "
                    f"{file_path}"
                )

        evidence = data.get("verified_evidence")
        if not isinstance(evidence, list) or any(
            not isinstance(item, str) or not item.strip() for item in evidence
        ):
            raise ValueError(
                f"Missing or invalid 'verified_evidence' list: {file_path}"
            )

        data_list.append(data)

    return data_list


# ============================================================
# SAVE RESULT
# ============================================================

def save_data_to_json(data, output_file):

    os.makedirs(
        output_file.parent,
        exist_ok=True
    )

    temporary_file = output_file.with_name(
        f".{output_file.name}.{os.getpid()}.tmp"
    )
    try:
        with open(temporary_file, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=4)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_file, output_file)
    except Exception:
        if temporary_file.exists():
            temporary_file.unlink()
        raise

    print("Save completed\n")


def parse_json_object(text, agent_name):
    json_object = extract_outermost_json(text)
    if json_object is None:
        raise ValueError(f"{agent_name} response contains no JSON object.")

    try:
        data = json.loads(json_object)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"{agent_name} response is not valid JSON: {exc.msg}"
        ) from exc

    if not isinstance(data, dict):
        raise ValueError(f"{agent_name} response must be a JSON object.")
    return data


def normalize_prediction(label):
    if not isinstance(label, str):
        raise ValueError("Prediction must be a string label.")

    normalized = label.strip().lower().replace("_", "-").replace(" ", "-")
    if normalized == "true":
        return "true"
    if normalized in {"half", "halftrue", "half-true"}:
        return "half-true"
    if normalized == "false":
        return "false"
    raise ValueError(
        f"Unsupported prediction label {label!r}; expected True, Half, or False."
    )


def extract_values(json_string, expected_claim=None):
    data = parse_json_object(json_string, "Fact checker")
    if not {"claim", "prediction", "justification"}.issubset(data):
        raise ValueError(
            "Fact checker response must include 'claim', 'prediction', "
            "and 'justification'."
        )

    claim = data["claim"]
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("Fact checker 'claim' must be a non-empty string.")
    if expected_claim is not None and claim.strip() != expected_claim.strip():
        raise ValueError("Fact checker response claim does not match input.")

    prediction = normalize_prediction(data["prediction"])
    justification = data["justification"]
    if not isinstance(justification, str) or not justification.strip():
        raise ValueError(
            "Fact checker 'justification' must be a non-empty string."
        )
    return prediction, justification


AGENT_ROLES = ("P", "M", "N")
DISAGREEMENT_TYPES = {
    "PREDICTION",
    "EVIDENCE",
    "REASONING",
    "COVERAGE",
    "UNSUPPORTED_SHARED_CONCLUSION",
}


def build_evidence_catalog(item):
    """Return evidence available to agents with stable supplied references."""
    assessments = item.get("evidence_assessments")
    if isinstance(assessments, list) and assessments:
        catalog = []
        for assessment in assessments:
            if not isinstance(assessment, dict):
                raise ValueError("Evidence assessments must be JSON objects.")
            index = assessment.get("evidence_index")
            text = assessment.get("evidence_text")
            if (
                not isinstance(index, int)
                or isinstance(index, bool)
                or index <= 0
                or not isinstance(text, str)
                or not text.strip()
            ):
                raise ValueError(
                    "Each evidence assessment requires a positive "
                    "evidence_index and non-empty evidence_text."
                )
            entry = {
                key: assessment[key]
                for key in (
                    "evidence_index",
                    "report_index",
                    "report_id",
                    "source_domain",
                    "source_link",
                    "evidence_text",
                    "relevance",
                    "classification",
                    "scope",
                    "explanation",
                )
                if key in assessment
            }
            catalog.append(entry)
        if len({entry["evidence_index"] for entry in catalog}) != len(catalog):
            raise ValueError("Evidence indices must be unique.")
        return catalog

    evidence = item.get("verified_evidence")
    if not isinstance(evidence, list):
        raise ValueError("Prediction input requires a verified_evidence list.")
    return [
        {"evidence_index": index, "evidence_text": text}
        for index, text in enumerate(evidence, start=1)
        if isinstance(text, str) and text.strip()
    ]


def parse_agent_response(
    text,
    expected_claim,
    evidence_catalog,
    expected_role,
):
    """Parse and validate structured fact-checker/finalizer output."""
    data = parse_json_object(text, expected_role)
    required = {
        "agent",
        "claim",
        "prediction",
        "supporting_evidence",
        "refuting_evidence",
        "reasoning",
        "limitations",
    }
    if not required.issubset(data):
        raise ValueError(
            f"{expected_role} response must include "
            f"{sorted(required)}."
        )
    if data["agent"] != expected_role:
        raise ValueError(
            f"{expected_role} response must identify itself as "
            f"{expected_role!r}."
        )
    if not isinstance(data["claim"], str) or (
        data["claim"].strip() != expected_claim.strip()
    ):
        raise ValueError(f"{expected_role} response claim does not match input.")

    prediction = normalize_prediction(data["prediction"])
    reasoning = data["reasoning"]
    if not isinstance(reasoning, str) or not reasoning.strip():
        raise ValueError(f"{expected_role} reasoning must be non-empty.")

    allowed_refs = {
        entry["evidence_index"]: entry for entry in evidence_catalog
    }

    def validate_references(field, expected_classification):
        references = data[field]
        if not isinstance(references, list):
            raise ValueError(f"{expected_role} '{field}' must be a list.")
        validated = []
        seen = set()
        for reference in references:
            if not isinstance(reference, dict):
                raise ValueError(
                    f"{expected_role} evidence references must be objects."
                )
            index = reference.get("evidence_index")
            if (
                not isinstance(index, int)
                or isinstance(index, bool)
                or index not in allowed_refs
            ):
                raise ValueError(
                    f"{expected_role} cited evidence not supplied to the agent."
                )
            if index in seen:
                raise ValueError(
                    f"{expected_role} cited evidence_index {index} more than once."
                )
            seen.add(index)
            reason = reference.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(
                    f"{expected_role} evidence references require a reason."
                )
            catalog_item = allowed_refs[index]
            verified_report_index = catalog_item.get("report_index")
            report_index = reference.get("report_index", verified_report_index)
            if (
                report_index is not None
                and verified_report_index is not None
                and report_index != verified_report_index
            ):
                raise ValueError(
                    f"{expected_role} cited an incorrect report_index for "
                    f"evidence_index {index}."
                )
            if catalog_item.get("classification") != expected_classification:
                raise ValueError(
                    f"{expected_role} cited evidence_index {index} as "
                    f"{expected_classification}, but Stage 2 classified it "
                    f"as {catalog_item.get('classification', 'UNKNOWN')}."
                )
            normalized_reference = {
                "evidence_index": index,
                "reason": reason.strip(),
            }
            if report_index is not None:
                normalized_reference["report_index"] = report_index
            for source_field in ("report_id", "source_domain", "source_link"):
                if source_field in catalog_item:
                    normalized_reference[source_field] = catalog_item[source_field]
            validated.append(normalized_reference)
        return validated

    supporting = validate_references("supporting_evidence", "SUPPORTS")
    refuting = validate_references("refuting_evidence", "REFUTES")
    overlapping_indices = {
        reference["evidence_index"] for reference in supporting
    }.intersection(
        reference["evidence_index"] for reference in refuting
    )
    if overlapping_indices:
        raise ValueError(
            f"{expected_role} cited evidence indices in both supporting and "
            f"refuting lists: {sorted(overlapping_indices)}."
        )
    class_probabilities = data.get("class_probabilities")
    if class_probabilities is not None:
        class_probabilities = validate_class_probabilities(
            class_probabilities
        )
        maximum_probability = max(class_probabilities.values())
        if not math.isclose(
            class_probabilities[normalize_scoring_label(prediction)],
            maximum_probability,
            abs_tol=1e-12,
        ):
            raise ValueError(
                f"{expected_role} prediction must match a class with the "
                "highest class probability."
            )
    limitations = data["limitations"]
    if not isinstance(limitations, list) or any(
        not isinstance(value, str) or not value.strip()
        for value in limitations
    ):
        raise ValueError(
            f"{expected_role} 'limitations' must be a list of non-empty strings."
        )

    return {
        "agent": expected_role,
        "claim": expected_claim,
        "prediction": prediction,
        "class_probabilities": class_probabilities,
        "supporting_evidence": supporting,
        "refuting_evidence": refuting,
        "reasoning": reasoning.strip(),
        "limitations": [value.strip() for value in limitations],
    }


def parse_synthesizer_response(text, require_analysis=False):
    data = parse_json_object(text, "Synthesizer")
    if not {"feedback", "suggestion", "terminate"}.issubset(data):
        raise ValueError(
            "Synthesizer response must include 'feedback', 'suggestion', "
            "and 'terminate'."
        )
    if not isinstance(data["feedback"], str):
        raise ValueError("Synthesizer 'feedback' must be a string.")
    if not isinstance(data["suggestion"], str):
        raise ValueError("Synthesizer 'suggestion' must be a string.")
    if not isinstance(data["terminate"], bool):
        raise ValueError("Synthesizer 'terminate' must be a boolean.")
    analysis_fields = {
        "disagreement_exists",
        "disagreement_types",
        "agents_involved",
        "prediction_differences",
        "relevant_evidence_indices",
        "explanation",
        "reassessment_instructions",
    }
    if require_analysis and not analysis_fields.issubset(data):
        raise ValueError(
            "Synthesizer response must include structured disagreement "
            f"analysis: {sorted(analysis_fields)}."
        )
    if analysis_fields.issubset(data):
        if not isinstance(data["disagreement_exists"], bool):
            raise ValueError("'disagreement_exists' must be a boolean.")
        if not isinstance(data["disagreement_types"], list) or any(
            not isinstance(value, str) or value not in DISAGREEMENT_TYPES
            for value in data["disagreement_types"]
        ):
            raise ValueError("'disagreement_types' contains invalid values.")
        if len(set(data["disagreement_types"])) != len(
            data["disagreement_types"]
        ):
            raise ValueError("'disagreement_types' must not contain duplicates.")
        if not isinstance(data["agents_involved"], list) or any(
            not isinstance(agent, str) or agent not in AGENT_ROLES
            for agent in data["agents_involved"]
        ):
            raise ValueError("'agents_involved' must contain P, M, or N.")
        if len(set(data["agents_involved"])) != len(data["agents_involved"]):
            raise ValueError("'agents_involved' must not contain duplicates.")
        if not isinstance(data["prediction_differences"], list) or any(
            not isinstance(difference, dict)
            or difference.get("agent") not in AGENT_ROLES
            or normalize_prediction(difference.get("prediction"))
            not in {"true", "half-true", "false"}
            for difference in data["prediction_differences"]
        ):
            raise ValueError("'prediction_differences' has an invalid entry.")
        if not isinstance(data["relevant_evidence_indices"], list) or any(
            not isinstance(index, int)
            or isinstance(index, bool)
            or index <= 0
            for index in data["relevant_evidence_indices"]
        ):
            raise ValueError(
                "'relevant_evidence_indices' must contain positive integers."
            )
        if len(set(data["relevant_evidence_indices"])) != len(
            data["relevant_evidence_indices"]
        ):
            raise ValueError(
                "'relevant_evidence_indices' must not contain duplicates."
            )
        if not isinstance(data["explanation"], str) or not data["explanation"].strip():
            raise ValueError("Synthesizer 'explanation' must be non-empty.")
        instructions = data["reassessment_instructions"]
        if not isinstance(instructions, dict) or any(
            agent not in AGENT_ROLES
            or not isinstance(instruction, str)
            or not instruction.strip()
            for agent, instruction in instructions.items()
        ):
            raise ValueError(
                "'reassessment_instructions' must map agent roles to text."
            )
        if data["disagreement_exists"] != bool(data["disagreement_types"]):
            raise ValueError(
                "'disagreement_exists' must match whether disagreement_types "
                "is non-empty."
            )
        data["reassessment_instructions"] = {
            agent: instruction.strip()
            for agent, instruction in instructions.items()
        }
    return data


def initiate_agent_chat(user_proxy, recipient, role, **kwargs):
    try:
        return user_proxy.initiate_chat(recipient=recipient, **kwargs)
    except Exception as exc:
        raise RuntimeError(f"{role} API request failed.") from exc


class InvalidPredictionResponse(ValueError):
    def __init__(self, message, attempts):
        super().__init__(message)
        self.attempts = attempts


def request_validated_prediction_response(
    user_proxy,
    recipient,
    role,
    message,
    validator,
    retry_callback=None,
):
    global _CURRENT_PREDICTION_EVENT_ID
    validation_error = None
    for attempt in range(1, MAX_PREDICTION_RESPONSE_ATTEMPTS + 1):
        attempt_message = message
        if validation_error is not None:
            attempt_message += (
                "\n\nYour previous response failed validation: "
                f"{validation_error}\nReturn a corrected JSON response. "
                "Keep every structured evidence citation consistent with "
                "the supplied Stage-2 classification; discuss mixed or "
                "partial evidence only in reasoning and limitations."
            )
        response = initiate_agent_chat(
            user_proxy,
            recipient,
            role,
            clear_history=True,
            message=attempt_message,
            cache=None,
            summary_method="last_msg",
            max_turns=1,
        )
        try:
            return validator(getattr(response, "summary", None))
        except ValueError as exc:
            validation_error = str(exc)
            if attempt == MAX_PREDICTION_RESPONSE_ATTEMPTS:
                raise InvalidPredictionResponse(
                    f"{role} response failed validation after {attempt} "
                    f"attempts: {exc}",
                    attempts=attempt,
                ) from exc
            if _CURRENT_PREDICTION_EVENT_ID is not None:
                _RETRIED_PREDICTION_CLAIMS.add(
                    _CURRENT_PREDICTION_EVENT_ID
                )
            if retry_callback is not None:
                retry_callback()


def request_fact_checker(
    user_proxy,
    agent,
    role,
    message,
    claim,
    evidence_catalog,
    retry_callback=None,
):
    return request_validated_prediction_response(
        user_proxy,
        agent,
        f"Fact Checker {role}",
        message,
        lambda response: parse_agent_response(
            response,
            claim,
            evidence_catalog,
            role,
        ),
        retry_callback=retry_callback,
    )


def build_reassessment_history_entry(
    round_number,
    response,
    initial_response,
    previous_response,
    feedback,
):
    return {
        "round": round_number,
        "agent": response["agent"],
        "original_prediction": initial_response["prediction"],
        "revised_prediction": response["prediction"],
        "changed_prediction": (
            previous_response is not None
            and response["prediction"] != previous_response["prediction"]
        ),
        "reassessment_explanation": response["reasoning"],
        "synthesizer_feedback": feedback,
        "response": response,
    }


def run_fact_checking_rounds(
    item,
    user_proxy,
    agents,
    synthesizer,
    dataset,
    summary_prompt,
    prior_agent_responses=None,
    prior_synthesizer_analysis=None,
    adaptive_round=None,
):
    evidence_catalog = build_evidence_catalog(item)
    evidence_message = create_meta_message(item, dataset)
    initial_instruction = (
        "Independently assess the claim using only the supplied evidence. "
        "This initial assessment must not use another agent's response.\n"
        if dataset == "RAWFC"
        else
        "请仅使用提供的证据独立评估主张。首次评估不得参考其他核查员的回复。\n"
    )
    initial_message = (
        f"{initial_instruction}{evidence_message}\n{summary_prompt}"
    )
    if prior_agent_responses is not None:
        if not isinstance(prior_agent_responses, dict) or set(
            prior_agent_responses
        ) != set(AGENT_ROLES):
            raise ValueError(
                "Adaptive reassessment requires prior responses from P, M, and N."
            )
    latest_responses = {}
    initial_responses = {}
    round_history = []
    previous_synthesizer = None

    for round_number in range(1, MAX_PREDICTION_ROUNDS + 1):
        if round_number == 1:
            roles_to_run = AGENT_ROLES
        else:
            roles_to_run = tuple(
                role
                for role in AGENT_ROLES
                if role in previous_synthesizer["reassessment_instructions"]
            )
            if not roles_to_run and previous_synthesizer["disagreement_exists"]:
                roles_to_run = tuple(
                    role
                    for role in AGENT_ROLES
                    if role in previous_synthesizer["agents_involved"]
                ) or AGENT_ROLES

        updated_responses = {}
        feedback = (
            previous_synthesizer["feedback"]
            if previous_synthesizer is not None
            else ""
        )
        for role in roles_to_run:
            if round_number == 1:
                message = initial_message
                if prior_agent_responses is not None:
                    prior_context = {
                        "adaptive_round": adaptive_round,
                        "your_previous_response": prior_agent_responses[role],
                        "synthesizer_feedback": (
                            prior_synthesizer_analysis.get("feedback")
                            if isinstance(
                                prior_synthesizer_analysis, dict
                            )
                            else None
                        ),
                        "your_reassessment_instruction": (
                            prior_synthesizer_analysis
                            .get("reassessment_instructions", {})
                            .get(role)
                            if isinstance(
                                prior_synthesizer_analysis, dict
                            )
                            and isinstance(
                                prior_synthesizer_analysis.get(
                                    "reassessment_instructions"
                                ),
                                dict,
                            )
                            else None
                        ),
                    }
                    message = (
                        "This is a new bounded adaptive-verification cycle. "
                        "Reassess the same original claim using the newly "
                        "combined verified evidence. You may retain or revise "
                        "your earlier conclusion; do not treat retrieval or "
                        "additional evidence as proof by itself. Use your own "
                        "prior response and the Synthesizer's feedback, but "
                        "do not defer to another fact-checker's conclusion. "
                        "Prior cycle context (JSON):\n"
                        f"{json.dumps(prior_context, ensure_ascii=False, indent=2)}"
                        f"\n\n{initial_message}"
                    )
            else:
                message = create_agent_reassessment_message(
                    evidence_message,
                    latest_responses[role],
                    previous_synthesizer,
                    round_number,
                    dataset,
                )
            response = request_fact_checker(
                user_proxy,
                agents[role],
                role,
                message,
                item["claim"],
                evidence_catalog,
            )
            previous_response = (
                prior_agent_responses.get(role)
                if round_number == 1
                and isinstance(prior_agent_responses, dict)
                else latest_responses.get(role)
            )
            initial_response = initial_responses.get(
                role, previous_response or response
            )
            updated_responses[role] = response
            if round_number == 1:
                initial_responses[role] = response
            round_history.append(
                build_reassessment_history_entry(
                    round_number,
                    response,
                    initial_response,
                    previous_response,
                    feedback,
                )
            )

        latest_responses.update(updated_responses)
        if set(latest_responses) != set(AGENT_ROLES):
            raise ValueError(
                "Fact-checking round ended without valid responses from P, M, and N."
            )

        synthesizer_message = create_synthesizer_message(
            item["claim"],
            latest_responses["P"],
            latest_responses["M"],
            latest_responses["N"],
            dataset,
            evidence_catalog=evidence_catalog,
            round_number=round_number,
        )
        prediction_disagreement = len({
            latest_responses[role]["prediction"]
            for role in AGENT_ROLES
        }) > 1

        def validate_synthesizer_response(response_text):
            analysis = parse_synthesizer_response(
                response_text,
                require_analysis=True,
            )
            invalid_indices = [
                index
                for index in analysis["relevant_evidence_indices"]
                if index not in valid_evidence_indices
            ]
            if invalid_indices:
                raise ValueError(
                    "Synthesizer referenced evidence indices not supplied "
                    f"to the agents: {invalid_indices}."
                )
            if prediction_disagreement != (
                "PREDICTION" in analysis["disagreement_types"]
            ):
                raise ValueError(
                    "Synthesizer PREDICTION disagreement type must match "
                    "whether the fact-checker predictions differ."
                )
            return analysis

        valid_evidence_indices = {
            entry["evidence_index"] for entry in evidence_catalog
        }
        synthesizer_analysis = request_validated_prediction_response(
            user_proxy,
            synthesizer,
            "Synthesizer",
            synthesizer_message,
            validate_synthesizer_response,
        )

        round_history.append({
            "round": round_number,
            "synthesizer": synthesizer_analysis,
        })
        previous_synthesizer = synthesizer_analysis
        has_reassessment_issue = (
            synthesizer_analysis["disagreement_exists"]
            or bool(synthesizer_analysis["reassessment_instructions"])
        )
        if synthesizer_analysis["terminate"] or not has_reassessment_issue:
            break
        if round_number == MAX_PREDICTION_ROUNDS:
            break

    return {
        "evidence_catalog": evidence_catalog,
        "initial_responses": initial_responses,
        "latest_responses": latest_responses,
        "round_history": round_history,
        "synthesizer_analysis": previous_synthesizer,
    }


# ============================================================
# SYNTHESIZER MESSAGE
# ============================================================

def create_synthesizer_message(
    claim,
    res1_summary,
    res2_summary,
    res3_summary,
    dataset="RAWFC",
    evidence_catalog=None,
    round_number=1,
):
    agent_responses = (res1_summary, res2_summary, res3_summary)
    if all(isinstance(response, dict) for response in agent_responses):
        payload = {
            "round": round_number,
            "claim": claim,
            "evidence": evidence_catalog or [],
            "agents": list(agent_responses),
        }
        return (
            "Analyze the three independent fact-checker responses against "
            "the same claim and evidence catalog. Do not count votes. Check "
            "prediction, evidence-reference, reasoning, and evidence-coverage "
            "disagreements, including whether unanimous conclusions are "
            "adequately supported. Identify specific agents and evidence "
            "indices, and give targeted reassessment instructions. "
            "If no meaningful issue remains, set terminate=true.\n\n"
            f"Case data (JSON):\n"
            f"{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
            "Return ONLY JSON with fields feedback, suggestion, terminate, "
            "disagreement_exists, disagreement_types, agents_involved, "
            "prediction_differences, relevant_evidence_indices, explanation, "
            "and reassessment_instructions. disagreement_types may contain "
            "PREDICTION, EVIDENCE, REASONING, COVERAGE, and "
            "UNSUPPORTED_SHARED_CONCLUSION. reassessment_instructions maps "
            "agent role P, M, or N to a specific instruction. feedback, "
            "suggestion, and explanation must be non-empty strings; terminate "
            "and disagreement_exists must be booleans. disagreement_exists "
            "must be true exactly when disagreement_types is non-empty. Use "
            "only the listed disagreement types and agent roles, with no "
            "duplicates. Each prediction_differences item must contain a "
            "valid agent and a True, Half, or False prediction. "
            "relevant_evidence_indices must contain unique positive indices "
            "from the supplied evidence catalog. reassessment_instructions "
            "must map only P, M, or N to non-empty instructions. The "
            "PREDICTION disagreement type must match whether the three agent "
            "predictions differ."
        )

    res1_prediction, res1_justification = extract_values(
        res1_summary, claim
    )

    res2_prediction, res2_justification = extract_values(
        res2_summary, claim
    )

    res3_prediction, res3_justification = extract_values(
        res3_summary, claim
    )

    if dataset == "RAWFC":

        message = (

            "Please aggregate the evaluations and predictions "
            "from Fact Checkers.\n"

            f"Claim:{claim}\n"

            "Result of Fact Checker 1:\n"
            f"\tPrediction:{res1_prediction}\n"
            f"\tJustification:{res1_justification}\n"

            "Result of Fact Checker 2:\n"
            f"\tPrediction:{res2_prediction}\n"
            f"\tJustification:{res2_justification}\n"

            "Result of Fact Checker 3:\n"
            f"\tPrediction:{res3_prediction}\n"
            f"\tJustification:{res3_justification}\n"

            "\nReturn ONLY a valid JSON object in exactly this format:\n"

            '{"feedback": "<feedback>", '
            '"suggestion": "<suggestion>", '
            '"terminate": <true/false>}'
        )

    else:

        message = (

            f"请汇总事实核查员的评估和预测。\n"
            f"主张:{claim}\n"

            f"事实核查员1的结果:\n"
            f"\t预测:{res1_prediction}\n"
            f"\t理由:{res1_justification}\n"

            f"事实核查员2的结果:\n"
            f"\t预测:{res2_prediction}\n"
            f"\t理由:{res2_justification}\n"

            f"事实核查员3的结果:\n"
            f"\t预测:{res3_prediction}\n"
            f"\t理由:{res3_justification}\n"

            "\n请仅以JSON对象的形式返回结果:\n"

            '{"feedback": "<feedback>", '
            '"suggestion": "<suggestion>", '
            '"terminate": <true/false>}'
        )

    return message


def create_agent_reassessment_message(
    evidence_message,
    previous_response,
    synthesizer_analysis,
    round_number,
    dataset="RAWFC",
):
    instruction = synthesizer_analysis["reassessment_instructions"].get(
        previous_response["agent"],
        synthesizer_analysis["suggestion"],
    )
    if dataset == "RAWFC":
        reassessment = (
            f"Reassessment for round {round_number}. You initially predicted "
            f"{previous_response['prediction']}.\n"
            f"Your previous reasoning: {previous_response['reasoning']}\n"
            f"Specific feedback: {instruction}\n"
            f"Synthesizer analysis: {synthesizer_analysis['explanation']}\n"
            "Reconsider the same evidence. You may revise or retain your "
            "prediction, but explain the decision and cite only supplied "
            "evidence. Do not use another agent's conclusion as evidence."
        )
    else:
        reassessment = (
            f"第{round_number}轮重新评估。你最初的预测是"
            f"{previous_response['prediction']}。\n"
            f"你先前的推理：{previous_response['reasoning']}\n"
            f"具体反馈：{instruction}\n"
            f"综合分析：{synthesizer_analysis['explanation']}\n"
            "请基于相同证据重新考虑。可以修改或保留预测，但须解释理由，"
            "且只能引用已提供的证据。不得将其他核查员的结论当作证据。"
        )
    return f"{evidence_message}\n\n{reassessment}"


def evidence_reference_contract(dataset):
    if dataset == "RAWFC":
        return (
            "Structured evidence-citation contract: supporting_evidence may "
            "contain only supplied evidence indices classified SUPPORTS by "
            "Stage 2; refuting_evidence may contain only supplied indices "
            "classified REFUTES by Stage 2. Do not cite an index with any "
            "other or missing classification, invent indices, repeat an "
            "index, or put one index in both lists. A report_index, when "
            "included, must match the evidence catalog. Never change or "
            "override a Stage-2 classification. You may discuss partial "
            "support, mixed evidence, source-text nuance, or a disagreement "
            "with a Stage-2 classification in reasoning and limitations, but "
            "such discussion does not change which structured citation list "
            "the evidence is allowed in."
        )
    return (
        "结构化证据引用约定：supporting_evidence只能包含Stage 2分类为"
        "SUPPORTS的已提供证据索引；refuting_evidence只能包含Stage 2分类为"
        "REFUTES的已提供索引。其他分类或缺少分类的证据不得放入这两个"
        "列表。不得编造或重复索引，也不得将同一索引放入两个列表。"
        "如填写report_index，必须与证据目录一致。不得更改或覆盖Stage 2"
        "分类。可以在reasoning和limitations中讨论部分支持、混合证据、"
        "原文细节或对Stage 2分类的不同看法，但这些讨论不得改变结构化"
        "引用允许放入的列表。"
    )


# ============================================================
# META MESSAGE
# ============================================================

def create_meta_message(
    item,
    dataset="RAWFC"
):

    if dataset == "RAWFC":

        evidence_header = "Evidence:\n"
        no_evidence_text = "No evidence provided\n\n"
        claim_prefix = "Claim:"

    else:

        evidence_header = "证据:\n"
        no_evidence_text = "没有提供证据\n\n"
        claim_prefix = "主张:"

    evidence = evidence_header

    assessments = item.get("evidence_assessments")
    if isinstance(assessments, list):
        for assessment in assessments:
            if not isinstance(assessment, dict):
                continue
            source = []
            if assessment.get("report_index") is not None:
                source.append(f"report_index={assessment['report_index']}")
            if assessment.get("report_id"):
                source.append(f"report_id={assessment['report_id']}")
            if assessment.get("source_domain"):
                source.append(f"domain={assessment['source_domain']}")
            if assessment.get("source_link"):
                source.append(f"link={assessment['source_link']}")
            source_text = f" ({', '.join(source)})" if source else ""
            evidence += (
                f"Evidence {assessment.get('evidence_index', '?')}"
                f"{source_text}\n"
                f"Relevance: {assessment.get('relevance', 'UNKNOWN')}; "
                f"Classification: "
                f"{assessment.get('classification', 'UNKNOWN')}; "
                f"Scope: {assessment.get('scope', 'UNKNOWN')}\n"
                f"Text: {assessment.get('evidence_text', '')}\n"
                f"Explanation: {assessment.get('explanation', '')}\n"
            )

        contradictions = item.get("contradictions")
        if isinstance(contradictions, list) and contradictions:
            evidence += "Reported evidence contradictions:\n"
            for contradiction in contradictions:
                if isinstance(contradiction, dict):
                    evidence += (
                        f"- Evidence indices "
                        f"{contradiction.get('evidence_indices', [])}: "
                        f"{contradiction.get('explanation', '')}\n"
                    )

        summary = item.get("verification_summary")
        if isinstance(summary, dict):
            evidence += (
                "Verification summary (not a claim verdict): "
                f"{json.dumps(summary, ensure_ascii=False)}\n"
            )
    elif isinstance(item.get("verified_evidence"), list):
        for evidence_item in item["verified_evidence"]:
            evidence += f"{evidence_item}\n"
    elif isinstance(item.get("verified_evidence"), str):
        evidence += f"{item['verified_evidence']}\n"

    if evidence == evidence_header:

        evidence += no_evidence_text

    message = (
        f"{claim_prefix}{item['claim']}\n\n"
        f"{evidence}\n"
        f"{evidence_reference_contract(dataset)}"
    )

    return message


# ============================================================
# RE-EVALUATION MESSAGE
# ============================================================

def create_reeval_message(
    meta_message,
    synthesizer_res_summary,
    fc_res_summary1,
    fc_res_summary2,
    fc_res_summary3,
    dataset="RAWFC"
):

    synthesizer_res_summary = parse_synthesizer_response(
        synthesizer_res_summary
    )

    fc_res_summary1 = extract_outermost_json(
        fc_res_summary1
    )

    fc_prediction1, fc_justification1 = extract_values(
        fc_res_summary1
    )

    fc_res_summary2 = extract_outermost_json(
        fc_res_summary2
    )

    fc_prediction2, _ = extract_values(
        fc_res_summary2
    )

    fc_res_summary3 = extract_outermost_json(
        fc_res_summary3
    )

    fc_prediction3, _ = extract_values(
        fc_res_summary3
    )

    prediction_list = [
        fc_prediction1,
        fc_prediction2,
        fc_prediction3,
    ]

    unique_predictions = list(
        set(prediction_list)
    )

    if dataset == "RAWFC":

        if len(unique_predictions) == 2:

            dis_msg = (

                f"and work towards reaching a consensus "
                f"between '{unique_predictions[0]}' and "
                f"'{unique_predictions[1]}'."

            )

        elif len(unique_predictions) == 3:

            dis_msg = (

                f"and work towards reaching a consensus "
                f"among '{unique_predictions[0]}', "
                f"'{unique_predictions[1]}', and "
                f"'{unique_predictions[2]}'."

            )

        else:

            dis_msg = ""

        message = (

            "There are discrepancies in the prediction "
            "results from different Fact Checkers. "

            f"Please reflect on these differences "
            f"{dis_msg}\n"

            f"\n{meta_message}\n"

            "Previous Prediction and Justification:\n"

            f"\tPrediction:{fc_prediction1}\n"
            f"\tJustification:{fc_justification1}\n\n"

            "The Synthesizer has identified key areas "
            "where perspectives differ: "
            f"'{synthesizer_res_summary.get('feedback', '')}'.\n\n"
            "The Synthesizer suggests: "
            f"'{synthesizer_res_summary.get('suggestion', '')}'.\n\n"

            "Reflect on your previous prediction in light "
            "of this feedback. "

            "If you believe your prediction should change, "
            "provide the new prediction and justification. "

            "If your prediction remains the same, "
            "explain why."

        )

    else:

        if len(unique_predictions) == 2:

            dis_msg = (

                f"并努力在'{unique_predictions[0]}'和"
                f"'{unique_predictions[1]}'之间达成共识。"

            )

        elif len(unique_predictions) == 3:

            dis_msg = (

                f"并努力在'{unique_predictions[0]}', "
                f"'{unique_predictions[1]}', 和"
                f"'{unique_predictions[2]}'之间达成共识。"

            )

        else:

            dis_msg = ""

        message = (

            "不同事实核查员的预测结果存在差异。"

            f"请反思这些差异{dis_msg}\n"

            f"\n{meta_message}\n"

            "之前的预测和理由:\n"

            f"\t预测:{fc_prediction1}\n"
            f"\t理由:{fc_justification1}\n\n"

            "协调者反馈的内容中，多位事实核查员观点的"
            "关键分歧点在于："

            f"'{synthesizer_res_summary.get('feedback', '')}'.\n\n"
            "协调者的建议是："
            f"'{synthesizer_res_summary.get('suggestion', '')}'.\n\n"

            "请根据这一反馈反思你之前的预测。"

            "如果你认为你的预测应该改变，请提供新的预测和理由。"

            "如果你的预测保持不变，请解释原因。"

        )

    return message, synthesizer_res_summary


# ============================================================
# FINALIZER MESSAGE
# ============================================================

def create_finalizer_message(
    claim,
    res1_summary,
    res2_summary,
    res3_summary,
    dataset="RAWFC",
    evidence_catalog=None,
    round_history=None,
    synthesizer_analysis=None,
):
    agent_responses = (res1_summary, res2_summary, res3_summary)
    if all(isinstance(response, dict) for response in agent_responses):
        payload = {
            "claim": claim,
            "evidence": evidence_catalog or [],
            "latest_agent_responses": list(agent_responses),
            "round_history": round_history or [],
            "synthesizer_analysis": synthesizer_analysis,
        }
        language = (
            "Evaluate the claim directly from the supplied verified evidence, "
            "citations, contradictions, and agent reasoning. Do not select a "
            "verdict by majority vote. Explain how you weigh conflicting "
            "evidence and partial coverage. Cite only supplied evidence "
            "indices and do not add outside facts. "
            f"{evidence_reference_contract(dataset)}"
            if dataset == "RAWFC"
            else
            "请根据提供的已验证证据、引用、矛盾和核查员推理直接评估主张。"
            "不得按多数票决定。解释如何权衡冲突证据和部分覆盖情况。"
            "只能引用提供的证据索引，不得添加外部事实。"
            f"{evidence_reference_contract(dataset)}"
        )
        return (
            f"{language}\nCase data (JSON):\n"
            f"{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
            +
            (
                "Return ONLY JSON with fields agent (Finalizer), claim, "
                "prediction (True, Half, or False), supporting_evidence, "
                "refuting_evidence, reasoning, and limitations. Each evidence "
                "reference must contain evidence_index and a reason; include "
                "report_index only when provided by the evidence catalog."
                if dataset == "RAWFC"
                else
                "仅返回JSON，字段为agent（Finalizer）、claim、prediction"
                "（True、Half或False）、supporting_evidence、"
                "refuting_evidence、reasoning和limitations。每项引用须包含"
                "evidence_index和reason；仅当证据目录提供report_index时填写。"
            )
        )

    res1_prediction, res1_justification = extract_values(
        res1_summary, claim
    )

    res2_prediction, res2_justification = extract_values(
        res2_summary, claim
    )

    res3_prediction, res3_justification = extract_values(
        res3_summary, claim
    )

    if dataset == "RAWFC":

        message = (

            "Please make the final decision on the authenticity "
            "of the claim\n\n"

            f"Claim:{claim}\n"

            "Result of Fact Checker 1:\n"

            f"\tPrediction:{res1_prediction}\n"
            f"\tJustification:{res1_justification}\n"

            "Result of Fact Checker 2:\n"

            f"\tPrediction:{res2_prediction}\n"
            f"\tJustification:{res2_justification}\n"

            "Result of Fact Checker 3:\n"

            f"\tPrediction:{res3_prediction}\n"
            f"\tJustification:{res3_justification}\n\n"

            "Return ONLY a valid JSON object in exactly this format:\n"

            '{"claim": "<claim>", '
            '"prediction": "<prediction>", '
            '"justification": "<justification>"}'

        )

    else:

        message = (

            "请就该主张的真实性做出最终决定。\n\n"

            f"主张:{claim}\n"

            f"事实核查员1的结果:\n"
            f"\t预测:{res1_prediction}\n"
            f"\t理由:{res1_justification}\n"

            f"事实核查员2的结果:\n"
            f"\t预测:{res2_prediction}\n"
            f"\t理由:{res2_justification}\n"

            f"事实核查员3的结果:\n"
            f"\t预测:{res3_prediction}\n"
            f"\t理由:{res3_justification}\n\n"

            "请仅以JSON对象返回最终结果:\n"

            '{"claim": "<claim>", '
            '"prediction": "<prediction>", '
            '"justification": "<justification>"}'

        )

    return message


def finalize_prediction(item, prediction_run, user_proxy, finalizer, dataset):
    finalizer_message = create_finalizer_message(
        item["claim"],
        prediction_run["latest_responses"]["P"],
        prediction_run["latest_responses"]["M"],
        prediction_run["latest_responses"]["N"],
        dataset,
        evidence_catalog=prediction_run["evidence_catalog"],
        round_history=prediction_run["round_history"],
        synthesizer_analysis=prediction_run["synthesizer_analysis"],
    )
    return request_validated_prediction_response(
        user_proxy,
        finalizer,
        "Finalizer",
        finalizer_message,
        lambda response: parse_agent_response(
            response,
            item["claim"],
            prediction_run["evidence_catalog"],
            "Finalizer",
        ),
    )


def is_complete_prediction_output(payload, item, run_id):
    if not isinstance(payload, dict):
        return False
    for field in ("event_id", "claim", "label", "run_id"):
        expected = run_id if field == "run_id" else item[field]
        if payload.get(field) != expected:
            return False
    try:
        prediction = normalize_prediction(payload.get("prediction"))
    except ValueError:
        return False
    finalizer = payload.get("finalizer_response")
    if not isinstance(finalizer, dict) or finalizer.get("agent") != "Finalizer":
        return False
    try:
        finalizer_prediction = normalize_prediction(
            finalizer.get("prediction")
        )
    except ValueError:
        return False
    if finalizer_prediction != prediction:
        return False
    responses = payload.get("agent_responses")
    if not isinstance(responses, dict) or set(responses) != set(AGENT_ROLES):
        return False
    return all(
        isinstance(responses[role], dict)
        and responses[role].get("agent") == role
        for role in AGENT_ROLES
    )


def validate_prediction_checkpoint(payload, item, run_id):
    if not is_complete_prediction_output(payload, item, run_id):
        raise ValueError(
            f"Completed prediction checkpoint for {item['event_id']} does "
            "not match its claim, label, run ID, or required output fields."
        )


def restore_prediction_output_from_database(item, run, args):
    final_prediction = None
    finalizer_response = None
    for candidate in reversed(
        get_final_predictions(run["run_id"], db_path=args.db_path)
    ):
        response = candidate.get("finalizer_response")
        if isinstance(response, dict):
            final_prediction = candidate
            finalizer_response = response
            break
    if final_prediction is None:
        print("Prediction recovery: no structured finalizer response found.")
        return None

    responses = {}
    for record in get_agent_responses(run["run_id"], db_path=args.db_path):
        role = record.get("agent_name")
        response = record.get("response")
        if role in AGENT_ROLES and isinstance(response, dict):
            responses[role] = response
    if set(responses) != set(AGENT_ROLES):
        print(
            "Prediction recovery: missing fact-checker responses "
            f"({sorted(responses)})."
        )
        return None

    confidence_history = get_confidence_scores(
        run["run_id"], db_path=args.db_path
    )
    reliability_assessment = (
        confidence_history[-1].get("score_payload")
        if confidence_history
        else None
    )
    payload = {
        "event_id": item["event_id"],
        "claim": item["claim"],
        "label": item["label"],
        "run_id": run["run_id"],
        "dataset_name": item.get("dataset_name", args.dataset),
        "dataset_split": item.get("dataset_split", args.task),
        "prediction": normalize_prediction(
            final_prediction.get("prediction")
        ),
        "justification": final_prediction.get("justification", ""),
        "finalizer_response": finalizer_response,
        "agent_responses": responses,
        "round_history": [],
        "synthesizer_analysis": {},
        "reliability_assessment": reliability_assessment,
    }
    if is_complete_prediction_output(payload, item, run["run_id"]):
        return payload
    print(
        "Prediction recovery: stored records do not satisfy the output "
        f"contract (finalizer={finalizer_response.get('agent')!r}, "
        f"roles={sorted(responses)}, prediction={payload['prediction']!r})."
    )
    return None


# ============================================================
# MAIN
# ============================================================

def _run_prediction_pipeline():
    global _ACTIVE_DATABASE_RUN_ID, _ACTIVE_DATABASE_PATH
    global _CURRENT_PREDICTION_EVENT_ID
    _CURRENT_PREDICTION_EVENT_ID = None
    _RETRIED_PREDICTION_CLAIMS.clear()

    parser = argparse.ArgumentParser(

        description=(
            "Run prediction on all claims from Stage-2 evidence output."
        )

    )

    parser.add_argument(

        "--model_name",
        type=str,
        default="qwen-3.8-27b",
        help="Base model"

    )

    parser.add_argument(

        "--data_dir",
        type=str,
        default=ROOT / "results" / "evidence_verify",
        help="Directory containing Stage-2 verification results"

    )

    parser.add_argument(

        "--task",
        type=str,
        choices=["train", "val", "test"],
        default="test"

    )

    parser.add_argument(

        "--dataset",
        type=str,
        required=True,
        choices=["GuardEval", "RAWFC"]

    )

    parser.add_argument(

        "--output_dir",
        type=str,
        default=ROOT / "results" / "prediction",
        help="Directory to save prediction results"

    )

    parser.add_argument(
        "--calibration_file",
        type=Path,
        default=None,
        help="Optional train-fitted agent temperature calibration JSON"
    )

    parser.add_argument(
        "--scoring_config",
        type=Path,
        default=None,
        help="Optional validation-selected weights and reliability thresholds JSON"
    )

    parser.add_argument(
        "--thresholds_file",
        type=Path,
        default=None,
        help="Optional thresholds selected from RAWFC validation predictions"
    )

    parser.add_argument(
        "--adaptive_verification",
        action="store_true",
        help=(
            "Run bounded adaptive verification over unused claim-associated "
            "RAWFC reports (additional model calls may be made)"
        ),
    )
    parser.add_argument(
        "--report_data_dir",
        type=Path,
        default=ROOT / "dataset",
        help="Dataset root used to load the original claim-associated reports",
    )
    parser.add_argument(
        "--max_adaptive_rounds",
        type=int,
        default=DEFAULT_MAX_ADAPTIVE_ROUNDS,
        help="Maximum adaptive evidence cycles, separate from prediction rounds",
    )
    parser.add_argument(
        "--adaptive_top_k",
        type=int,
        default=DEFAULT_ADDITIONAL_REPORTS,
        help="Maximum unused reports selected in each adaptive cycle",
    )
    parser.add_argument(
        "--adaptive_reliability_threshold",
        type=float,
        default=DEFAULT_LOW_RELIABILITY_THRESHOLD,
        help="Trigger adaptive verification below this reliability index",
    )
    parser.add_argument(
        "--db_path",
        type=Path,
        default=DEFAULT_DATABASE_PATH,
        help="SQLite database path for persistent claim history",
    )

    args = parser.parse_args()
    if args.max_adaptive_rounds < 0:
        parser.error("--max_adaptive_rounds must be zero or greater")
    if args.adaptive_top_k <= 0:
        parser.error("--adaptive_top_k must be greater than zero")
    if not 0 <= args.adaptive_reliability_threshold <= 1:
        parser.error("--adaptive_reliability_threshold must be between 0 and 1")
    if args.adaptive_verification and args.dataset != "RAWFC":
        parser.error("--adaptive_verification currently supports RAWFC only")

    ModelConfig.prompt_for_api_key("Stage 3 - prediction")

    calibration_temperatures = None
    if args.calibration_file is not None:
        calibration_data = json.loads(
            args.calibration_file.read_text(encoding="utf-8")
        )
        if (
            not isinstance(calibration_data, dict)
            or calibration_data.get("fitted_on_split") != "train"
            or not isinstance(calibration_data.get("agents"), dict)
        ):
            raise ValueError(
                "Calibration file must contain agent temperatures fitted on "
                "the RAWFC train split."
            )
        calibration_temperatures = {}
        for role in AGENT_ROLES:
            agent_config = calibration_data["agents"].get(role)
            if not isinstance(agent_config, dict):
                raise ValueError(
                    f"Calibration file has no fitted temperature for {role}."
                )
            temperature = agent_config.get("temperature")
            if (
                not isinstance(temperature, (int, float))
                or isinstance(temperature, bool)
                or not math.isfinite(temperature)
                or temperature <= 0
            ):
                raise ValueError(
                    f"Calibration file has an invalid temperature for {role}."
                )
            calibration_temperatures[role] = float(temperature)

    scoring_weights = DEFAULT_WEIGHTS
    scoring_thresholds = DEFAULT_THRESHOLDS
    weight_status = "provisional_equal_weights"
    threshold_status = "provisional"
    if args.scoring_config is not None:
        scoring_config = json.loads(
            args.scoring_config.read_text(encoding="utf-8")
        )
        if not isinstance(scoring_config, dict):
            raise ValueError("Scoring configuration must be a JSON object.")
        scoring_weights = validate_weights(
            scoring_config.get("weights", scoring_weights)
        )
        scoring_thresholds = validate_thresholds(
            scoring_config.get("thresholds", scoring_thresholds)
        )
        if "weights" in scoring_config:
            if scoring_config.get("fitted_on_split") != "val":
                raise ValueError(
                    "Custom reliability weights must be selected using the "
                    "validation split."
                )
            weight_status = "validation_selected"
        threshold_status = scoring_config.get(
            "threshold_status", "provisional"
        )
        if threshold_status not in {"provisional", "validation_selected"}:
            raise ValueError("Invalid threshold selection status.")
        if (
            threshold_status == "validation_selected"
            and scoring_config.get("fitted_on_split") != "val"
        ):
            raise ValueError(
                "Validation-selected thresholds must identify the validation "
                "split as their fitting source."
            )

    if args.thresholds_file is not None:
        threshold_config = json.loads(
            args.thresholds_file.read_text(encoding="utf-8")
        )
        if (
            not isinstance(threshold_config, dict)
            or threshold_config.get("fitted_on_split") != "val"
            or threshold_config.get("threshold_status")
            != "validation_selected"
        ):
            raise ValueError(
                "Threshold file must contain thresholds selected on the "
                "RAWFC validation split."
            )
        scoring_thresholds = validate_thresholds(
            threshold_config.get("thresholds")
        )
        threshold_status = "validation_selected"

    # ========================================================
    # DATA DIRECTORY
    # ========================================================

    data_dir = Path(args.data_dir)

    if args.dataset == "GuardEval":

        data_dir = data_dir / "GuardEval"

    elif args.dataset == "RAWFC":

        data_dir = data_dir / "RAWFC"

    # ========================================================
    # LOAD 7 RANDOM STAGE-2 CLAIMS
    # ========================================================

    data = load_dataset(

        data_dir,
        args.task

    )
    initialize_database(args.db_path)

    raw_claims_by_id = {}
    if args.adaptive_verification:
        from evidence_extraction import load_data as load_raw_claims

        raw_claims = load_raw_claims(
            args.report_data_dir,
            args.dataset,
            args.task,
        )
        raw_claims_by_id = {
            claim["event_id"].replace(".json", ""): claim
            for claim in raw_claims
        }
        for item in data:
            event_id = item["event_id"].replace(".json", "")
            raw_claim = raw_claims_by_id.get(event_id)
            if raw_claim is None:
                raise ValueError(
                    "Adaptive verification cannot find the original RAWFC "
                    f"report pool for claim {item['event_id']}."
                )
            if raw_claim["claim"] != item["claim"]:
                raise ValueError(
                    "Adaptive verification claim text does not match the "
                    f"original RAWFC record for {item['event_id']}."
                )

    print(
        f"\nStarting prediction for "
        f"{len(data)} Stage-2 claims.\n"
    )

    # ========================================================
    # OUTPUT DIRECTORY
    # ========================================================

    output_dir = (

        Path(args.output_dir)
        / args.dataset
        / args.task

    )

    adaptive_extractor = None
    adaptive_extraction_proxy = None
    adaptive_verifier = None
    adaptive_verification_proxy = None

    handler = PromptHandler()

    model_config = ModelConfig()

    llm_config = model_config.get_config(
        args.model_name
    )

    # ========================================================
    # PROMPTS
    # ========================================================

    if args.dataset == "RAWFC":

        fact_checker_p_sys_message = (
            handler.handle_prompt(
                "Fact_Checker_P_en"
            )
        )

        fact_checker_m_sys_message = (
            handler.handle_prompt(
                "Fact_Checker_M_en"
            )
        )

        fact_checker_n_sys_message = (
            handler.handle_prompt(
                "Fact_Checker_N_en"
            )
        )

        synthesizer_sys_message = (
            handler.handle_prompt(
                "Synthesizer_en"
            )
        )

        finalizer_sys_message = (
            handler.handle_prompt(
                "Finalizer_en"
            )
        )

        fact_checker_names = [
            "Fact Checker P",
            "Fact Checker M",
            "Fact Checker N",
        ]

        synthesizer_name = "Synthesizer"

        finalizer_name = "Finalizer"

        summary_prompt = (
            "Return ONLY JSON with fields agent, claim, prediction "
            "(True|Half|False), class_probabilities "
            "({True:number,Half:number,False:number}, values in [0,1] summing "
            "to 1, with prediction at a maximum), "
            "supporting_evidence (array of objects with "
            "evidence_index, optional report_index, reason), refuting_evidence "
            "(same schema), reasoning, and limitations (array of strings)."
        )

        max_turns = MAX_PREDICTION_ROUNDS

    else:

        fact_checker_p_sys_message = (
            handler.handle_prompt(
                "Fact_Checker_P_ch"
            )
        )

        fact_checker_m_sys_message = (
            handler.handle_prompt(
                "Fact_Checker_M_ch"
            )
        )

        fact_checker_n_sys_message = (
            handler.handle_prompt(
                "Fact_Checker_N_ch"
            )
        )

        synthesizer_sys_message = (
            handler.handle_prompt(
                "Synthesizer_ch"
            )
        )

        finalizer_sys_message = (
            handler.handle_prompt(
                "Finalizer_ch"
            )
        )

        fact_checker_names = [
            "事实核查员P",
            "事实核查员M",
            "事实核查员N",
        ]

        synthesizer_name = "协调者"

        finalizer_name = "最终决策者"

        summary_prompt = (
            "仅返回JSON，字段为agent、claim、prediction（True|Half|False）、"
            "class_probabilities（True、Half、False三个概率，均在0到1之间且"
            "总和为1，prediction须为最大概率类别之一）、"
            "supporting_evidence（包含evidence_index、可选report_index、"
            "reason的对象数组）、refuting_evidence（相同结构）、reasoning和"
            "limitations（字符串数组）。"
        )

        max_turns = MAX_PREDICTION_ROUNDS

    # ========================================================
    # USER PROXY
    # ========================================================

    user_proxy = UserProxyAgent(

        "user_proxy",

        code_execution_config=False,

        human_input_mode="NEVER"

    )

    # ========================================================
    # FACT CHECKER AGENTS
    # ========================================================

    fact_checker_p = AssistantAgent(

        name=fact_checker_names[0],

        system_message=fact_checker_p_sys_message,

        llm_config=llm_config,

        human_input_mode="NEVER",

        is_termination_msg=lambda msg:

            "TERMINATE" in msg.get(
                "content",
                ""
            )

    )

    fact_checker_m = AssistantAgent(

        name=fact_checker_names[1],

        system_message=fact_checker_m_sys_message,

        llm_config=llm_config,

        human_input_mode="NEVER",

        is_termination_msg=lambda msg:

            "TERMINATE" in msg.get(
                "content",
                ""
            )

    )

    fact_checker_n = AssistantAgent(

        name=fact_checker_names[2],

        system_message=fact_checker_n_sys_message,

        llm_config=llm_config,

        human_input_mode="NEVER",

        is_termination_msg=lambda msg:

            "TERMINATE" in msg.get(
                "content",
                ""
            )

    )

    # ========================================================
    # SYNTHESIZER
    # ========================================================

    synthesizer = AssistantAgent(

        name=synthesizer_name,

        system_message=synthesizer_sys_message,

        llm_config=llm_config,

        human_input_mode="NEVER",

        is_termination_msg=lambda msg:

            "TERMINATE" in msg.get(
                "content",
                ""
            )

    )

    # ========================================================
    # FINALIZER
    # ========================================================

    finalizer = AssistantAgent(

        name=finalizer_name,

        system_message=finalizer_sys_message,

        llm_config=llm_config,

        human_input_mode="NEVER",

        is_termination_msg=lambda msg:

            "TERMINATE" in msg.get(
                "content",
                ""
            )

    )

    # ========================================================
    # PROCESS CLAIMS
    # ========================================================

    i = 0
    completed_claims = 0
    resumed_claims = 0
    failed_claims = 0

    def fail_claim(run_id, item, error):
        global _ACTIVE_DATABASE_RUN_ID, _CURRENT_PREDICTION_EVENT_ID
        nonlocal failed_claims
        record_failed_claim(
            run_id,
            "prediction",
            type(error).__name__,
            f"{type(error).__name__}: {error}",
            db_path=args.db_path,
        )
        update_run_status(
            run_id,
            "failed",
            db_path=args.db_path,
            error_summary=f"{type(error).__name__}: {error}",
        )
        failed_claims += 1
        _ACTIVE_DATABASE_RUN_ID = None
        _CURRENT_PREDICTION_EVENT_ID = None
        print(
            f"Prediction failed for claim {item['event_id']}; "
            f"continuing: {error}"
        )

    while i < len(data):

        item = data[i]
        output_file = output_dir / f"{item['event_id']}.json"
        existing_output = None
        if output_file.is_file():
            try:
                with open(output_file, "r", encoding="utf-8") as file:
                    existing_output = json.load(file)
            except (OSError, json.JSONDecodeError) as exc:
                print(
                    f"Existing prediction JSON could not be read "
                    f"({output_file}): {exc}"
                )

        run_id = item.get("run_id")
        if run_id is None and isinstance(existing_output, dict):
            run_id = existing_output.get("run_id")
        run_configuration = {
            "model_name": args.model_name,
            "adaptive_verification": args.adaptive_verification,
        }
        if run_id is None:
            run = get_or_resume_claim_run(
                item["event_id"],
                item["claim"],
                item["label"],
                item.get("dataset_name", args.dataset),
                item.get("dataset_split", args.task),
                configuration=run_configuration,
                db_path=args.db_path,
            )
        else:
            run = ensure_claim_run(
                item["event_id"],
                item["claim"],
                item["label"],
                item.get("dataset_name", args.dataset),
                item.get("dataset_split", args.task),
                run_id=run_id,
                configuration=run_configuration,
                adaptive_verification_enabled=args.adaptive_verification,
                db_path=args.db_path,
            )
        _ACTIVE_DATABASE_RUN_ID = run["run_id"]
        _ACTIVE_DATABASE_PATH = args.db_path
        _CURRENT_PREDICTION_EVENT_ID = item["event_id"]

        print("\n" + "=" * 60)

        print(
            f"PROCESSING CLAIM "
            f"{i + 1} OF {len(data)}"
        )

        print(
            f"Event ID: "
            f"{item.get('event_id')}"
        )

        print(
            f"Claim: "
            f"{item.get('claim')}"
        )

        print("=" * 60)

        try:
            if (
                isinstance(existing_output, dict)
                and existing_output.get("run_id") is not None
                and existing_output.get("run_id") != run["run_id"]
            ):
                raise ValueError(
                    f"Output file {output_file} belongs to run "
                    f"{existing_output['run_id']}, not {run['run_id']}. "
                    "Use a separate output directory for a new experiment."
                )

            run_status = get_run_status(run["run_id"], db_path=args.db_path)
            database_output = get_prediction_output(
                run["run_id"],
                db_path=args.db_path,
            )
            if database_output is not None:
                validate_prediction_checkpoint(
                    database_output, item, run["run_id"]
                )
                if (
                    existing_output is not None
                    and is_complete_prediction_output(
                        existing_output, item, run["run_id"]
                    )
                ):
                    pass
                else:
                    save_data_to_json(database_output, output_file)
                if run_status != "completed":
                    update_run_status(
                        run["run_id"],
                        "completed",
                        db_path=args.db_path,
                    )
                resumed_claims += 1
                _ACTIVE_DATABASE_RUN_ID = None
                _CURRENT_PREDICTION_EVENT_ID = None
                i += 1
                continue

            if run_status == "completed":
                if is_complete_prediction_output(
                    existing_output, item, run["run_id"]
                ):
                    resumed_claims += 1
                else:
                    restored_output = restore_prediction_output_from_database(
                        item, run, args
                    )
                    if restored_output is not None:
                        save_data_to_json(restored_output, output_file)
                    else:
                        print(
                            "This run is already complete in the database, "
                            "but its prediction records are incomplete; "
                            "skipping it to avoid regenerating predictions."
                        )
                    resumed_claims += 1
                _ACTIVE_DATABASE_RUN_ID = None
                _CURRENT_PREDICTION_EVENT_ID = None
                i += 1
                continue
        except Exception as exc:
            fail_claim(run["run_id"], item, exc)
            i += 1
            continue

        update_run_status(
            run["run_id"],
            "running",
            db_path=args.db_path,
        )
        results_data = {

            "event_id": item["event_id"],

            "claim": item["claim"],

            "label": item["label"],
            "run_id": run["run_id"],
            "dataset_name": item.get("dataset_name", args.dataset),
            "dataset_split": item.get("dataset_split", args.task),

        }

        if not item.get("run_id") and isinstance(item.get("reports"), list):
            store_extraction_stage(
                run["run_id"],
                item["reports"],
                selection_strategy=item.get("selection_strategy", "first"),
                db_path=args.db_path,
            )
            legacy_evidence = build_evidence_catalog(item)
            legacy_assessments = item.get("evidence_assessments", [])
            if (
                isinstance(legacy_assessments, list)
                and all(
                    isinstance(entry, dict)
                    and isinstance(entry.get("report_index"), int)
                    for entry in legacy_assessments
                )
            ):
                store_verification_stage(
                    run["run_id"],
                    legacy_evidence,
                    legacy_assessments,
                    item.get("contradictions", []),
                    item.get("consistency_groups", []),
                    item.get("verification_summary", {}),
                    item.get("verification_status", "success"),
                    db_path=args.db_path,
                )

        # ====================================================
        # PREDICTION / SELECTIVE REASSESSMENT
        # ====================================================

        print(f"\n--- Prediction rounds (maximum {max_turns}) ---")
        try:
            prediction_run = run_fact_checking_rounds(
                item,
                user_proxy,
                {
                    "P": fact_checker_p,
                    "M": fact_checker_m,
                    "N": fact_checker_n,
                },
                synthesizer,
                args.dataset,
                summary_prompt,
            )
        except Exception as exc:
            fail_claim(run["run_id"], item, exc)
            i += 1
            continue
        latest_responses = prediction_run["latest_responses"]
        synthesizer_analysis = prediction_run["synthesizer_analysis"]
        results_data["agent_responses"] = latest_responses
        results_data["round_history"] = prediction_run["round_history"]
        results_data["synthesizer_analysis"] = synthesizer_analysis

        print("\n--- Finalizer ---")
        try:
            finalizer_response = finalize_prediction(
                item,
                prediction_run,
                user_proxy,
                finalizer,
                args.dataset,
            )
        except Exception as exc:
            fail_claim(run["run_id"], item, exc)
            i += 1
            continue
        prediction = finalizer_response["prediction"]
        justification = finalizer_response["reasoning"]

        results_data["prediction"] = prediction

        results_data["justification"] = justification
        results_data["finalizer_response"] = finalizer_response
        reliability_assessment = compute_reliability_assessment(
            latest_responses,
            item.get("evidence_assessments"),
            contradictions=item.get("contradictions"),
            verification_status=item.get("verification_status"),
            verification_summary=item.get("verification_summary"),
            final_prediction=prediction,
            claim_id=item.get("event_id"),
            weights=scoring_weights,
            thresholds=scoring_thresholds,
            calibration_temperatures=calibration_temperatures,
            weight_status=weight_status,
            threshold_status=threshold_status,
        )
        results_data["reliability_assessment"] = reliability_assessment
        initial_reliability_assessment = reliability_assessment
        initial_finalizer_response = finalizer_response
        initial_persistence_data = {
            **results_data,
            "initial_reliability_assessment": initial_reliability_assessment,
            "initial_finalizer_response": initial_finalizer_response,
        }
        try:
            store_prediction_stage(
                run["run_id"],
                initial_persistence_data,
                db_path=args.db_path,
            )
        except Exception as exc:
            fail_claim(run["run_id"], item, exc)
            i += 1
            continue

        if args.adaptive_verification:
            from evidence_extraction import (
                extract_selected_report,
                setup_agents as setup_extraction_agents,
            )
            from evidence_verifier import (
                collect_evidence_items,
                setup_agents as setup_verification_agents,
                verify_evidence_items,
            )

            adaptive_item = {
                **item,
                "agent_responses": latest_responses,
                "round_history": prediction_run["round_history"],
                "synthesizer_analysis": synthesizer_analysis,
                "prediction": prediction,
                "reliability_assessment": reliability_assessment,
            }
            raw_claim = raw_claims_by_id[
                item["event_id"].replace(".json", "")
            ]
            adaptive_cycle = [0]
            adaptive_round_report_indices = [set()]

            def extract_adaptive_reports(selected_reports, claim):
                nonlocal adaptive_extractor, adaptive_extraction_proxy
                adaptive_cycle[0] += 1
                if adaptive_extractor is None:
                    adaptive_extractor, adaptive_extraction_proxy = (
                        setup_extraction_agents(args.model_name, "RAWFC")
                    )
                extracted = [
                    extract_selected_report(
                        selected_report,
                        claim,
                        adaptive_extractor,
                        adaptive_extraction_proxy,
                        "RAWFC",
                    )
                    for selected_report in selected_reports
                ]
                store_extraction_stage(
                    run["run_id"],
                    extracted,
                    selection_strategy="adaptive_bm25",
                    adaptive_round=adaptive_cycle[0],
                    db_path=args.db_path,
                )
                adaptive_round_report_indices[0] = {
                    report["report_index"]
                    for report in extracted
                    if isinstance(report, dict)
                    and isinstance(report.get("report_index"), int)
                    and not isinstance(report.get("report_index"), bool)
                }
                return extracted

            def verify_adaptive_reports(claim, report_results):
                nonlocal adaptive_verifier, adaptive_verification_proxy
                if adaptive_verifier is None:
                    adaptive_verifier, adaptive_verification_proxy = (
                        setup_verification_agents(args.model_name, "RAWFC")
                    )
                evidence_items = collect_evidence_items({
                    "claim": claim,
                    "reports": report_results,
                })
                verification_output = verify_evidence_items(
                    claim,
                    item["event_id"],
                    evidence_items,
                    adaptive_verifier,
                    adaptive_verification_proxy,
                    "RAWFC",
                )

                # The verifier sees the full evidence history so it can detect
                # cross-round contradictions. Persist only evidence extracted
                # in this adaptive round because the database resolves evidence
                # records within the requested run and adaptive_round.
                current_report_indices = adaptive_round_report_indices[0]
                current_evidence_items = [
                    evidence_item
                    for evidence_item in evidence_items
                    if evidence_item.get("report_index")
                    in current_report_indices
                ]
                current_evidence_indices = {
                    evidence_item["evidence_index"]
                    for evidence_item in current_evidence_items
                }
                current_assessments = [
                    assessment
                    for assessment in verification_output[
                        "evidence_assessments"
                    ]
                    if assessment.get("evidence_index")
                    in current_evidence_indices
                ]

                store_verification_stage(
                    run["run_id"],
                    current_evidence_items,
                    current_assessments,
                    verification_output["contradictions"],
                    verification_output["consistency_groups"],
                    verification_output["verification_summary"],
                    verification_output["verification_status"],
                    adaptive_round=adaptive_cycle[0],
                    db_path=args.db_path,
                )
                return verification_output

            def reassess_adaptive_item(
                updated_item,
                prior_responses,
                prior_synthesizer,
                adaptive_round,
            ):
                updated_run = run_fact_checking_rounds(
                    updated_item,
                    user_proxy,
                    {
                        "P": fact_checker_p,
                        "M": fact_checker_m,
                        "N": fact_checker_n,
                    },
                    synthesizer,
                    "RAWFC",
                    summary_prompt,
                    prior_agent_responses=prior_responses,
                    prior_synthesizer_analysis=prior_synthesizer,
                    adaptive_round=adaptive_round,
                )
                updated_finalizer = finalize_prediction(
                    updated_item,
                    updated_run,
                    user_proxy,
                    finalizer,
                    "RAWFC",
                )
                return {
                    "agent_responses": updated_run["latest_responses"],
                    "prediction": updated_finalizer["prediction"],
                    "finalizer_response": updated_finalizer,
                    "synthesizer_analysis": updated_run[
                        "synthesizer_analysis"
                    ],
                    "round_history": updated_run["round_history"],
                }

            def score_adaptive_item(
                updated_item,
                updated_responses,
                updated_prediction,
            ):
                return compute_reliability_assessment(
                    updated_responses,
                    updated_item.get("evidence_assessments"),
                    contradictions=updated_item.get("contradictions"),
                    verification_status=updated_item.get(
                        "verification_status"
                    ),
                    verification_summary=updated_item.get(
                        "verification_summary"
                    ),
                    final_prediction=updated_prediction,
                    claim_id=updated_item.get("event_id"),
                    weights=scoring_weights,
                    thresholds=scoring_thresholds,
                    calibration_temperatures=calibration_temperatures,
                    weight_status=weight_status,
                    threshold_status=threshold_status,
                )

            try:
                adaptive_run = run_adaptive_verification(
                    adaptive_item,
                    raw_claim["reports"],
                    reliability_assessment,
                    {
                        "extract_reports": extract_adaptive_reports,
                        "verify_reports": verify_adaptive_reports,
                        "reassess": reassess_adaptive_item,
                        "score": score_adaptive_item,
                    },
                    max_rounds=args.max_adaptive_rounds,
                    additional_reports_per_round=args.adaptive_top_k,
                    reliability_target=scoring_thresholds.get(
                        "high_at_or_above", 0.75
                    ),
                    low_reliability_threshold=(
                        args.adaptive_reliability_threshold
                    ),
                )
            except Exception as exc:
                fail_claim(run["run_id"], item, exc)
                i += 1
                continue
            final_adaptive_item = adaptive_run["item"]
            adaptive_summary = final_adaptive_item.get(
                "adaptive_verification",
                {
                    "enabled": True,
                    "original_prediction": prediction,
                    "final_prediction": final_adaptive_item.get(
                        "prediction", prediction
                    ),
                    "original_reliability_assessment": reliability_assessment,
                    "final_reliability_assessment": adaptive_run[
                        "reliability_assessment"
                    ],
                    "score_change": None,
                    "adaptive_rounds": adaptive_run["adaptive_rounds"],
                    "new_reports_retrieved": 0,
                    "new_evidence_found": False,
                    "unresolved_contradictions": bool(
                        final_adaptive_item.get("contradictions")
                    ),
                    "stopped": adaptive_run["stopped"],
                    "stop_reason": adaptive_run["stop_reason"],
                    "history": adaptive_run["history"],
                },
            )
            results_data.update({
                "prediction": final_adaptive_item.get(
                    "prediction", prediction
                ),
                "finalizer_response": final_adaptive_item.get(
                    "finalizer_response", finalizer_response
                ),
                "justification": final_adaptive_item.get(
                    "finalizer_response", finalizer_response
                ).get("reasoning", justification),
                "agent_responses": final_adaptive_item.get(
                    "agent_responses", latest_responses
                ),
                "round_history": final_adaptive_item.get(
                    "round_history", prediction_run["round_history"]
                ),
                "synthesizer_analysis": final_adaptive_item.get(
                    "synthesizer_analysis", synthesizer_analysis
                ),
                "reliability_assessment": adaptive_run[
                    "reliability_assessment"
                ],
                "verified_evidence": final_adaptive_item.get(
                    "verified_evidence", item.get("verified_evidence", [])
                ),
                "evidence_assessments": final_adaptive_item.get(
                    "evidence_assessments", item.get("evidence_assessments", [])
                ),
                "contradictions": final_adaptive_item.get(
                    "contradictions", item.get("contradictions", [])
                ),
                "consistency_groups": final_adaptive_item.get(
                    "consistency_groups", item.get("consistency_groups", [])
                ),
                "verification_summary": final_adaptive_item.get(
                    "verification_summary", item.get("verification_summary")
                ),
                "verification_status": final_adaptive_item.get(
                    "verification_status", item.get("verification_status")
                ),
                "adaptive_verification": adaptive_summary,
            })

        try:
            store_prediction_stage(
                run["run_id"],
                {
                    **results_data,
                    "initial_reliability_assessment": (
                        initial_reliability_assessment
                    ),
                    "initial_finalizer_response": initial_finalizer_response,
                },
                complete=True,
                db_path=args.db_path,
                output_payload=results_data,
            )
            save_data_to_json(results_data, output_file)
        except Exception as exc:
            fail_claim(run["run_id"], item, exc)
            i += 1
            continue

        completed_claims += 1
        _ACTIVE_DATABASE_RUN_ID = None
        _CURRENT_PREDICTION_EVENT_ID = None
        i += 1

        print(

            f"\n{i}/{len(data)} "
            f"claim(s) evaluated."

        )

    # ========================================================
    # FINISHED
    # ========================================================

    print("\n" + "=" * 60)

    print("Prediction execution finished.")
    print(f"Total claims: {len(data)}")
    print(f"Completed: {completed_claims}")
    print(f"Resumed: {resumed_claims}")
    print(f"Failed: {failed_claims}")
    print(f"Retried claims: {len(_RETRIED_PREDICTION_CLAIMS)}")

    print("=" * 60)


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

def main():
    try:
        _run_prediction_pipeline()
    except Exception as exc:
        if _ACTIVE_DATABASE_RUN_ID is not None:
            update_run_status(
                _ACTIVE_DATABASE_RUN_ID,
                "failed",
                db_path=_ACTIVE_DATABASE_PATH,
                error_summary=f"{type(exc).__name__}: {exc}",
            )
        raise


if __name__ == "__main__":

    main()