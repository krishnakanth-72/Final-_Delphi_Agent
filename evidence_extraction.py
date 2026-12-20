import os
import argparse
import json
import sys
from pathlib import Path

from autogen import AssistantAgent, UserProxyAgent
from PromptH import PromptHandler
from config import ModelConfig
from report_ranking import select_reports
from database import (
    DEFAULT_DATABASE_PATH,
    get_extraction_results_for_run,
    get_or_resume_claim_run,
    initialize_database,
    record_failed_claim,
    record_failed_report,
    store_extraction_stage,
    update_run_status,
    validate_experiment_id,
)


FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]

if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

# Keep the project root absolute so CLI defaults work from any working directory.
DEFAULT_TOP_K_REPORTS = 10
MAX_RESPONSE_ATTEMPTS = 3


class InvalidExtractionResponse(ValueError):
    def __init__(self, message, attempts):
        super().__init__(message)
        self.attempts = attempts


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


def load_data(data_dir, dataset, task):
    data_dir = Path(data_dir) / dataset / task
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    data_list = []
    json_files = sorted(data_dir.glob("*.json"))
    if not json_files:
        raise ValueError(f"No claim JSON files found in {data_dir}")

    for file_path in json_files:
        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict):
            raise ValueError(f"Claim data must be a JSON object: {file_path}")

        for field in ("event_id", "claim", "label"):
            if not isinstance(data.get(field), str) or not data[field].strip():
                raise ValueError(
                    f"Missing or invalid {field!r} in claim file: {file_path}"
                )

        if not isinstance(data.get("reports"), list):
            raise ValueError(
                f"Missing or invalid 'reports' list in claim file: {file_path}"
            )

        for report_index, report in enumerate(data["reports"], start=1):
            if not isinstance(report, dict):
                raise ValueError(
                    f"Report {report_index} must be a JSON object: {file_path}"
                )
            if not isinstance(report.get("content"), str):
                raise ValueError(
                    f"Report {report_index} is missing string content: {file_path}"
                )

        data_list.append(data)

    return data_list


def save_data_to_json(data, output_file):
    output_file.parent.mkdir(parents=True, exist_ok=True)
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

    print(f"Saved: {output_file}")


def setup_agents(model_name, dataset):
    handler = PromptHandler()

    model_config = ModelConfig()
    llm_config = model_config.get_config(model_name)

    if dataset == "RAWFC":
        evi_ext_sys_message = handler.handle_prompt(
            "Evidence_Extraction_en"
        )
        name = "Evidence Extractor"
    else:
        evi_ext_sys_message = handler.handle_prompt(
            "Evidence_Extraction_ch"
        )
        name = "证据提取器"

    evidence_extractor = AssistantAgent(
        name=name,
        system_message=evi_ext_sys_message,
        llm_config=llm_config,
        human_input_mode="NEVER",
        is_termination_msg=lambda msg:
            "TERMINATE" in msg.get("content", "")
    )

    user_proxy = UserProxyAgent(
        "user_proxy",
        code_execution_config=False,
        human_input_mode="NEVER"
    )

    return evidence_extractor, user_proxy


def extract_values(json_string):
    json_object = extract_outermost_json(json_string)
    if json_object is None:
        raise ValueError("Evidence extraction response contains no JSON object.")
    try:
        data = json.loads(json_object)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Evidence extraction response is not valid JSON: {exc.msg}"
        ) from exc

    if not isinstance(data, dict):
        raise ValueError("Evidence extraction response must be a JSON object.")
    if "have_evidence" not in data or "evidence" not in data:
        raise ValueError(
            "Evidence extraction response must include "
            "'have_evidence' and 'evidence'."
        )

    have_evidence = data["have_evidence"]
    if isinstance(have_evidence, bool):
        have_evidence = str(have_evidence).lower()
    elif isinstance(have_evidence, str):
        have_evidence = have_evidence.strip().lower()
    else:
        raise ValueError("'have_evidence' must be true or false.")
    if have_evidence not in {"true", "false"}:
        raise ValueError("'have_evidence' must be true or false.")

    evidence = data["evidence"]
    if isinstance(evidence, str):
        if have_evidence == "true" and not evidence.strip():
            raise ValueError("Evidence was marked true but is empty.")
        has_extracted_text = bool(evidence.strip())
    elif isinstance(evidence, list):
        if any(
            not isinstance(item, str) or not item.strip()
            for item in evidence
        ):
            raise ValueError("'evidence' must contain only non-empty strings.")
        if have_evidence == "true" and not evidence:
            raise ValueError(
                "Evidence was marked true but the evidence list is empty."
            )
        has_extracted_text = bool(evidence)
    else:
        raise ValueError("'evidence' must be a string or a list of strings.")

    if have_evidence == "false" and has_extracted_text:
        raise ValueError(
            "Evidence was marked false but non-empty evidence was returned."
        )

    return have_evidence, evidence


def build_report_result(
    report,
    report_number,
    have_evidence,
    evidence,
    relevance_score=None,
    duplicate_report_indices=None,
    duplicate_reports=None,
):
    if not isinstance(report, dict):
        raise ValueError("Report must be a JSON object.")
    if (
        not isinstance(report_number, int)
        or isinstance(report_number, bool)
        or report_number <= 0
    ):
        raise ValueError("Report index must be a positive integer.")
    if not isinstance(report.get("content"), str):
        raise ValueError("Report content must be a string.")
    if have_evidence not in {"true", "false"}:
        raise ValueError("have_evidence must be the string 'true' or 'false'.")

    report_result = {
        key: value
        for key, value in report.items()
        if key not in {"content", "tokenized"}
    }
    report_result.update({
        "report_index": report_number,
        "report": report["content"],
        "have_evidence": have_evidence,
        "evidence": evidence,
    })
    if relevance_score is not None:
        report_result["relevance_score"] = relevance_score
    if duplicate_report_indices:
        report_result["duplicate_report_indices"] = duplicate_report_indices
    if duplicate_reports:
        report_result["duplicate_reports"] = duplicate_reports
    return report_result


def extract_selected_report(
    selected_report,
    claim,
    evidence_extractor,
    user_proxy,
    dataset,
    retry_callback=None,
):
    """Extract evidence from one previously selected report."""
    if not isinstance(selected_report, dict):
        raise ValueError("Selected report must be an object.")
    report = selected_report.get("report")
    report_index = selected_report.get("report_index")
    if not isinstance(report, dict) or not isinstance(report.get("content"), str):
        raise ValueError("Selected report must contain string report content.")
    if (
        not isinstance(report_index, int)
        or isinstance(report_index, bool)
        or report_index <= 0
    ):
        raise ValueError("Selected report index must be a positive integer.")
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("Claim must be a non-empty string.")
    if dataset not in {"GuardEval", "RAWFC"}:
        raise ValueError(f"Unsupported dataset: {dataset!r}")

    content = report["content"]
    if not content.strip():
        have_evidence, evidence = "false", ""
    else:
        if dataset == "GuardEval":
            message = (
                "请识别并提取新闻报道中与主张相关的证据。\n\n"
                "主张:\n"
                f"{claim}\n\n"
                "新闻报道:\n"
                f"{content}\n\n"
                "请仅返回包含以下两个字段的有效JSON对象，不要添加Markdown或"
                "其他文字。have_evidence必须是布尔值true/false或字符串"
                "\"true\"/\"false\"；evidence必须是非空字符串或非空字符串数组。"
                "若没有证据，have_evidence为false且evidence为空字符串或空数组。"
                "若have_evidence为true，evidence必须包含非空文本：\n"
                '{"have_evidence": "true", "evidence": "相关证据"}'
            )
        else:
            message = (
                "Please identify and extract evidence from "
                "the report that is relevant to the claim.\n\n"
                f"Claim:\n{claim}\n\n"
                f"News Report:\n{content}\n\n"
                "Return only a JSON object with exactly these two fields. "
                "have_evidence must be the boolean true/false or the string "
                "\"true\"/\"false\". evidence must be a non-empty string or "
                "a list of non-empty strings when have_evidence is true. "
                "When have_evidence is false, evidence must be an empty "
                "string or empty list. Do not include Markdown or other text.\n"
                '{"have_evidence": "true", "evidence": "relevant evidence"}'
            )
        validation_error = None
        for attempt in range(1, MAX_RESPONSE_ATTEMPTS + 1):
            attempt_message = message
            if validation_error is not None:
                attempt_message += (
                    "\n\nYour previous response failed validation: "
                    f"{validation_error}\nReturn a corrected response that "
                    "satisfies every required field and value."
                )
            try:
                response = user_proxy.initiate_chat(
                    recipient=evidence_extractor,
                    clear_history=True,
                    message=attempt_message,
                    cache=None,
                    summary_method="last_msg",
                    max_turns=1,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Evidence extraction request failed for report "
                    f"{report_index} on attempt {attempt}."
                ) from exc
            try:
                have_evidence, evidence = extract_values(
                    getattr(response, "summary", None)
                )
                break
            except ValueError as exc:
                validation_error = str(exc)
                if attempt == MAX_RESPONSE_ATTEMPTS:
                    raise InvalidExtractionResponse(
                        f"Invalid extraction response for report "
                        f"{report_index} after {attempt} attempts: {exc}",
                        attempts=attempt,
                    ) from exc
                if retry_callback is not None:
                    retry_callback()

    return build_report_result(
        report,
        report_index,
        have_evidence,
        evidence,
        relevance_score=selected_report.get("relevance_score"),
        duplicate_report_indices=selected_report.get(
            "duplicate_report_indices"
        ),
        duplicate_reports=selected_report.get("duplicate_reports"),
    )


def main():

    parser = argparse.ArgumentParser(
        description="Evidence extraction using AutoGen."
    )

    parser.add_argument(
        "--model_name",
        type=str,
        default="qwen-3.8-27b",
        help="Name of the model to load"
    )

    parser.add_argument(
        "--data_dir",
        type=str,
        default=ROOT / "dataset",
        help="Directory containing the datasets"
    )

    parser.add_argument(
        "--task",
        type=str,
        choices=["train", "val", "test"],
        default="test",
        help="Task type to load"
    )

    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["GuardEval", "RAWFC"],
        help="Name of the dataset to load"
    )

    parser.add_argument(
        "--start_index",
        type=int,
        default=0,
        help="Zero-based index of the first claim to process"
    )

    parser.add_argument(
        "--max_claims",
        type=int,
        default=50,
        help="Maximum number of consecutive claims to process"
    )

    parser.add_argument(
        "--top_k",
        type=int,
        default=DEFAULT_TOP_K_REPORTS,
        help="Maximum number of reports to select per claim"
    )

    parser.add_argument(
        "--selection_strategy",
        choices=("first", "bm25", "relevance"),
        default="first",
        help=(
            "Select the first reports in original order (default), "
            "or rank by BM25 relevance"
        )
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=ROOT / "results" / "evidence_extraction",
        help="Directory to save results"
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
        help=(
            "Optional isolated experiment name; creates a distinct run and "
            "output subdirectory"
        ),
    )

    args = parser.parse_args()

    if args.start_index < 0:
        parser.error("--start_index must be zero or greater")

    if args.max_claims <= 0:
        parser.error("--max_claims must be greater than zero")

    if args.top_k <= 0:
        parser.error("--top_k must be greater than zero")

    ModelConfig.prompt_for_api_key("Stage 1 - evidence extraction")

    data = load_data(
        args.data_dir,
        args.dataset,
        args.task
    )

    end_index = args.start_index + args.max_claims
    data = data[args.start_index:end_index]

    if not data:
        parser.error(
            f"No claims found in range "
            f"{args.start_index}:{end_index}"
        )

    print(
        f"Loaded {len(data)} claims "
        f"(indexes {args.start_index} to "
        f"{args.start_index + len(data) - 1})."
    )

    initialize_database(args.db_path)

    # Agents are initialized only when there is a non-empty report to process.
    evidence_extractor = None
    user_proxy = None

    output_root = Path(args.output_dir)
    if args.experiment_id:
        output_root /= args.experiment_id
    output_dir = output_root / args.dataset / args.task
    summary = {
        "completed": 0,
        "resumed": 0,
        "failed": 0,
        "retried": 0,
    }

    def restore_report(selected_report, checkpoint):
        report_index = selected_report["report_index"]
        source = selected_report["report"]
        if checkpoint["report_content"] != source["content"]:
            raise ValueError(
                f"Saved report {report_index} differs from the current dataset."
            )
        payload = checkpoint.get("report_payload")
        if isinstance(payload, dict):
            if (
                payload.get("report_index") != report_index
                or payload.get("report") != source["content"]
            ):
                raise ValueError(
                    f"Saved report payload {report_index} does not match the "
                    "current dataset."
                )
            return payload
        evidence = [
            record["evidence_text"]
            for record in checkpoint["evidence_records"]
        ]
        if checkpoint["extraction_status"] == "success" and not evidence:
            raise ValueError(
                f"Saved successful extraction for report {report_index} "
                "has no evidence records."
            )
        have_evidence = (
            "true"
            if evidence or checkpoint["extraction_status"] == "success"
            else "false"
        )
        evidence_value = (
            evidence[0]
            if len(evidence) == 1
            else evidence if evidence else ""
        )
        return build_report_result(
            source,
            report_index,
            have_evidence,
            evidence_value,
            relevance_score=selected_report.get("relevance_score"),
            duplicate_report_indices=selected_report.get(
                "duplicate_report_indices"
            ),
            duplicate_reports=selected_report.get("duplicate_reports"),
        )

    for item_number, item in enumerate(data, start=1):
        print(
            f"\nProcessing claim {item_number}/{len(data)}: "
            f"{item['event_id']}"
        )
        report_path = output_dir / (
            item["event_id"].replace(".json", "") + ".json"
        )
        prior_json = None
        if report_path.is_file():
            try:
                prior_json = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                prior_json = None
        configuration = {
            "model_name": args.model_name,
            "selection_strategy": args.selection_strategy,
            "top_k": args.top_k,
        }
        if args.experiment_id:
            configuration["experiment_id"] = args.experiment_id

        run = None
        retried_this_claim = False
        try:
            run = get_or_resume_claim_run(
                item["event_id"],
                item["claim"],
                item["label"],
                args.dataset,
                args.task,
                configuration=configuration,
                preferred_run_id=(
                    prior_json.get("run_id")
                    if isinstance(prior_json, dict)
                    and isinstance(prior_json.get("run_id"), str)
                    else None
                ),
                allow_new_run=args.experiment_id is not None,
                db_path=args.db_path,
            )
            if run["resumed"]:
                summary["resumed"] += 1
            if run["run_status"] in {"created", "failed"}:
                update_run_status(run["run_id"], "running", db_path=args.db_path)

            selected_reports = select_reports(
                item["reports"],
                item["claim"],
                top_k=args.top_k,
                strategy=args.selection_strategy,
            )
            checkpoints = {
                row["original_report_index"]: row
                for row in get_extraction_results_for_run(
                    run["run_id"], args.db_path
                )
            }
            if isinstance(prior_json, dict) and (
                prior_json.get("run_id") == run["run_id"]
                and isinstance(prior_json.get("reports"), list)
            ):
                for prior_report in prior_json["reports"]:
                    report_index = prior_report.get("report_index")
                    if isinstance(report_index, int):
                        checkpoints.setdefault(
                            report_index,
                            {
                                "report_content": prior_report.get("report"),
                                "report_payload": prior_report,
                                "evidence_records": [],
                                "extraction_status": (
                                    "success"
                                    if prior_report.get("have_evidence")
                                    == "true"
                                    else "no_evidence"
                                ),
                            },
                        )

            report_results = {}
            missing_reports = []
            for selected_report in selected_reports:
                report_index = selected_report["report_index"]
                checkpoint = checkpoints.get(report_index)
                if checkpoint is None:
                    missing_reports.append(selected_report)
                else:
                    report_results[report_index] = restore_report(
                        selected_report, checkpoint
                    )

            has_missing_text = any(
                selected["report"]["content"].strip()
                for selected in missing_reports
            )
            if has_missing_text and (
                evidence_extractor is None or user_proxy is None
            ):
                evidence_extractor, user_proxy = setup_agents(
                    args.model_name, args.dataset
                )

            failed_reports = []
            retry_state = {"retried": False}
            for selected_report in missing_reports:
                report_index = selected_report["report_index"]
                print(f"  Report {report_index}")
                try:
                    report_result = extract_selected_report(
                        selected_report,
                        item["claim"],
                        evidence_extractor,
                        user_proxy,
                        args.dataset,
                        retry_callback=lambda: retry_state.update(
                            {"retried": True}
                        ),
                    )
                    store_extraction_stage(
                        run["run_id"],
                        [report_result],
                        selection_strategy=args.selection_strategy,
                        complete=False,
                        db_path=args.db_path,
                    )
                    report_results[report_index] = report_result
                except Exception as exc:
                    attempt_count = getattr(exc, "attempts", 1)
                    record_failed_report(
                        run["run_id"],
                        report_index,
                        attempt_count,
                        type(exc).__name__,
                        str(exc),
                        db_path=args.db_path,
                    )
                    failed_reports.append(
                        f"report {report_index}: {type(exc).__name__}: {exc}"
                    )
                    print(f"  Failed {failed_reports[-1]}")

            if retry_state["retried"]:
                retried_this_claim = True
            if failed_reports:
                error_summary = "; ".join(failed_reports)
                record_failed_claim(
                    run["run_id"],
                    "evidence_extraction",
                    "ReportExtractionFailure",
                    error_summary,
                    db_path=args.db_path,
                )
                update_run_status(
                    run["run_id"],
                    "failed",
                    db_path=args.db_path,
                    error_summary=error_summary,
                )
                summary["failed"] += 1
                continue

            ordered_results = [
                report_results[selected["report_index"]]
                for selected in selected_reports
            ]
            store_extraction_stage(
                run["run_id"],
                ordered_results,
                selection_strategy=args.selection_strategy,
                complete=True,
                db_path=args.db_path,
            )
            results_data = {
                "event_id": item["event_id"],
                "claim": item["claim"],
                "label": item["label"],
                "run_id": run["run_id"],
                "dataset_name": args.dataset,
                "dataset_split": args.task,
                "selection_strategy": args.selection_strategy,
                "reports": ordered_results,
            }
            if report_path.is_file():
                try:
                    existing = json.loads(
                        report_path.read_text(encoding="utf-8")
                    )
                except (OSError, json.JSONDecodeError):
                    existing = None
                if (
                    isinstance(existing, dict)
                    and existing.get("run_id") not in {None, run["run_id"]}
                ):
                    raise ValueError(
                        f"Refusing to overwrite {report_path} from another run. "
                        "Use a new --experiment_id."
                    )
            save_data_to_json(results_data, report_path)
            summary["completed"] += 1
        except Exception as exc:
            if run is not None:
                record_failed_claim(
                    run["run_id"],
                    "evidence_extraction",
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
            print(f"  Claim failed: {type(exc).__name__}: {exc}")
        finally:
            if retried_this_claim:
                summary["retried"] += 1

    print(
        "\nEvidence extraction summary: "
        f"completed={summary['completed']}, resumed={summary['resumed']}, "
        f"failed={summary['failed']}, retried={summary['retried']}"
    )
    return summary


if __name__ == "__main__":
    result = main()
    if result["failed"]:
        sys.exit(1)