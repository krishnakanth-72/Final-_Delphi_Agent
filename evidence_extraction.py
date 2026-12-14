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
    initialize_database,
    register_claim_and_run,
    store_extraction_stage,
    update_run_status,
)


FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]

if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

# Keep the project root absolute so CLI defaults work from any working directory.
DEFAULT_TOP_K_REPORTS = 5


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

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=4)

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
                "请仅返回有效JSON对象，格式如下：\n"
                '{"have_evidence": "true_or_false", '
                '"evidence": "相关证据"}'
            )
        else:
            message = (
                "Please identify and extract evidence from "
                "the report that is relevant to the claim.\n\n"
                f"Claim:\n{claim}\n\n"
                f"News Report:\n{content}\n\n"
                "Return ONLY a valid JSON object in exactly "
                "this format:\n"
                '{"have_evidence": "<true_or_false>", '
                '"evidence": "<relevant_evidence>"}'
            )
        try:
            response = user_proxy.initiate_chat(
                recipient=evidence_extractor,
                clear_history=True,
                message=message,
                cache=None,
                summary_method="last_msg",
                max_turns=1,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Evidence extraction request failed for report {report_index}."
            ) from exc
        try:
            have_evidence, evidence = extract_values(
                getattr(response, "summary", None)
            )
        except ValueError as exc:
            raise ValueError(
                f"Invalid extraction response for report {report_index}: {exc}"
            ) from exc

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
        default="claude-opus-4.8",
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

    args = parser.parse_args()

    if args.start_index < 0:
        parser.error("--start_index must be zero or greater")

    if args.max_claims <= 0:
        parser.error("--max_claims must be greater than zero")

    if args.top_k <= 0:
        parser.error("--top_k must be greater than zero")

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

    output_dir = (
        Path(args.output_dir)
        / args.dataset
        / args.task
    )

    for item_number, item in enumerate(data, start=1):

        print(
            f"\nProcessing claim "
            f"{item_number}/{len(data)}: "
            f"{item['event_id']}"
        )

        run = register_claim_and_run(
            item["event_id"],
            item["claim"],
            item["label"],
            args.dataset,
            args.task,
            configuration={
                "model_name": args.model_name,
                "selection_strategy": args.selection_strategy,
                "top_k": args.top_k,
            },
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
            "reports": [],
        }

        try:
            selected_reports = select_reports(
                item["reports"],
                item["claim"],
                top_k=args.top_k,
                strategy=args.selection_strategy,
            )

            print(
                f"  Selected {len(selected_reports)} "
                f"of {len(item['reports'])} reports "
                f"using {args.selection_strategy} selection"
            )

            for selected_report in selected_reports:
                report_index = selected_report.get("report_index")
                report = selected_report.get("report")
                if not isinstance(report, dict):
                    raise ValueError(
                        f"Selected report {report_index!r} is malformed."
                    )

                print(
                    f"  Report {report_index} "
                    f"(relevance={selected_report.get('relevance_score')})"
                )

                report_content = report.get("content")
                if not isinstance(report_content, str):
                    raise ValueError(
                        f"Selected report {report_index!r} has invalid content."
                    )

                if report_content.strip():
                    if evidence_extractor is None or user_proxy is None:
                        evidence_extractor, user_proxy = setup_agents(
                            args.model_name,
                            args.dataset,
                        )

                results_data["reports"].append(
                    extract_selected_report(
                        selected_report,
                        item["claim"],
                        evidence_extractor,
                        user_proxy,
                        args.dataset,
                    )
                )

            store_extraction_stage(
                run["run_id"],
                results_data["reports"],
                selection_strategy=args.selection_strategy,
                db_path=args.db_path,
            )
            json_name = results_data["event_id"].replace(".json", "")
            save_data_to_json(results_data, output_dir / f"{json_name}.json")
        except Exception as exc:
            update_run_status(
                run["run_id"],
                "failed",
                db_path=args.db_path,
                error_summary=f"{type(exc).__name__}: {exc}",
            )
            raise

    print("\nEvidence extraction completed.")


if __name__ == "__main__":
    main()