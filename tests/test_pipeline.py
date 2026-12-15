import json
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
import sys
from unittest.mock import Mock, patch

# Tests target the project root even when unittest is launched from the
# duplicate nested project directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import evaluation
import database
import evidence_extraction
import evidence_verifier
import get_predition
import confidence_scoring
import adaptive_verification
from PromptH import PromptHandler
from config import ModelConfig
from report_ranking import (
    evaluate_annotated_selection,
    rank_reports,
    select_reports,
)


class ModelConfigTests(unittest.TestCase):
    def test_cerebras_models_use_configured_endpoint_and_key(self):
        with patch.dict(
            "os.environ", {"CEREBRAS_API_KEY": "test-key"}, clear=True
        ):
            model_config = ModelConfig()
            for model_name in (
                "qwen-3.8-27b",
                "gpt-oss-120b",
                "inkling-2-small",
            ):
                with self.subTest(model_name=model_name):
                    config = model_config.get_config(model_name)
                    self.assertEqual(
                        config["base_url"], "https://api.cerebras.ai/v1"
                    )
                    self.assertEqual(config["model"], model_name)
                    self.assertEqual(config["api_key"], "test-key")

    def test_missing_cerebras_key_fails_clearly(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(ValueError, "CEREBRAS_API_KEY"):
                ModelConfig().get_config("qwen-3.8-27b")


class PromptTests(unittest.TestCase):
    def test_all_registered_prompts_load(self):
        handler = PromptHandler()

        self.assertEqual(set(handler.prompts), set(handler.PROMPT_NAMES))
        for prompt_name in handler.PROMPT_NAMES:
            with self.subTest(prompt_name=prompt_name):
                self.assertTrue(handler.handle_prompt(prompt_name).strip())

    def test_invalid_and_missing_prompts_raise_clear_errors(self):
        handler = PromptHandler()
        with self.assertRaisesRegex(ValueError, "Invalid prompt name"):
            handler.handle_prompt("Not_A_Registered_Prompt")

        with tempfile.TemporaryDirectory() as directory:
            handler.prompt_directory = directory
            with self.assertRaisesRegex(FileNotFoundError, "Required prompt"):
                handler.load_prompt("missing")

    def test_verifier_agent_uses_requested_prompt(self):
        handler = PromptHandler()
        for dataset, prompt_name in (
            ("RAWFC", "Evidence_Verifier_en"),
            ("GuardEval", "Evidence_Verifier_ch"),
        ):
            with self.subTest(dataset=dataset):
                with (
                    patch("evidence_verifier.ModelConfig") as model_config,
                    patch(
                        "evidence_verifier.AssistantAgent"
                    ) as assistant_agent,
                    patch("evidence_verifier.UserProxyAgent"),
                ):
                    model_config.return_value.get_config.return_value = {}
                    evidence_verifier.setup_agents("test-model", dataset)

                self.assertEqual(
                    assistant_agent.call_args.kwargs["system_message"],
                    handler.handle_prompt(prompt_name),
                )


class EvidenceExtractionTests(unittest.TestCase):
    def test_valid_json_and_expected_types(self):
        self.assertEqual(
            evidence_extraction.extract_values(
                '```json\n{"have_evidence": true, "evidence": "A source."}\n```'
            ),
            ("true", "A source."),
        )
        self.assertEqual(
            evidence_extraction.extract_values(
                '{"have_evidence": false, "evidence": ""}'
            ),
            ("false", ""),
        )

    def test_invalid_extraction_responses_raise(self):
        invalid_responses = (
            "",
            '{"have_evidence": true,',
            '{"have_evidence": true}',
            '{"have_evidence": 1, "evidence": "text"}',
            '{"have_evidence": true, "evidence": []}',
            "[]",
        )
        for response in invalid_responses:
            with self.subTest(response=response):
                with self.assertRaises(ValueError):
                    evidence_extraction.extract_values(response)

    def test_report_metadata_and_five_report_limit_are_preserved(self):
        report = {
            "link": "https://example.test/article",
            "domain": "example.test",
            "report_id": "report-1",
            "content": "Report text",
            "tokenized": [{"sent": "Report text"}],
        }

        result = evidence_extraction.build_report_result(
            report, 1, "true", "A relevant sentence."
        )

        self.assertEqual(result["link"], report["link"])
        self.assertEqual(result["domain"], report["domain"])
        self.assertEqual(result["report_id"], report["report_id"])
        self.assertEqual(result["report"], report["content"])
        self.assertNotIn("tokenized", result)

    def test_raw_claim_loading_validates_report_structure(self):
        with tempfile.TemporaryDirectory() as directory:
            task_dir = Path(directory) / "RAWFC" / "test"
            task_dir.mkdir(parents=True)
            claim = {
                "event_id": "claim-1",
                "claim": "Claim text",
                "label": "half",
                "reports": [{"link": "https://example.test", "content": "Text"}],
            }
            (task_dir / "claim-1.json").write_text(
                json.dumps(claim), encoding="utf-8"
            )

            loaded = evidence_extraction.load_data(directory, "RAWFC", "test")

        self.assertEqual(loaded, [claim])

    def test_pipeline_response_failure_does_not_fabricate_evidence(self):
        with self.assertRaisesRegex(ValueError, "no JSON object"):
            evidence_extraction.extract_values("")

    def test_extraction_retries_invalid_responses_with_validation_feedback(self):
        class FakeProxy:
            def __init__(self):
                self.messages = []
                self.responses = [
                    "not JSON",
                    '{"have_evidence": false, "evidence": "contradiction"}',
                    '{"have_evidence": true, "evidence": "Useful evidence."}',
                ]

            def initiate_chat(self, **kwargs):
                self.messages.append(kwargs["message"])
                return SimpleNamespace(summary=self.responses.pop(0))

        proxy = FakeProxy()
        retry_count = []
        result = evidence_extraction.extract_selected_report(
            {
                "report_index": 1,
                "report": {"content": "Report text."},
            },
            "Claim text",
            object(),
            proxy,
            "RAWFC",
            retry_callback=lambda: retry_count.append(True),
        )

        self.assertEqual(len(proxy.messages), 3)
        self.assertEqual(len(retry_count), 2)
        self.assertIn("failed validation", proxy.messages[1])
        self.assertIn("failed validation", proxy.messages[2])
        self.assertEqual(result["evidence"], "Useful evidence.")

    def test_extraction_stops_after_three_invalid_responses(self):
        class FakeProxy:
            def __init__(self):
                self.calls = 0

            def initiate_chat(self, **kwargs):
                self.calls += 1
                return SimpleNamespace(summary="still not JSON")

        proxy = FakeProxy()
        with self.assertRaises(
            evidence_extraction.InvalidExtractionResponse
        ) as raised:
            evidence_extraction.extract_selected_report(
                {
                    "report_index": 1,
                    "report": {"content": "Report text."},
                },
                "Claim text",
                object(),
                proxy,
                "RAWFC",
            )
        self.assertEqual(raised.exception.attempts, 3)
        self.assertEqual(proxy.calls, 3)

    def test_interrupted_extraction_resumes_checkpoints_and_continues_claims(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_dir = root / "dataset" / "RAWFC" / "test"
            input_dir.mkdir(parents=True)
            claims = [
                {
                    "event_id": "claim-a",
                    "claim": "Claim A",
                    "label": "half",
                    "reports": [
                        {"content": f"REPORT-{index} content"}
                        for index in range(1, 4)
                    ],
                },
                {
                    "event_id": "claim-b",
                    "claim": "Claim B",
                    "label": "true",
                    "reports": [{"content": "REPORT-B content"}],
                },
            ]
            for claim in claims:
                (input_dir / f"{claim['event_id']}.json").write_text(
                    json.dumps(claim), encoding="utf-8"
                )

            output_dir = root / "results"
            db_path = root / "history.sqlite"
            arguments = [
                "evidence_extraction.py",
                "--dataset",
                "RAWFC",
                "--data_dir",
                str(root / "dataset"),
                "--max_claims",
                "2",
                "--output_dir",
                str(output_dir),
                "--db_path",
                str(db_path),
            ]

            class FakeProxy:
                def __init__(self, fail_report_two=False):
                    self.fail_report_two = fail_report_two
                    self.messages = []

                def initiate_chat(self, **kwargs):
                    message = kwargs["message"]
                    self.messages.append(message)
                    if self.fail_report_two and "REPORT-2 content" in message:
                        return SimpleNamespace(summary="not JSON")
                    evidence = (
                        "Evidence from REPORT-B."
                        if "REPORT-B content" in message
                        else "Evidence from the report."
                    )
                    return SimpleNamespace(
                        summary=json.dumps({
                            "have_evidence": "true",
                            "evidence": evidence,
                        })
                    )

            class FakeAgent:
                pass

            first_proxy = FakeProxy(fail_report_two=True)
            with (
                patch.object(sys, "argv", arguments),
                patch(
                    "evidence_extraction.setup_agents",
                    return_value=(FakeAgent(), first_proxy),
                ),
                redirect_stdout(io.StringIO()),
            ):
                first_summary = evidence_extraction.main()

            self.assertEqual(first_summary["completed"], 1)
            self.assertEqual(first_summary["failed"], 1)
            self.assertEqual(first_summary["retried"], 1)
            self.assertEqual(
                sum("REPORT-2 content" in message for message in first_proxy.messages),
                3,
            )
            with database.database_connection(db_path) as connection:
                failure_counts = (
                    connection.execute(
                        "SELECT COUNT(*) FROM failed_reports"
                    ).fetchone()[0],
                    connection.execute(
                        "SELECT COUNT(*) FROM failed_claims"
                    ).fetchone()[0],
                )
            self.assertEqual(failure_counts, (1, 1))

            claim_record = database.get_claim(
                "claim-a",
                db_path,
                dataset_name="RAWFC",
                dataset_split="test",
            )
            prior_run_id = database.get_verification_runs(
                claim_record["claim_id"], db_path
            )[0]["run_id"]
            resume_proxy = FakeProxy()
            with (
                patch.object(sys, "argv", arguments),
                patch(
                    "evidence_extraction.setup_agents",
                    return_value=(FakeAgent(), resume_proxy),
                ),
                redirect_stdout(io.StringIO()),
            ):
                resumed_summary = evidence_extraction.main()

            self.assertEqual(resumed_summary["resumed"], 2)
            self.assertEqual(resumed_summary["completed"], 2)
            self.assertEqual(resumed_summary["failed"], 0)
            self.assertEqual(len(resume_proxy.messages), 1)
            resumed_output = json.loads(
                (
                    output_dir / "RAWFC" / "test" / "claim-a.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(resumed_output["run_id"], prior_run_id)
            self.assertEqual(len(resumed_output["reports"]), 3)

            (output_dir / "RAWFC" / "test" / "claim-a.json").unlink()
            (output_dir / "RAWFC" / "test" / "claim-b.json").unlink()
            with (
                patch.object(sys, "argv", arguments),
                patch(
                    "evidence_extraction.setup_agents",
                    side_effect=AssertionError("Resume must not call the LLM."),
                ),
                redirect_stdout(io.StringIO()),
            ):
                restored_summary = evidence_extraction.main()
            self.assertEqual(restored_summary["resumed"], 2)
            self.assertEqual(restored_summary["failed"], 0)
            self.assertTrue(
                (output_dir / "RAWFC" / "test" / "claim-a.json").is_file()
            )
            self.assertTrue(
                (output_dir / "RAWFC" / "test" / "claim-b.json").is_file()
            )

    def test_json_extractor_handles_braces_inside_string_values(self):
        response = (
            'prefix {"have_evidence": true, '
            '"evidence": "A literal } and { in text."} suffix'
        )
        self.assertEqual(
            evidence_extraction.extract_values(response),
            ("true", "A literal } and { in text."),
        )

    def test_relevance_ranking_orders_claim_related_reports(self):
        reports = [
            {"content": "A story about unrelated gardening and flowers."},
            {
                "content": (
                    "The election results show the candidate won the "
                    "presidential election."
                )
            },
            {"content": "More unrelated gardening information."},
        ]

        ranked = rank_reports(
            reports, "Who won the presidential election?"
        )

        self.assertEqual(ranked[0]["report_index"], 2)
        self.assertGreater(
            ranked[0]["relevance_score"],
            ranked[1]["relevance_score"],
        )
        self.assertEqual(
            select_reports(reports, "presidential election", top_k=2)[0][
                "report_index"
            ],
            1,
        )

    def test_default_selects_first_reports_and_bm25_is_explicit(self):
        reports = [
            {
                "link": f"https://source.test/{index}",
                "domain": "source.test",
                "report_id": f"report-{index}",
                "content": (
                    "Unrelated gardening and flowers."
                    if index == 1
                    else f"Election results candidate won election {index}."
                ),
            }
            for index in range(1, 7)
        ]

        default_selection = select_reports(
            reports, "Who won the election?"
        )
        self.assertEqual(
            [report["report_index"] for report in default_selection],
            [1, 2, 3, 4, 5],
        )
        self.assertIs(default_selection[0]["report"], reports[0])
        self.assertEqual(default_selection[0]["duplicate_reports"], [])

        with patch(
            "report_ranking.rank_reports", wraps=rank_reports
        ) as ranking:
            bm25_selection = select_reports(
                reports, "Who won the election?", top_k=2, strategy="bm25"
            )

        ranking.assert_called_once_with(reports, "Who won the election?")
        self.assertEqual(len(bm25_selection), 2)
        self.assertEqual(bm25_selection[0]["report_index"], 2)
        self.assertEqual(
            bm25_selection[0]["report"]["link"],
            reports[bm25_selection[0]["report_index"] - 1]["link"],
        )
        self.assertEqual(
            bm25_selection[0]["report"]["domain"], "source.test"
        )
        self.assertEqual(
            bm25_selection[0]["report"]["report_id"],
            f"report-{bm25_selection[0]['report_index']}",
        )

    def test_extraction_cli_defaults_to_first_and_accepts_bm25(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_dir = root / "RAWFC" / "test"
            dataset_dir.mkdir(parents=True)
            claim = {
                "event_id": "claim-1",
                "claim": "Claim text",
                "label": "half",
                "reports": [
                    {
                        "link": f"https://source.test/{index}",
                        "domain": "source.test",
                        "report_id": f"report-{index}",
                        "content": "",
                    }
                    for index in range(1, 7)
                ],
            }
            (dataset_dir / "claim-1.json").write_text(
                json.dumps(claim), encoding="utf-8"
            )
            args = [
                "evidence_extraction.py",
                "--dataset",
                "RAWFC",
                "--data_dir",
                str(root),
                "--output_dir",
                str(root / "output"),
                "--db_path",
                str(root / "history.sqlite"),
            ]

            with (
                patch.object(sys, "argv", args),
                patch(
                    "evidence_extraction.setup_agents",
                    return_value=(object(), object()),
                ),
                patch(
                    "evidence_extraction.select_reports",
                    wraps=select_reports,
                ) as selection,
                redirect_stdout(io.StringIO()),
            ):
                evidence_extraction.main()

            self.assertEqual(
                selection.call_args.kwargs["strategy"], "first"
            )
            default_output = json.loads(
                (
                    root / "output" / "RAWFC" / "test" / "claim-1.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(
                [report["report_index"] for report in default_output["reports"]],
                [1, 2, 3, 4, 5],
            )
            self.assertEqual(default_output["reports"][0]["report_id"], "report-1")

            bm25_args = args + [
                "--selection_strategy",
                "bm25",
                "--top_k",
                "10",
                "--experiment_id",
                "bm25",
            ]
            with (
                patch.object(sys, "argv", bm25_args),
                patch(
                    "evidence_extraction.setup_agents",
                    return_value=(object(), object()),
                ),
                patch(
                    "evidence_extraction.select_reports",
                    wraps=select_reports,
                ) as selection,
                redirect_stdout(io.StringIO()),
            ):
                evidence_extraction.main()

            self.assertEqual(
                selection.call_args.kwargs["strategy"], "bm25"
            )
            self.assertEqual(selection.call_args.kwargs["top_k"], 10)
            bm25_output = json.loads(
                (
                    root
                    / "output"
                    / "bm25"
                    / "RAWFC"
                    / "test"
                    / "claim-1.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(len(bm25_output["reports"]), 6)
            self.assertTrue(
                all(report["report_id"] for report in bm25_output["reports"])
            )
            claim_record = database.get_claim(
                "claim-1",
                root / "history.sqlite",
                dataset_name="RAWFC",
                dataset_split="test",
            )
            runs = database.get_verification_runs(
                claim_record["claim_id"], root / "history.sqlite"
            )
            self.assertEqual(len(runs), 2)
            self.assertNotEqual(runs[0]["run_id"], runs[1]["run_id"])

    def test_top_k_fewer_empty_and_original_order_selection(self):
        reports = [
            {"content": ""},
            {"content": "Short report on the claim."},
        ]

        self.assertEqual(len(select_reports(reports, "claim", top_k=5)), 2)
        self.assertEqual(
            [row["report_index"] for row in select_reports(
                reports, "claim", top_k=1, strategy="first"
            )],
            [1],
        )
        self.assertEqual(len(select_reports([], "claim", top_k=5)), 0)
        self.assertEqual(rank_reports([], "claim"), [])
        self.assertEqual(
            evidence_extraction.DEFAULT_TOP_K_REPORTS,
            5,
        )
        with self.assertRaises(ValueError):
            select_reports(reports, "claim", top_k=0)
        with self.assertRaises(ValueError):
            select_reports(reports, "claim", strategy="random")

    def test_same_publisher_does_not_make_distinct_reports_duplicates(self):
        reports = [
            {
                "domain": "same.publisher.test",
                "link": "https://same.publisher.test/a",
                "content": "The city council approved a housing project.",
            },
            {
                "domain": "same.publisher.test",
                "link": "https://same.publisher.test/b",
                "content": "The national election results were certified.",
            },
        ]

        selected = select_reports(
            reports, "city council housing project election", strategy="bm25"
        )

        self.assertEqual(len(selected), 2)
        self.assertTrue(
            all(not report["duplicate_report_indices"] for report in selected)
        )

    def test_duplicate_reports_are_collapsed_with_source_indices(self):
        article = (
            "The city council approved a new housing project after a public "
            "meeting attended by local residents and community leaders. "
        ) * 5
        reports = [
            {"link": "https://source.test/1", "content": article},
            {"link": "https://source.test/2", "content": article},
            {
                "link": "https://source.test/3",
                "content": (
                    article[:-9] + "officials."
                ),
            },
        ]

        ranked = rank_reports(reports, "city council housing project")

        self.assertEqual([row["report_index"] for row in ranked], [1])
        self.assertEqual(
            ranked[0]["duplicate_report_indices"],
            [2, 3],
        )
        self.assertEqual(
            [report["report_index"] for report in ranked[0]["duplicate_reports"]],
            [2, 3],
        )
        self.assertEqual(
            ranked[0]["duplicate_reports"][0]["link"],
            "https://source.test/2",
        )
        self.assertEqual(ranked[0]["report"]["link"], reports[0]["link"])
        first_selected = select_reports(
            reports,
            "city council housing project",
            top_k=3,
            strategy="first",
        )
        self.assertEqual(len(first_selected), 3)
        self.assertEqual(
            first_selected[0]["duplicate_report_indices"],
            [2, 3],
        )
        self.assertEqual(
            first_selected[1]["duplicate_report_indices"],
            [1, 3],
        )
        self.assertEqual(first_selected[0]["report_index"], 1)

    def test_rawfc_annotations_support_offline_selection_comparison(self):
        source_file = (
            Path(__file__).resolve().parents[1]
            / "dataset"
            / "RAWFC"
            / "test"
            / "60584.json"
        )
        claim = json.loads(source_file.read_text(encoding="utf-8"))
        results = evaluate_annotated_selection([claim], top_k=5)

        self.assertEqual(results["first"]["claims"], 1)
        self.assertGreaterEqual(
            results["first"]["precision_at_k"],
            0.0,
        )
        self.assertLessEqual(
            results["relevance"]["recall_at_k"],
            1.0,
        )


class EvidenceVerificationTests(unittest.TestCase):
    def make_response(
        self,
        assessments,
        contradictions=None,
        consistency_groups=None,
        claim="Claim text",
    ):
        return json.dumps({
            "claim": claim,
            "assessments": assessments,
            "contradictions": contradictions or [],
            "consistency_groups": consistency_groups or [],
        })

    def test_evidence_items_are_classified_with_separate_relevance_and_scope(self):
        source_reports = [
            {"report_index": 3, "domain": "support.test", "link": "https://support.test"},
            {"report_index": 8, "report_id": "refute-id", "domain": "refute.test"},
            {},
            {},
            {},
        ]
        texts = [
            "The launch happened in March 2024.",
            "The launch was postponed until 2025.",
            "The company develops technology products.",
            "The company plans to announce an update soon.",
            "A different company launched a product in 2024.",
        ]
        item = {
            "claim": "Claim text",
            "reports": [
                {"evidence": [text], **source}
                for text, source in zip(texts, source_reports)
            ],
        }
        evidence_items = evidence_verifier.collect_evidence_items(item)
        assessments = [
            {
                "evidence_index": 1,
                "relevance": "RELEVANT",
                "classification": "SUPPORTS",
                "scope": "PARTIAL",
                "explanation": "It states that the launch happened in 2024.",
            },
            {
                "evidence_index": 2,
                "relevance": "RELEVANT",
                "classification": "REFUTES",
                "scope": "FULL",
                "explanation": "It states that the launch was postponed to 2025.",
            },
            {
                "evidence_index": 3,
                "relevance": "RELEVANT",
                "classification": "NEUTRAL",
                "scope": "UNCLEAR",
                "explanation": "It describes products but not the launch date.",
            },
            {
                "evidence_index": 4,
                "relevance": "UNCERTAIN",
                "classification": "INSUFFICIENT",
                "scope": "UNCLEAR",
                "explanation": "It gives no launch date.",
            },
            {
                "evidence_index": 5,
                "relevance": "IRRELEVANT",
                "classification": "INSUFFICIENT",
                "scope": "UNCLEAR",
                "explanation": "It refers to a different company.",
            },
        ]
        contradictions = [{
            "evidence_indices": [1, 2],
            "explanation": "The launch timing statements conflict.",
        }]

        parsed, conflicts, groups = evidence_verifier.parse_verification_response(
            self.make_response(assessments, contradictions),
            "Claim text",
            evidence_items,
        )

        self.assertEqual(
            [assessment["classification"] for assessment in parsed],
            ["SUPPORTS", "REFUTES", "NEUTRAL", "INSUFFICIENT", "INSUFFICIENT"],
        )
        self.assertEqual(
            [assessment["relevance"] for assessment in parsed],
            ["RELEVANT", "RELEVANT", "RELEVANT", "UNCERTAIN", "IRRELEVANT"],
        )
        self.assertEqual(parsed[0]["scope"], "PARTIAL")
        self.assertEqual(parsed[0]["evidence_text"], texts[0])
        self.assertEqual(parsed[0]["source_domain"], "support.test")
        self.assertEqual(parsed[0]["source_link"], "https://support.test")
        self.assertEqual(parsed[1]["report_id"], "refute-id")
        self.assertNotIn("report_index", parsed[2])
        self.assertEqual(conflicts[0]["report_indices"], [3, 8])
        self.assertEqual(conflicts[0]["sources"][1]["report_id"], "refute-id")
        self.assertEqual(groups, [])

        summary = evidence_verifier.build_verification_summary(
            parsed, conflicts, groups
        )
        self.assertNotIn("prediction", summary)
        self.assertEqual(summary["supporting_evidence_items"], 1)
        self.assertEqual(summary["refuting_evidence_items"], 1)
        self.assertEqual(summary["neutral_evidence_items"], 1)
        self.assertEqual(summary["insufficient_evidence_items"], 2)
        self.assertEqual(summary["irrelevant_evidence_items"], 1)
        self.assertEqual(summary["overall_status"], "completed")

    def test_multiple_consistent_support_or_refute_items_are_not_conflicts(self):
        evidence_items = [
            {"evidence_index": 1, "evidence_text": "The claim is true."},
            {"evidence_index": 2, "evidence_text": "The claim is also true."},
            {"evidence_index": 3, "evidence_text": "The claim is false."},
            {"evidence_index": 4, "evidence_text": "The claim is also false."},
            {"evidence_index": 5, "evidence_text": "No details are given."},
        ]
        assessments = [
            {
                "evidence_index": 1,
                "relevance": "RELEVANT",
                "classification": "SUPPORTS",
                "scope": "FULL",
                "explanation": "It states the claim is true.",
            },
            {
                "evidence_index": 2,
                "relevance": "RELEVANT",
                "classification": "SUPPORTS",
                "scope": "FULL",
                "explanation": "It also states the claim is true.",
            },
            {
                "evidence_index": 3,
                "relevance": "RELEVANT",
                "classification": "REFUTES",
                "scope": "FULL",
                "explanation": "It states that the claim is false.",
            },
            {
                "evidence_index": 4,
                "relevance": "RELEVANT",
                "classification": "REFUTES",
                "scope": "FULL",
                "explanation": "It also states that the claim is false.",
            },
            {
                "evidence_index": 5,
                "relevance": "UNCERTAIN",
                "classification": "INSUFFICIENT",
                "scope": "UNCLEAR",
                "explanation": "It gives no relevant details.",
            },
        ]
        corroboration = [{
            "relationship": "CORROBORATES",
            "evidence_indices": [1, 2],
            "explanation": "Both items support the same claim component.",
        }]
        parsed, conflicts, groups = evidence_verifier.parse_verification_response(
            self.make_response(
                assessments,
                consistency_groups=corroboration,
            ),
            "Claim text",
            evidence_items,
        )

        self.assertEqual(len(parsed), 5)
        self.assertEqual(conflicts, [])
        self.assertEqual(groups[0]["relationship"], "CORROBORATES")
        self.assertEqual(groups[0]["evidence_indices"], [1, 2])

    def test_partial_agreement_between_reports_is_explicitly_grouped(self):
        evidence_items = [
            {"evidence_index": 1, "evidence_text": "The announcement occurred."},
            {"evidence_index": 2, "evidence_text": "The announcement was in March."},
        ]
        assessments = [
            {
                "evidence_index": index,
                "relevance": "RELEVANT",
                "classification": "SUPPORTS",
                "scope": "PARTIAL",
                "explanation": "It supports one aspect of the claim.",
            }
            for index in (1, 2)
        ]
        group = [{
            "relationship": "SUPPORTS_DIFFERENT_PARTS",
            "evidence_indices": [1, 2],
            "explanation": "The items address different parts of the claim.",
        }]
        _, _, groups = evidence_verifier.parse_verification_response(
            self.make_response(
                assessments,
                consistency_groups=group,
            ),
            "Claim text",
            evidence_items,
        )
        self.assertEqual(
            groups[0]["relationship"],
            "SUPPORTS_DIFFERENT_PARTS",
        )

    def test_duplicate_consistency_groups_merge_explanations(self):
        evidence_items = [
            {"evidence_index": 1, "evidence_text": "Source one."},
            {"evidence_index": 2, "evidence_text": "Source two."},
        ]
        assessments = [
            {
                "evidence_index": index,
                "relevance": "RELEVANT",
                "classification": "SUPPORTS",
                "scope": "FULL",
                "explanation": f"Assessment {index}.",
            }
            for index in (1, 2)
        ]
        groups = [
            {
                "relationship": "CORROBORATES",
                "evidence_indices": [1, 2],
                "explanation": "Both sources confirm the date.",
            },
            {
                "relationship": "CORROBORATES",
                "evidence_indices": [2, 1],
                "explanation": "Both sources confirm the location.",
            },
        ]

        _, _, parsed_groups = evidence_verifier.parse_verification_response(
            self.make_response(
                assessments,
                consistency_groups=groups,
            ),
            "Claim text",
            evidence_items,
        )

        self.assertEqual(len(parsed_groups), 1)
        self.assertEqual(parsed_groups[0]["evidence_indices"], [1, 2])
        self.assertIn("confirm the date", parsed_groups[0]["explanation"])
        self.assertIn("confirm the location", parsed_groups[0]["explanation"])

    def test_invalid_contradiction_retries_with_validation_feedback(self):
        evidence_items = [
            {
                "evidence_index": index,
                "evidence_text": f"Source {index}.",
                "report_index": index,
                "evidence_ordinal": 1,
                "evidence_key": f"{index}:1",
            }
            for index in (1, 2)
        ]
        assessments = [
            {
                "evidence_index": index,
                "relevance": "RELEVANT",
                "classification": "SUPPORTS",
                "scope": "FULL",
                "explanation": "The source supports the claim.",
            }
            for index in (1, 2)
        ]
        invalid = self.make_response(
            assessments,
            contradictions=[{
                "evidence_indices": [1, 2],
                "explanation": "These conflict.",
            }],
        )
        valid = self.make_response(assessments)

        class FakeProxy:
            def __init__(self):
                self.messages = []
                self.responses = [invalid, valid]

            def initiate_chat(self, **kwargs):
                self.messages.append(kwargs["message"])
                return SimpleNamespace(summary=self.responses.pop(0))

        proxy = FakeProxy()
        retry_count = []
        result = evidence_verifier.verify_evidence_items(
            "Claim text",
            "event-1",
            evidence_items,
            object(),
            proxy,
            "RAWFC",
            retry_callback=lambda: retry_count.append(True),
        )
        self.assertEqual(result["verification_attempts"], 2)
        self.assertEqual(len(retry_count), 1)
        self.assertIn("failed validation", proxy.messages[1])
        self.assertIn("opposing", proxy.messages[1])

    def test_verification_retries_malformed_json_at_most_three_times(self):
        evidence_items = [{
            "evidence_index": 1,
            "evidence_text": "Source text.",
            "report_index": 1,
            "evidence_ordinal": 1,
            "evidence_key": "1:1",
        }]

        class FakeProxy:
            def __init__(self):
                self.messages = []

            def initiate_chat(self, **kwargs):
                self.messages.append(kwargs["message"])
                return SimpleNamespace(summary="{")

        proxy = FakeProxy()
        retry_count = []
        with self.assertRaises(
            evidence_verifier.InvalidVerificationResponse
        ) as raised:
            evidence_verifier.verify_evidence_items(
                "Claim text",
                "event-1",
                evidence_items,
                object(),
                proxy,
                "RAWFC",
                retry_callback=lambda: retry_count.append(True),
            )
        self.assertEqual(raised.exception.attempts, 3)
        self.assertEqual(len(proxy.messages), 3)
        self.assertEqual(len(retry_count), 2)
        self.assertIn("failed validation", proxy.messages[1])

    def test_structured_response_rejects_malformed_incomplete_and_invalid_data(self):
        evidence_items = [
            {
                "evidence_index": 1,
                "evidence_text": "Text",
                "report_index": 2,
            }
        ]
        valid_assessment = {
            "evidence_index": 1,
            "relevance": "RELEVANT",
            "classification": "SUPPORTS",
            "scope": "FULL",
            "explanation": "The evidence states the claim.",
        }
        invalid_responses = (
            "",
            "{",
            json.dumps({
                "claim": "Claim text",
                "assessments": [],
                "contradictions": [],
            }),
            self.make_response([{
                **valid_assessment,
                "classification": "TRUE",
            }]),
            self.make_response([{
                **valid_assessment,
                "relevance": "MAYBE",
            }]),
            self.make_response([{
                **valid_assessment,
                "relevance": "IRRELEVANT",
            }]),
            self.make_response([{
                **valid_assessment,
                "scope": "COMPLETE",
            }]),
            self.make_response([]),
            self.make_response([{
                **valid_assessment,
                "evidence_index": 99,
            }]),
            self.make_response([valid_assessment, valid_assessment]),
            self.make_response(
                [valid_assessment],
                [{"evidence_indices": [1, 2], "explanation": "Conflict."}],
            ),
            self.make_response(
                [valid_assessment],
                consistency_groups=[{
                    "relationship": "SUPPORTS_DIFFERENT_PARTS",
                    "evidence_indices": [1, 1],
                    "explanation": "Invalid duplicate index.",
                }],
            ),
        )
        for response in invalid_responses:
            with self.subTest(response=response):
                with self.assertRaises(ValueError):
                    evidence_verifier.parse_verification_response(
                        response, "Claim text", evidence_items
                    )

        with self.assertRaisesRegex(ValueError, "does not match"):
            evidence_verifier.parse_verification_response(
                self.make_response([valid_assessment], claim="Different claim"),
                "Claim text",
                evidence_items,
            )

    def test_empty_evidence_and_missing_provenance_are_handled_without_invention(self):
        item = {
            "claim": "Claim text",
            "reports": [
                {"evidence": ""},
                {"evidence": []},
                {"evidence": "Useful text"},
            ],
        }
        evidence_items = evidence_verifier.collect_evidence_items(item)
        self.assertEqual(
            evidence_items,
            [{
                "evidence_index": 1,
                "evidence_text": "Useful text",
                "evidence_ordinal": 1,
            }],
        )
        message, evidence_json = evidence_verifier.create_meta_message(
            item, "RAWFC", evidence_items
        )
        self.assertIn("Useful text", message)
        self.assertEqual(json.loads(evidence_json), evidence_items)

        empty_items = evidence_verifier.collect_evidence_items({
            "claim": "Claim text",
            "reports": [{"evidence": ""}],
        })
        self.assertEqual(empty_items, [])
        empty_summary = evidence_verifier.build_verification_summary([], [])
        self.assertEqual(empty_summary["overall_status"], "no_evidence")
        self.assertEqual(empty_summary["supporting_evidence_items"], 0)

    def test_verifier_prompt_requires_evidence_only_structured_assessments(self):
        prompt = PromptHandler().handle_prompt("Evidence_Verifier_en")
        self.assertIn("Do not use prior knowledge", prompt)
        self.assertIn("SUPPORTS", prompt)
        self.assertIn("REFUTES", prompt)
        self.assertIn("NEUTRAL", prompt)
        self.assertIn("INSUFFICIENT", prompt)
        self.assertIn("contradictions", prompt)
        self.assertIn("consistency_groups", prompt)

    def test_empty_evidence_skips_api_but_api_failure_is_not_saved_as_insufficient(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_dir = root / "input" / "RAWFC" / "test"
            input_dir.mkdir(parents=True)
            output_dir = root / "output"
            empty_claim = {
                "event_id": "empty-claim",
                "claim": "Claim text",
                "label": "half",
                "reports": [{"evidence": ""}],
            }
            (input_dir / "empty-claim.json").write_text(
                json.dumps(empty_claim), encoding="utf-8"
            )
            arguments = [
                "evidence_verifier.py",
                "--dataset",
                "RAWFC",
                "--data_dir",
                str(root / "input"),
                "--output_dir",
                str(output_dir),
                "--db_path",
                str(root / "history.sqlite"),
            ]
            with (
                patch.object(sys, "argv", arguments),
                patch("evidence_verifier.setup_agents") as setup_agents,
                redirect_stdout(io.StringIO()),
            ):
                evidence_verifier.main()
            setup_agents.assert_not_called()
            empty_output = json.loads(
                (
                    output_dir / "RAWFC" / "test" / "empty-claim.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(empty_output["verified_evidence"], [])
            self.assertEqual(
                empty_output["verification_summary"]["overall_status"],
                "no_evidence",
            )
            (output_dir / "RAWFC" / "test" / "empty-claim.json").unlink()
            with (
                patch.object(sys, "argv", arguments),
                patch(
                    "evidence_verifier.setup_agents",
                    side_effect=AssertionError(
                        "A saved no-evidence result must be reused."
                    ),
                ),
                redirect_stdout(io.StringIO()),
            ):
                resumed_summary = evidence_verifier.main()
            self.assertEqual(resumed_summary["resumed"], 1)
            self.assertTrue(
                (output_dir / "RAWFC" / "test" / "empty-claim.json").is_file()
            )

            failing_claim = {
                **empty_claim,
                "event_id": "api-failure",
                "reports": [{"report_index": 4, "evidence": "Actual text."}],
            }
            (input_dir / "api-failure.json").write_text(
                json.dumps(failing_claim), encoding="utf-8"
            )

            class FailingProxy:
                def initiate_chat(self, **kwargs):
                    if "recipient" not in kwargs:
                        raise AssertionError("Missing verifier agent.")
                    raise OSError("provider unavailable")

            with (
                patch.object(sys, "argv", arguments),
                patch(
                    "evidence_verifier.setup_agents",
                    return_value=(object(), FailingProxy()),
                ),
                redirect_stdout(io.StringIO()),
            ):
                failure_summary = evidence_verifier.main()
            self.assertEqual(failure_summary["failed"], 1)
            self.assertEqual(failure_summary["completed"], 1)
            self.assertFalse(
                (output_dir / "RAWFC" / "test" / "api-failure.json").exists()
            )
            with database.database_connection(root / "history.sqlite") as db:
                failure_count = db.execute(
                    """
                    SELECT COUNT(*)
                    FROM failed_claims AS f
                    JOIN verification_runs AS r ON r.run_id = f.run_id
                    JOIN claims AS c ON c.claim_id = r.claim_id
                    WHERE c.source_event_id = 'api-failure'
                      AND f.stage = 'evidence_verification'
                    """
                ).fetchone()[0]
            self.assertEqual(failure_count, 1)

    def test_completed_verification_restores_missing_output_without_api_call(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_dir = root / "input" / "RAWFC" / "test"
            input_dir.mkdir(parents=True)
            output_dir = root / "output"
            source = {
                "event_id": "verified-claim",
                "claim": "Claim text",
                "label": "half",
                "reports": [{
                    "report_index": 3,
                    "report": "Original report.",
                    "domain": "source.test",
                    "link": "https://source.test/article",
                    "evidence": "Verified source sentence.",
                }],
            }
            input_file = input_dir / "verified-claim.json"
            input_file.write_text(json.dumps(source), encoding="utf-8")
            arguments = [
                "evidence_verifier.py",
                "--dataset",
                "RAWFC",
                "--data_dir",
                str(root / "input"),
                "--output_dir",
                str(output_dir),
                "--db_path",
                str(root / "history.sqlite"),
            ]

            class FakeProxy:
                def initiate_chat(self, **kwargs):
                    return SimpleNamespace(
                        summary=json.dumps({
                            "claim": "Claim text",
                            "assessments": [{
                                "evidence_index": 1,
                                "relevance": "RELEVANT",
                                "classification": "SUPPORTS",
                                "scope": "FULL",
                                "explanation": "The source states the claim.",
                            }],
                            "contradictions": [],
                            "consistency_groups": [],
                        })
                    )

            with (
                patch.object(sys, "argv", arguments),
                patch(
                    "evidence_verifier.setup_agents",
                    return_value=(object(), FakeProxy()),
                ) as setup_agents,
                redirect_stdout(io.StringIO()),
            ):
                initial_summary = evidence_verifier.main()
            setup_agents.assert_called_once()
            self.assertEqual(initial_summary["completed"], 1)
            output_file = (
                output_dir / "RAWFC" / "test" / "verified-claim.json"
            )
            run_id = json.loads(
                output_file.read_text(encoding="utf-8")
            )["run_id"]
            database.update_run_status(
                run_id,
                "failed",
                db_path=root / "history.sqlite",
                error_summary="Simulated interruption after DB checkpoint.",
            )
            output_file.unlink()

            with (
                patch.object(sys, "argv", arguments),
                patch(
                    "evidence_verifier.setup_agents",
                    side_effect=AssertionError(
                        "A saved verification must not call the LLM again."
                    ),
                ),
                redirect_stdout(io.StringIO()),
            ):
                resumed_summary = evidence_verifier.main()
            restored = json.loads(output_file.read_text(encoding="utf-8"))
            self.assertEqual(resumed_summary["resumed"], 1)
            self.assertEqual(resumed_summary["completed"], 1)
            self.assertEqual(
                restored["evidence_assessments"][0]["evidence_key"],
                "3:1",
            )
            self.assertEqual(
                restored["evidence_assessments"][0]["explanation"],
                "The source states the claim.",
            )
            self.assertEqual(
                database.get_run_status(run_id, root / "history.sqlite"),
                "verification_complete",
            )

    def test_valid_response_requires_matching_claim_and_string_list(self):
        response = (
            'The result: {"claim": "Claim text", '
            '"evidence": ["Verified source."]}'
        )
        self.assertEqual(
            evidence_verifier.extract_values(response, "Claim text"),
            ["Verified source."],
        )

    def test_malformed_missing_unexpected_and_empty_responses_raise(self):
        invalid_responses = (
            "",
            '{"claim": "Claim text",',
            '{"claim": "Claim text"}',
            '{"claim": "Claim text", "evidence": "not a list"}',
            '{"claim": "Claim text", "evidence": [null]}',
            "[]",
        )
        for response in invalid_responses:
            with self.subTest(response=response):
                with self.assertRaises(ValueError):
                    evidence_verifier.extract_values(response, "Claim text")

        with self.assertRaisesRegex(ValueError, "does not match"):
            evidence_verifier.extract_values(
                '{"claim": "Different claim", "evidence": ["Source"]}',
                "Claim text",
            )

    def test_extracted_evidence_is_passed_to_verifier(self):
        item = {
            "claim": "Claim text",
            "reports": [
                {"evidence": "Potential evidence."},
                {"evidence": []},
            ],
        }
        message, evidence_text = evidence_verifier.create_meta_message(
            item, "RAWFC"
        )
        self.assertIn("Claim text", message)
        self.assertIn("Potential evidence.", evidence_text)
        self.assertNotIn("No evidence provided", evidence_text)

    def test_duplicate_group_metadata_is_preserved_for_strength_scoring(self):
        item = {
            "claim": "Claim text",
            "reports": [{
                "report_index": 1,
                "duplicate_report_indices": [2],
                "evidence": "A verified sentence.",
            }],
        }
        evidence_items = evidence_verifier.collect_evidence_items(item)
        self.assertEqual(
            evidence_items[0]["duplicate_report_indices"],
            [2],
        )
        response = self.make_response([{
            "evidence_index": 1,
            "relevance": "RELEVANT",
            "classification": "SUPPORTS",
            "scope": "FULL",
            "explanation": "It directly supports the claim.",
        }])
        parsed, _, _ = evidence_verifier.parse_verification_response(
            response, "Claim text", evidence_items
        )
        self.assertEqual(parsed[0]["duplicate_report_indices"], [2])


class FactCheckingTests(unittest.TestCase):
    claim = "Claim text"
    fact_checker_responses = (
        '{"claim": "Claim text", "prediction": "True", '
        '"justification": "Supported."}',
        '{"claim": "Claim text", "prediction": "Half", '
        '"justification": "Some details are uncertain."}',
        '{"claim": "Claim text", "prediction": "False", '
        '"justification": "Contradicted."}',
    )

    def test_fact_checker_responses_are_validated(self):
        self.assertEqual(
            get_predition.extract_values(self.fact_checker_responses[1], self.claim),
            ("half-true", "Some details are uncertain."),
        )
        for response in (
            "",
            '{"claim": "Claim text", "prediction": "True"}',
            '{"claim": "Claim text", "prediction": "Unknown", '
            '"justification": "Text."}',
            '{"claim": "Other claim", "prediction": "True", '
            '"justification": "Text."}',
            "[]",
        ):
            with self.subTest(response=response):
                with self.assertRaises(ValueError):
                    get_predition.extract_values(response, self.claim)

    def test_synthesizer_response_is_validated_and_feedback_is_reused(self):
        response = (
            '{"feedback": "The disputed dates differ.", '
            '"suggestion": "Recheck the timeline.", "terminate": false}'
        )
        data = get_predition.parse_synthesizer_response(response)
        self.assertFalse(data["terminate"])

        reassessment, parsed = get_predition.create_reeval_message(
            "Claim and evidence",
            response,
            *self.fact_checker_responses,
        )
        self.assertEqual(parsed, data)
        self.assertIn(data["feedback"], reassessment)
        self.assertIn(data["suggestion"], reassessment)

        for invalid_response in (
            "",
            '{"feedback": "Text", "suggestion": "Text"}',
            '{"feedback": 1, "suggestion": "Text", "terminate": false}',
            '{"feedback": "Text", "suggestion": "Text", "terminate": "false"}',
        ):
            with self.subTest(response=invalid_response):
                with self.assertRaises(ValueError):
                    get_predition.parse_synthesizer_response(invalid_response)

    def test_structured_agent_responses_validate_roles_and_evidence_citations(self):
        catalog = [{
            "evidence_index": 1,
            "report_index": 4,
            "classification": "SUPPORTS",
            "evidence_text": "The supplied report supports the claim.",
        }]
        valid = {
            "agent": "P",
            "claim": self.claim,
            "prediction": "True",
            "class_probabilities": {
                "True": 0.8,
                "Half": 0.15,
                "False": 0.05,
            },
            "supporting_evidence": [{
                "evidence_index": 1,
                "report_index": 4,
                "reason": "It directly supports the claim.",
            }],
            "refuting_evidence": [],
            "reasoning": "The report directly supports the claim.",
            "limitations": [],
        }
        parsed = get_predition.parse_agent_response(
            json.dumps(valid), self.claim, catalog, "P"
        )
        self.assertEqual(parsed["supporting_evidence"][0]["report_index"], 4)

        invalid_responses = []
        wrong_role = dict(valid, agent="M")
        invalid_responses.append(wrong_role)
        fabricated_citation = dict(valid)
        fabricated_citation["supporting_evidence"] = [{
            "evidence_index": 99,
            "reason": "Not supplied.",
        }]
        invalid_responses.append(fabricated_citation)
        wrong_classification = dict(valid)
        wrong_classification["refuting_evidence"] = [{
            "evidence_index": 1,
            "reason": "Contradicts the claim.",
        }]
        invalid_responses.append(wrong_classification)
        invalid_probability_sum = dict(valid)
        invalid_probability_sum["class_probabilities"] = {
            "True": 0.8,
            "Half": 0.3,
            "False": 0.05,
        }
        invalid_responses.append(invalid_probability_sum)
        inconsistent_prediction = dict(valid, prediction="Half")
        invalid_responses.append(inconsistent_prediction)

        for response in invalid_responses:
            with self.subTest(response=response):
                with self.assertRaises(ValueError):
                    get_predition.parse_agent_response(
                        json.dumps(response), self.claim, catalog, "P"
                    )

    def test_mixed_evidence_reasoning_keeps_citations_classification_specific(self):
        catalog = [
            {
                "evidence_index": 1,
                "report_index": 2,
                "classification": "SUPPORTS",
            },
            {
                "evidence_index": 2,
                "report_index": 3,
                "classification": "REFUTES",
            },
        ]
        response = {
            "agent": "P",
            "claim": self.claim,
            "prediction": "Half",
            "supporting_evidence": [{
                "evidence_index": 1,
                "reason": "This source supports one detail.",
            }],
            "refuting_evidence": [{
                "evidence_index": 2,
                "reason": "This source contradicts another detail.",
            }],
            "reasoning": (
                "The evidence is mixed: one source supports the claim and "
                "another challenges it."
            ),
            "limitations": [
                "The reports address different parts of the claim."
            ],
        }

        parsed = get_predition.parse_agent_response(
            json.dumps(response), self.claim, catalog, "P"
        )

        self.assertIn("evidence is mixed", parsed["reasoning"])
        self.assertEqual(
            [reference["evidence_index"] for reference in parsed["supporting_evidence"]],
            [1],
        )
        self.assertEqual(
            [reference["evidence_index"] for reference in parsed["refuting_evidence"]],
            [2],
        )

    def test_prediction_validation_retries_with_specific_feedback_and_caps_at_three(self):
        catalog = [{
            "evidence_index": 3,
            "classification": "REFUTES",
        }]
        invalid = {
            "agent": "P",
            "claim": self.claim,
            "prediction": "True",
            "supporting_evidence": [{
                "evidence_index": 3,
                "reason": "It supports the claim.",
            }],
            "refuting_evidence": [],
            "reasoning": "The evidence supports the claim.",
            "limitations": [],
        }
        valid = {
            **invalid,
            "supporting_evidence": [],
            "refuting_evidence": [{
                "evidence_index": 3,
                "reason": "It contradicts the claim.",
            }],
        }

        class FakeProxy:
            def __init__(self, responses):
                self.responses = iter(responses)
                self.messages = []

            def initiate_chat(self, recipient, **kwargs):
                self.messages.append(kwargs["message"])
                response = next(self.responses)
                return SimpleNamespace(summary=json.dumps(response))

        proxy = FakeProxy([invalid, valid])
        parsed = get_predition.request_fact_checker(
            proxy,
            SimpleNamespace(name="Fact Checker P"),
            "P",
            "Initial prompt.",
            self.claim,
            catalog,
        )
        self.assertEqual(parsed["refuting_evidence"][0]["evidence_index"], 3)
        self.assertEqual(len(proxy.messages), 2)
        self.assertIn("Stage 2 classified it as REFUTES", proxy.messages[1])

        failing_proxy = FakeProxy([{}, {}, {}])
        with self.assertRaises(get_predition.InvalidPredictionResponse) as error:
            get_predition.request_fact_checker(
                failing_proxy,
                SimpleNamespace(name="Fact Checker P"),
                "P",
                "Initial prompt.",
                self.claim,
                catalog,
            )
        self.assertEqual(error.exception.attempts, 3)
        self.assertEqual(len(failing_proxy.messages), 3)
        self.assertIn("previous response failed validation", failing_proxy.messages[1])

    def test_selective_reassessment_stops_after_three_rounds(self):
        class FakeProxy:
            def __init__(self):
                self.fact_checker_calls = []
                self.synthesizer_calls = 0
                self.summary_methods = []

            def initiate_chat(self, recipient, **kwargs):
                self.summary_methods.append(kwargs.get("summary_method"))
                if recipient.name.startswith("Fact Checker"):
                    role = recipient.name[-1]
                    self.fact_checker_calls.append((role, kwargs["message"]))
                    response = {
                        "agent": role,
                        "claim": "Claim text",
                        "prediction": "Half",
                        "supporting_evidence": [],
                        "refuting_evidence": [],
                        "reasoning": f"Reasoning from {role}.",
                        "limitations": ["The report is incomplete."],
                    }
                else:
                    self.synthesizer_calls += 1
                    response = {
                        "feedback": "P should review the evidence coverage.",
                        "suggestion": "Recheck the source.",
                        "terminate": False,
                        "disagreement_exists": True,
                        "disagreement_types": ["COVERAGE"],
                        "agents_involved": ["P"],
                        "prediction_differences": [],
                        "relevant_evidence_indices": [1],
                        "explanation": "P may have missed relevant coverage.",
                        "reassessment_instructions": {
                            "P": "Recheck the source."
                        },
                    }
                return SimpleNamespace(summary=json.dumps(response))

        proxy = FakeProxy()
        agents = {
            role: SimpleNamespace(name=f"Fact Checker {role}")
            for role in ("P", "M", "N")
        }
        result = get_predition.run_fact_checking_rounds(
            {
                "claim": self.claim,
                "verified_evidence": ["Verified source text."],
            },
            proxy,
            agents,
            SimpleNamespace(name="Synthesizer"),
            "RAWFC",
            "Return structured agent JSON.",
        )

        self.assertEqual(proxy.synthesizer_calls, 3)
        self.assertTrue(proxy.summary_methods)
        self.assertTrue(
            all(method == "last_msg" for method in proxy.summary_methods)
        )
        self.assertEqual(
            [role for role, _ in proxy.fact_checker_calls],
            ["P", "M", "N", "P", "P"],
        )
        self.assertEqual(
            len([
                entry for entry in result["round_history"]
                if "synthesizer" in entry
            ]),
            3,
        )
        self.assertEqual(
            result["latest_responses"]["P"]["prediction"],
            result["initial_responses"]["P"]["prediction"],
        )

    def test_finalizer_and_full_mocked_claim_flow(self):
        evidence_response = (
            '{"have_evidence": true, "evidence": "A relevant report sentence."}'
        )
        have_evidence, evidence = evidence_extraction.extract_values(
            evidence_response
        )
        report = evidence_extraction.build_report_result(
            {
                "link": "https://example.test/report",
                "domain": "example.test",
                "content": "A relevant report sentence.",
            },
            1,
            have_evidence,
            evidence,
        )

        verified_evidence = evidence_verifier.extract_values(
            '{"claim": "Claim text", '
            '"evidence": ["A verified report sentence."]}',
            self.claim,
        )
        prediction_item = {
            "claim": self.claim,
            "verified_evidence": verified_evidence,
            "evidence_assessments": [{
                "evidence_index": 1,
                "report_index": 1,
                "source_link": "https://example.test/report",
                "evidence_text": "A verified report sentence.",
                "relevance": "RELEVANT",
                "classification": "SUPPORTS",
                "scope": "PARTIAL",
                "explanation": "It supports one part.",
            }],
            "verification_summary": {
                "supporting_evidence_items": 1,
                "overall_status": "completed",
            },
        }
        prediction_message = get_predition.create_meta_message(prediction_item)
        self.assertIn("A verified report sentence.", prediction_message)
        self.assertIn("Classification: SUPPORTS", prediction_message)
        self.assertIn("https://example.test/report", prediction_message)

        synthesizer_message = get_predition.create_synthesizer_message(
            self.claim, *self.fact_checker_responses
        )
        self.assertIn("Fact Checker 3", synthesizer_message)

        finalizer_message = get_predition.create_finalizer_message(
            self.claim, *self.fact_checker_responses
        )
        self.assertIn("Claim text", finalizer_message)
        prediction, justification = get_predition.extract_values(
            '{"claim": "Claim text", "prediction": "Half", '
            '"justification": "Partially supported."}',
            self.claim,
        )
        self.assertEqual(prediction, "half-true")
        self.assertEqual(justification, "Partially supported.")
        self.assertEqual(report["link"], "https://example.test/report")
        self.assertEqual(get_predition.MAX_PREDICTION_ROUNDS, 3)

    def test_agent_api_errors_are_not_silently_accepted(self):
        class FailingProxy:
            def initiate_chat(self, recipient):
                raise OSError(f"{recipient} offline")

        with self.assertRaisesRegex(RuntimeError, "Fact Checker P API"):
            get_predition.initiate_agent_chat(
                FailingProxy(), object(), "Fact Checker P"
            )

    def test_failed_claim_is_recorded_and_later_claim_continues(self):
        class FakeProxy:
            def initiate_chat(self, recipient, **kwargs):
                message = kwargs["message"]
                if (
                    recipient.name == "Fact Checker P"
                    and "bad claim" in message
                ):
                    return SimpleNamespace(summary="not valid JSON")
                if recipient.name.startswith("Fact Checker"):
                    role = recipient.name[-1]
                    response = {
                        "agent": role,
                        "claim": "good claim",
                        "prediction": "Half",
                        "supporting_evidence": [],
                        "refuting_evidence": [],
                        "reasoning": "The evidence is incomplete.",
                        "limitations": ["One source is insufficient."],
                    }
                elif recipient.name == "Synthesizer":
                    response = {
                        "feedback": "The fact checkers agree.",
                        "suggestion": "No reassessment is needed.",
                        "terminate": True,
                        "disagreement_exists": False,
                        "disagreement_types": [],
                        "agents_involved": [],
                        "prediction_differences": [],
                        "relevant_evidence_indices": [],
                        "explanation": "All agents reached the same conclusion.",
                        "reassessment_instructions": {},
                    }
                elif recipient.name == "Finalizer":
                    response = {
                        "agent": "Finalizer",
                        "claim": "good claim",
                        "prediction": "Half",
                        "supporting_evidence": [],
                        "refuting_evidence": [],
                        "reasoning": "The claim is only partly supported.",
                        "limitations": ["Evidence is incomplete."],
                    }
                else:
                    raise AssertionError(f"Unexpected agent: {recipient.name}")
                return SimpleNamespace(summary=json.dumps(response))

        class FakeAgent:
            def __init__(self, name):
                self.name = name

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_dir = root / "input" / "RAWFC" / "test"
            input_dir.mkdir(parents=True)
            for event_id, claim_text in (
                ("a-bad", "bad claim"),
                ("b-good", "good claim"),
            ):
                (input_dir / f"{event_id}.json").write_text(
                    json.dumps({
                        "event_id": event_id,
                        "claim": claim_text,
                        "label": "half",
                        "verified_evidence": ["A source sentence."],
                    }),
                    encoding="utf-8",
                )
            proxy = FakeProxy()
            arguments = [
                "get_predition.py",
                "--dataset",
                "RAWFC",
                "--data_dir",
                str(root / "input"),
                "--output_dir",
                str(root / "output"),
                "--db_path",
                str(root / "history.sqlite"),
            ]
            with (
                patch.object(sys, "argv", arguments),
                patch("get_predition.ModelConfig") as model_config,
                patch(
                    "get_predition.AssistantAgent",
                    side_effect=lambda name, **_: FakeAgent(name),
                ),
                patch("get_predition.UserProxyAgent", return_value=proxy),
                redirect_stdout(io.StringIO()) as output,
            ):
                model_config.return_value.get_config.return_value = {}
                get_predition.main()

            prediction_dir = root / "output" / "RAWFC" / "test"
            self.assertFalse((prediction_dir / "a-bad.json").exists())
            good_output = json.loads(
                (prediction_dir / "b-good.json").read_text(encoding="utf-8")
            )
            self.assertEqual(good_output["prediction"], "half-true")
            self.assertIn("Failed: 1", output.getvalue())
            self.assertIn("Completed: 1", output.getvalue())
            with database.database_connection(root / "history.sqlite") as db:
                statuses = {
                    row["source_event_id"]: row["run_status"]
                    for row in db.execute(
                        """
                        SELECT c.source_event_id, r.run_status
                        FROM verification_runs AS r
                        JOIN claims AS c ON c.claim_id = r.claim_id
                        """
                    )
                }
                failure_count = db.execute(
                    """
                    SELECT COUNT(*) AS count
                    FROM failed_claims AS f
                    JOIN verification_runs AS r ON r.run_id = f.run_id
                    JOIN claims AS c ON c.claim_id = r.claim_id
                    WHERE c.source_event_id = 'a-bad'
                    """
                ).fetchone()["count"]
            self.assertEqual(statuses, {"a-bad": "failed", "b-good": "completed"})
            self.assertEqual(failure_count, 1)

    def test_mocked_rawfc_cli_pipeline_from_reports_through_evaluation(self):
        source_file = (
            Path(__file__).resolve().parents[1]
            / "dataset"
            / "RAWFC"
            / "test"
            / "60584.json"
        )
        claim = json.loads(source_file.read_text(encoding="utf-8"))
        claim["reports"] = claim["reports"][:5] + [
            {
                "content": (
                    "Independent source one confirms "
                    f"{claim['claim']} Additional date detail: 2024."
                ),
                "domain": "adaptive-one.example",
                "link": "https://adaptive-one.example/story",
            },
            {
                "content": (
                    "Independent source two confirms "
                    f"{claim['claim']} Additional launch detail: 2024."
                ),
                "domain": "adaptive-two.example",
                "link": "https://adaptive-two.example/story",
            },
        ]
        expected_selection = select_reports(
            claim["reports"],
            claim["claim"],
            top_k=5,
        )

        class FakeProxy:
            def __init__(self):
                self.extractor_messages = []
                self.verification_messages = []
                self.fact_checker_messages = []
                self.synthesizer_calls = 0
                self.finalizer_message = None
                self.prediction_summary_methods = []

            def initiate_chat(self, recipient, **kwargs):
                if recipient.name == "Evidence Extractor":
                    self.extractor_messages.append(kwargs["message"])
                    response = {
                        "have_evidence": "true",
                        "evidence": "Relevant evidence from the report.",
                    }
                elif recipient.name == "Evidence Verifier":
                    self.verification_messages.append(kwargs["message"])
                    evidence_json = kwargs["message"].split(
                        "Evidence items (JSON):\n", 1
                    )[1].split("\n\nReturn ONLY", 1)[0]
                    supplied_items = json.loads(evidence_json)
                    response = {
                        "claim": claim["claim"],
                        "assessments": [
                            {
                                "evidence_index": evidence_item["evidence_index"],
                                "relevance": "RELEVANT",
                                "classification": "SUPPORTS",
                                "scope": "PARTIAL",
                                "explanation": (
                                    "The supplied sentence supports part "
                                    "of the claim."
                                ),
                            }
                            for evidence_item in supplied_items
                        ],
                        "contradictions": [],
                        "consistency_groups": [],
                    }
                elif recipient.name.startswith("Fact Checker"):
                    role = recipient.name[-1]
                    self.prediction_summary_methods.append(
                        kwargs.get("summary_method")
                    )
                    self.fact_checker_messages.append(
                        (recipient.name, kwargs["message"])
                    )
                    response = {
                        "agent": role,
                        "claim": claim["claim"],
                        "prediction": "Half",
                        "class_probabilities": {
                            "True": 0.2,
                            "Half": 0.7,
                            "False": 0.1,
                        },
                        "supporting_evidence": [{
                            "evidence_index": 1,
                            "report_index": 1,
                            "reason": "The verified report partly supports the claim.",
                        }],
                        "refuting_evidence": [],
                        "reasoning": f"Fact Checker {role} reasoning.",
                        "limitations": ["The report covers only part of the claim."],
                    }
                elif recipient.name == "Synthesizer":
                    self.prediction_summary_methods.append(
                        kwargs.get("summary_method")
                    )
                    self.synthesizer_calls += 1
                    if self.synthesizer_calls == 1:
                        response = {
                            "feedback": "The shared conclusion needs a source check.",
                            "suggestion": "Recheck the source.",
                            "terminate": False,
                            "disagreement_exists": True,
                            "disagreement_types": [
                                "UNSUPPORTED_SHARED_CONCLUSION"
                            ],
                            "agents_involved": ["P"],
                            "prediction_differences": [],
                            "relevant_evidence_indices": [1],
                            "explanation": "P should verify that the source directly supports the claim.",
                            "reassessment_instructions": {
                                "P": "Recheck the source."
                            },
                        }
                    else:
                        response = {
                            "feedback": "The conclusion is now adequately grounded.",
                            "suggestion": "No further reassessment is needed.",
                            "terminate": True,
                            "disagreement_exists": False,
                            "disagreement_types": [],
                            "agents_involved": [],
                            "prediction_differences": [],
                            "relevant_evidence_indices": [1],
                            "explanation": "The shared conclusion is supported by the cited evidence.",
                            "reassessment_instructions": {},
                        }
                elif recipient.name == "Finalizer":
                    self.prediction_summary_methods.append(
                        kwargs.get("summary_method")
                    )
                    self.finalizer_message = kwargs["message"]
                    response = {
                        "agent": "Finalizer",
                        "claim": claim["claim"],
                        "prediction": "Half",
                        "supporting_evidence": [{
                            "evidence_index": 1,
                            "report_index": 1,
                            "reason": "The cited report supports part of the claim.",
                        }],
                        "refuting_evidence": [],
                        "reasoning": "The claim is partly supported by the cited report.",
                        "limitations": ["The report does not address every claim detail."],
                    }
                else:
                    raise AssertionError(f"Unexpected agent: {recipient.name}")
                return SimpleNamespace(summary=json.dumps(response))

        class FakeAgent:
            def __init__(self, name):
                self.name = name

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_dir = root / "dataset" / "RAWFC" / "test"
            dataset_dir.mkdir(parents=True)
            (dataset_dir / "60584.json").write_text(
                json.dumps(claim), encoding="utf-8"
            )
            proxy = FakeProxy()

            with redirect_stdout(io.StringIO()):
                with (
                    patch.object(
                        sys,
                        "argv",
                        [
                            "evidence_extraction.py",
                            "--dataset",
                            "RAWFC",
                            "--data_dir",
                            str(root / "dataset"),
                            "--max_claims",
                            "1",
                            "--output_dir",
                            str(root / "results" / "evidence_extraction"),
                            "--db_path",
                            str(root / "history.sqlite"),
                        ],
                    ),
                    patch(
                        "evidence_extraction.setup_agents",
                        return_value=(FakeAgent("Evidence Extractor"), proxy),
                    ),
                ):
                    evidence_extraction.main()

                with (
                    patch.object(
                        sys,
                        "argv",
                        [
                            "evidence_verifier.py",
                            "--dataset",
                            "RAWFC",
                            "--data_dir",
                            str(root / "results" / "evidence_extraction"),
                            "--output_dir",
                            str(root / "results" / "evidence_verify"),
                            "--db_path",
                            str(root / "history.sqlite"),
                        ],
                    ),
                    patch(
                        "evidence_verifier.setup_agents",
                        return_value=(FakeAgent("Evidence Verifier"), proxy),
                    ),
                ):
                    evidence_verifier.main()

                with (
                    patch.object(
                        sys,
                        "argv",
                        [
                            "get_predition.py",
                            "--dataset",
                            "RAWFC",
                            "--data_dir",
                            str(root / "results" / "evidence_verify"),
                            "--output_dir",
                            str(root / "results" / "prediction"),
                            "--adaptive_verification",
                            "--report_data_dir",
                            str(root / "dataset"),
                            "--db_path",
                            str(root / "history.sqlite"),
                        ],
                    ),
                    patch("get_predition.ModelConfig") as model_config,
                    patch(
                        "get_predition.AssistantAgent",
                        side_effect=lambda name, **_: FakeAgent(name),
                    ),
                    patch(
                        "get_predition.UserProxyAgent",
                        return_value=proxy,
                    ),
                    patch(
                        "evidence_extraction.setup_agents",
                        return_value=(FakeAgent("Evidence Extractor"), proxy),
                    ),
                    patch(
                        "evidence_verifier.setup_agents",
                        return_value=(FakeAgent("Evidence Verifier"), proxy),
                    ),
                ):
                    model_config.return_value.get_config.return_value = {}
                    get_predition.main()

            extraction_output = (
                root
                / "results"
                / "evidence_extraction"
                / "RAWFC"
                / "test"
                / "60584.json"
            )
            extracted = json.loads(extraction_output.read_text(encoding="utf-8"))
            verification_output = (
                root
                / "results"
                / "evidence_verify"
                / "RAWFC"
                / "test"
                / "60584.json"
            )
            verified = json.loads(verification_output.read_text(encoding="utf-8"))
            self.assertEqual(extracted["run_id"], verified["run_id"])
            self.assertGreaterEqual(len(proxy.extractor_messages), 5)
            self.assertEqual(len(extracted["reports"]), 5)
            self.assertGreaterEqual(len(proxy.verification_messages), 1)
            self.assertIn("Relevant evidence from the report.", proxy.verification_messages[0])
            self.assertIn("source_link", proxy.verification_messages[0])
            self.assertEqual(len(verified["evidence_assessments"]), 5)
            self.assertNotIn("prediction", verified)
            self.assertEqual(
                verified["evidence_assessments"][0]["source_link"],
                extracted["reports"][0]["link"],
            )
            self.assertEqual(
                verified["evidence_assessments"][0]["verification_status"],
                "success",
            )
            self.assertEqual(
                [record["report_index"] for record in extracted["reports"]],
                [record["report_index"] for record in expected_selection],
            )
            self.assertTrue(
                all("report_index" in record for record in extracted["reports"])
            )
            self.assertGreaterEqual(proxy.synthesizer_calls, 2)
            self.assertGreaterEqual(len(proxy.fact_checker_messages), 4)
            self.assertTrue(
                all(
                    method == "last_msg"
                    for method in proxy.prediction_summary_methods
                )
            )
            self.assertIn("Classification: SUPPORTS", proxy.fact_checker_messages[0][1])
            self.assertIn(
                extracted["reports"][0]["link"],
                proxy.fact_checker_messages[0][1],
            )
            self.assertIn(
                "Recheck the source.",
                proxy.fact_checker_messages[3][1],
            )
            self.assertIn(
                "Do not select a verdict by majority vote.",
                proxy.finalizer_message,
            )
            prediction_file = (
                root
                / "results"
                / "prediction"
                / "RAWFC"
                / "test"
                / "60584.json"
            )
            prediction_output = json.loads(
                prediction_file.read_text(encoding="utf-8")
            )
            self.assertEqual(prediction_output["run_id"], extracted["run_id"])
            prediction_file.unlink()

            class NoCallProxy:
                def initiate_chat(self, *args, **kwargs):
                    raise AssertionError(
                        "A completed prediction must resume without an LLM call."
                    )

            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "get_predition.py",
                        "--dataset",
                        "RAWFC",
                        "--data_dir",
                        str(root / "results" / "evidence_verify"),
                        "--output_dir",
                        str(root / "results" / "prediction"),
                        "--adaptive_verification",
                        "--report_data_dir",
                        str(root / "dataset"),
                        "--db_path",
                        str(root / "history.sqlite"),
                    ],
                ),
                patch("get_predition.ModelConfig") as model_config,
                patch(
                    "get_predition.AssistantAgent",
                    side_effect=lambda name, **_: FakeAgent(name),
                ),
                patch(
                    "get_predition.UserProxyAgent",
                    return_value=NoCallProxy(),
                ),
                redirect_stdout(io.StringIO()),
            ):
                model_config.return_value.get_config.return_value = {}
                get_predition.main()

            restored_prediction = json.loads(
                prediction_file.read_text(encoding="utf-8")
            )
            self.assertEqual(restored_prediction, prediction_output)
            with database.database_connection(root / "history.sqlite") as db:
                db.execute(
                    "DELETE FROM prediction_outputs WHERE run_id = ?",
                    (extracted["run_id"],),
                )
            prediction_file.unlink()
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "get_predition.py",
                        "--dataset",
                        "RAWFC",
                        "--data_dir",
                        str(root / "results" / "evidence_verify"),
                        "--output_dir",
                        str(root / "results" / "prediction"),
                        "--adaptive_verification",
                        "--report_data_dir",
                        str(root / "dataset"),
                        "--db_path",
                        str(root / "history.sqlite"),
                    ],
                ),
                patch("get_predition.ModelConfig") as model_config,
                patch(
                    "get_predition.AssistantAgent",
                    side_effect=lambda name, **_: FakeAgent(name),
                ),
                patch(
                    "get_predition.UserProxyAgent",
                    return_value=NoCallProxy(),
                ),
                redirect_stdout(io.StringIO()) as legacy_resume_output,
            ):
                model_config.return_value.get_config.return_value = {}
                get_predition.main()
            self.assertTrue(
                prediction_file.exists(),
                legacy_resume_output.getvalue(),
            )
            reconstructed_prediction = json.loads(
                prediction_file.read_text(encoding="utf-8")
            )
            self.assertEqual(
                reconstructed_prediction["prediction"],
                prediction_output["prediction"],
            )
            self.assertEqual(
                reconstructed_prediction["finalizer_response"],
                prediction_output["finalizer_response"],
            )
            history = database.get_complete_verification_history(
                extracted["run_id"], root / "history.sqlite"
            )
            self.assertEqual(history["run"]["run_status"], "completed")
            self.assertGreaterEqual(len(history["reports"]), 6)
            self.assertGreaterEqual(len(history["verification"]["batches"]), 2)
            self.assertEqual(len(history["final_predictions"]), 2)
            self.assertGreaterEqual(len(history["adaptive_history"]), 1)
            self.assertTrue(
                prediction_output["adaptive_verification"]["enabled"]
            )
            self.assertGreater(
                prediction_output["adaptive_verification"][
                    "new_reports_retrieved"
                ],
                0,
            )
            self.assertEqual(prediction_output["claim"], claim["claim"])
            self.assertEqual(
                prediction_output["prediction"], "half-true"
            )
            self.assertGreaterEqual(
                len(prediction_output["round_history"]), 6
            )
            self.assertEqual(
                prediction_output["finalizer_response"]["agent"],
                "Finalizer",
            )
            reliability = prediction_output["reliability_assessment"]
            self.assertEqual(reliability["score_status"], "provisional")
            self.assertEqual(reliability["final_prediction"], "half-true")
            self.assertAlmostEqual(
                reliability["average_agent_confidence"]["raw"],
                0.7,
            )
            self.assertIsNotNone(reliability["reliability_score"])
            self.assertEqual(
                extracted["reports"][0]["link"],
                expected_selection[0]["report"]["link"],
            )

            evaluation_result = evaluation.evaluate_directories(
                dataset_dir,
                root / "results" / "prediction" / "RAWFC" / "test",
            )

        self.assertEqual(evaluation_result["y_true"], ["half-true"])
        self.assertEqual(evaluation_result["y_pred"], ["half-true"])
        self.assertEqual(evaluation_result["metrics"]["accuracy"], 1.0)
        self.assertEqual(
            evaluation_result["confidence_metrics"]["mean_agent_agreement"],
            1.0,
        )
        self.assertAlmostEqual(
            evaluation_result["confidence_metrics"][
                "mean_selected_agent_confidence"
            ],
            0.7,
        )


class ConfidenceScoringTests(unittest.TestCase):
    def setUp(self):
        self.responses = {
            role: {
                "prediction": "True",
                "class_probabilities": {
                    "True": 0.8,
                    "Half": 0.15,
                    "False": 0.05,
                },
            }
            for role in ("P", "M", "N")
        }
        self.strong_assessments = [
            {
                "evidence_index": index,
                "report_index": index,
                "verification_status": "success",
                "relevance": "RELEVANT",
                "classification": "SUPPORTS",
                "scope": "FULL",
            }
            for index in (1, 2, 3)
        ]

    def test_probability_validation_confidence_and_missing_values(self):
        self.assertAlmostEqual(
            confidence_scoring.predicted_class_confidence(
                "True",
                {"True": 0.8, "Half": 0.15, "False": 0.05},
            ),
            0.8,
        )
        self.assertIsNone(
            confidence_scoring.predicted_class_confidence("True", None)
        )
        invalid = (
            {"True": 0.8, "Half": 0.1, "False": 0.05},
            {"True": -0.1, "Half": 0.6, "False": 0.5},
            {"True": 1.1, "Half": 0.0, "False": 0.0},
            {"True": 0.7, "Half": 0.3},
        )
        for probabilities in invalid:
            with self.subTest(probabilities=probabilities):
                with self.assertRaises(ValueError):
                    confidence_scoring.validate_class_probabilities(
                        probabilities
                    )
        with self.assertRaisesRegex(ValueError, "highest probability"):
            confidence_scoring.validate_prediction_probabilities(
                "Half", {"True": 0.8, "Half": 0.15, "False": 0.05}
            )

    def test_agreement_and_confidence_require_complete_inputs(self):
        self.assertEqual(
            confidence_scoring.calculate_agent_agreement(
                self.responses
            )["score"],
            1.0,
        )
        two_agree = {
            "P": {"prediction": "True"},
            "M": {"prediction": "True"},
            "N": {"prediction": "False"},
        }
        self.assertAlmostEqual(
            confidence_scoring.calculate_agent_agreement(two_agree)["score"],
            2 / 3,
        )
        all_differ = {
            "P": {"prediction": "True"},
            "M": {"prediction": "Half"},
            "N": {"prediction": "False"},
        }
        self.assertAlmostEqual(
            confidence_scoring.calculate_agent_agreement(all_differ)["score"],
            1 / 3,
        )
        missing_agent = {"P": {"prediction": "True"}}
        self.assertEqual(
            confidence_scoring.calculate_agent_agreement(
                missing_agent
            )["status"],
            "incomplete_missing_agent_predictions",
        )
        with self.assertRaises(ValueError):
            confidence_scoring.calculate_agent_agreement({
                "P": {"prediction": "Unknown"}
            })

        equal_scores = {
            role: {"raw_confidence": 0.8}
            for role in ("P", "M", "N")
        }
        self.assertAlmostEqual(
            confidence_scoring.average_agent_confidence(equal_scores),
            0.8,
        )
        equal_scores["M"]["raw_confidence"] = 0.6
        equal_scores["N"]["raw_confidence"] = 0.7
        self.assertAlmostEqual(
            confidence_scoring.average_agent_confidence(equal_scores),
            0.7,
        )
        equal_scores["N"]["raw_confidence"] = None
        self.assertIsNone(
            confidence_scoring.average_agent_confidence(equal_scores)
        )

    def test_evidence_strength_components_duplicates_and_conflicts(self):
        strong = confidence_scoring.calculate_evidence_strength(
            self.strong_assessments,
            [],
            verification_status="success",
        )
        self.assertEqual(strong["score"], 1.0)
        self.assertEqual(strong["components"]["report_breadth"], 1.0)
        self.assertEqual(strong["components"]["scope_quality"], 1.0)

        partial = [dict(
            self.strong_assessments[0],
            scope="PARTIAL",
        )]
        partial_score = confidence_scoring.calculate_evidence_strength(
            partial, [], verification_status="success"
        )
        self.assertEqual(partial_score["components"]["scope_quality"], 0.5)
        self.assertEqual(partial_score["components"]["report_breadth"], 1 / 3)

        irrelevant = [dict(
            self.strong_assessments[0],
            relevance="IRRELEVANT",
            classification="INSUFFICIENT",
        )]
        irrelevant_score = confidence_scoring.calculate_evidence_strength(
            irrelevant, [], verification_status="success"
        )
        self.assertEqual(irrelevant_score["score"], 0.0)

        duplicate_group = [
            dict(
                self.strong_assessments[0],
                duplicate_report_indices=[2],
            ),
            self.strong_assessments[1],
        ]
        duplicate_score = confidence_scoring.calculate_evidence_strength(
            duplicate_group, [], verification_status="success"
        )
        self.assertEqual(
            duplicate_score["details"]["direct_evidence_report_groups"],
            1,
        )
        self.assertEqual(
            duplicate_score["components"]["report_breadth"],
            1 / 3,
        )

        opposing = [
            self.strong_assessments[0],
            dict(
                self.strong_assessments[1],
                classification="REFUTES",
            ),
        ]
        conflict = confidence_scoring.calculate_evidence_strength(
            opposing,
            [{"evidence_indices": [1, 2]}],
            verification_status="success",
        )
        self.assertEqual(
            conflict["components"]["evidence_consistency"],
            0.0,
        )
        self.assertEqual(conflict["score"], 0.0)

        failed = confidence_scoring.calculate_evidence_strength(
            self.strong_assessments,
            [],
            verification_status="failed",
        )
        self.assertIsNone(failed["score"])
        missing_contradictions = (
            confidence_scoring.calculate_evidence_strength(
                self.strong_assessments,
                None,
                verification_status="success",
            )
        )
        self.assertEqual(
            missing_contradictions["status"],
            "unavailable_contradiction_metadata_missing",
        )
        neutral = [dict(
            self.strong_assessments[0],
            classification="NEUTRAL",
        )]
        self.assertEqual(
            confidence_scoring.calculate_evidence_strength(
                neutral, [], verification_status="success"
            )["score"],
            0.0,
        )
        no_evidence = confidence_scoring.calculate_evidence_strength(
            [],
            [],
            verification_status="success",
            verification_summary={"overall_status": "no_evidence"},
        )
        self.assertEqual(no_evidence["score"], 0.0)

    def test_reliability_score_weights_thresholds_and_missing_signals(self):
        result = confidence_scoring.compute_reliability_assessment(
            self.responses,
            self.strong_assessments,
            [],
            "success",
            final_prediction="True",
        )
        self.assertAlmostEqual(result["reliability_score"], (1 + 0.8 + 1) / 3)
        self.assertEqual(result["reliability_category"], "HIGH")
        self.assertEqual(
            result["score_interpretation"],
            "provisional_composite_index_not_probability",
        )

        custom = confidence_scoring.compute_reliability_assessment(
            self.responses,
            self.strong_assessments,
            [],
            "success",
            final_prediction="Half",
            weights={
                "agreement": 0.0,
                "confidence": 1.0,
                "evidence_strength": 0.0,
            },
        )
        self.assertEqual(custom["final_prediction"], "Half")
        self.assertAlmostEqual(custom["reliability_score"], 0.8)
        calibrated = confidence_scoring.compute_reliability_assessment(
            self.responses,
            self.strong_assessments,
            [],
            "success",
            calibration_temperatures={"P": 0.5, "M": 0.5, "N": 0.5},
        )
        self.assertEqual(calibrated["calibration_status"], "fitted_all_agents")
        self.assertGreater(
            calibrated["average_agent_confidence"]["calibrated"],
            calibrated["average_agent_confidence"]["raw"],
        )
        self.assertNotEqual(
            calibrated["agent_scores"]["P"]["raw_probabilities"],
            calibrated["agent_scores"]["P"]["calibrated_probabilities"],
        )
        self.assertEqual(
            confidence_scoring.classify_reliability(0.5),
            "MEDIUM",
        )
        self.assertEqual(
            confidence_scoring.classify_reliability(0.499),
            "LOW",
        )
        self.assertEqual(
            confidence_scoring.classify_reliability(0.75),
            "HIGH",
        )

        for invalid_weights in (
            {"agreement": -0.1, "confidence": 0.5, "evidence_strength": 0.6},
            {"agreement": 0.2, "confidence": 0.2, "evidence_strength": 0.2},
        ):
            with self.subTest(weights=invalid_weights):
                with self.assertRaises(ValueError):
                    confidence_scoring.validate_weights(invalid_weights)
        with self.assertRaises(ValueError):
            confidence_scoring.validate_thresholds({
                "low_below": 0.8,
                "high_at_or_above": 0.7,
            })

        missing_confidence = {
            role: {"prediction": "True"}
            for role in ("P", "M", "N")
        }
        incomplete = confidence_scoring.compute_reliability_assessment(
            missing_confidence,
            self.strong_assessments,
            [],
            "success",
        )
        self.assertIsNone(incomplete["average_agent_confidence"]["raw"])
        self.assertIsNone(incomplete["reliability_score"])
        self.assertTrue(incomplete["score_status"].startswith("incomplete"))
        missing_evidence = confidence_scoring.compute_reliability_assessment(
            self.responses,
            None,
            [],
            "success",
        )
        self.assertIsNone(missing_evidence["reliability_score"])
        self.assertEqual(
            missing_evidence["evidence_strength"]["status"],
            "unavailable_structured_assessments_missing",
        )

    def test_temperature_calibration_ece_brier_and_validation_only_tuning(self):
        records = [
            {
                "class_probabilities": {
                    "True": 0.8,
                    "Half": 0.1,
                    "False": 0.1,
                },
                "ground_truth": "True",
            },
            {
                "class_probabilities": {
                    "True": 0.8,
                    "Half": 0.1,
                    "False": 0.1,
                },
                "ground_truth": "True",
            },
            {
                "class_probabilities": {
                    "True": 0.8,
                    "Half": 0.1,
                    "False": 0.1,
                },
                "ground_truth": "True",
            },
            {
                "class_probabilities": {
                    "True": 0.1,
                    "Half": 0.8,
                    "False": 0.1,
                },
                "ground_truth": "Half",
            },
        ]
        fitted = confidence_scoring.fit_temperature(records, min_samples=4)
        self.assertGreater(fitted["temperature"], 0)
        calibrated = confidence_scoring.apply_temperature_scaling(
            records[0]["class_probabilities"],
            fitted["temperature"],
        )
        self.assertAlmostEqual(sum(calibrated.values()), 1.0)

        perfect = confidence_scoring.expected_calibration_error(
            [{
                "True": 1.0,
                "Half": 0.0,
                "False": 0.0,
            }],
            ["True"],
        )
        self.assertEqual(perfect["ece"], 0.0)
        overconfident = confidence_scoring.expected_calibration_error(
            [{
                "True": 0.9,
                "Half": 0.1,
                "False": 0.0,
            }],
            ["Half"],
        )
        self.assertAlmostEqual(overconfident["ece"], 0.9)
        self.assertAlmostEqual(
            confidence_scoring.multiclass_brier_score(
                [{
                    "True": 0.8,
                    "Half": 0.1,
                    "False": 0.1,
                }],
                ["True"],
            ),
            0.06,
        )
        with self.assertRaises(ValueError):
            confidence_scoring.fit_agent_temperatures([], split="test")
        role_records = [
            {
                "agent": role,
                "class_probabilities": record["class_probabilities"],
                "ground_truth": record["ground_truth"],
            }
            for role in ("P", "M", "N")
            for record in records
        ]
        fitted_agents = confidence_scoring.fit_agent_temperatures(
            role_records, split="train", min_samples=4
        )
        self.assertEqual(
            set(fitted_agents["agents"]),
            {"P", "M", "N"},
        )

        validation = [
            {
                "agreement": 1.0,
                "confidence": 0.8,
                "evidence_strength": 0.9,
                "correct": index % 2 == 0,
            }
            for index in range(20)
        ]
        optimized = confidence_scoring.optimize_reliability_weights(
            validation, split="val", min_records=20
        )
        self.assertAlmostEqual(sum(optimized["weights"].values()), 1.0)
        with self.assertRaises(ValueError):
            confidence_scoring.optimize_reliability_weights(
                validation, split="test", min_records=20
            )
        threshold_records = (
            [{"score": 0.1, "correct": False}] * 20
            + [{"score": 0.5, "correct": True}] * 20
            + [{"score": 0.9, "correct": True}] * 20
        )
        tuned_thresholds = confidence_scoring.optimize_reliability_thresholds(
            threshold_records,
            split="val",
            min_bucket_size=10,
        )
        self.assertEqual(
            tuned_thresholds["threshold_status"],
            "validation_selected",
        )
        self.assertEqual(
            tuned_thresholds["category_accuracy"],
            {"LOW": 0.0, "MEDIUM": 1.0, "HIGH": 1.0},
        )
        with self.assertRaises(ValueError):
            confidence_scoring.optimize_reliability_thresholds(
                threshold_records,
                split="test",
                min_bucket_size=10,
            )
        with tempfile.TemporaryDirectory() as directory:
            test_path = Path(directory) / "test" / "val"
            test_path.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "(?i)test-split paths"):
                confidence_scoring.validate_split_paths(
                    test_path, test_path, split="val"
                )

        with tempfile.TemporaryDirectory() as directory:
            diagram_path = Path(directory) / "reliability.svg"
            calibration = confidence_scoring.evaluate_agent_calibration(
                records
            )
            confidence_scoring.reliability_diagram_svg(
                calibration, diagram_path
            )
            self.assertTrue(diagram_path.read_text(encoding="utf-8").startswith(
                "<svg"
            ))


class AdaptiveVerificationTests(unittest.TestCase):
    claim = "Acme announced its Aurora launch in 2024."

    def initial_item(self):
        return {
            "event_id": "claim-1",
            "claim": self.claim,
            "label": "true",
            "prediction": "Half",
            "verification_status": "success",
            "verification_summary": {"overall_status": "completed"},
            "evidence_assessments": [{
                "evidence_index": 1,
                "evidence_text": "Acme announced the Aurora launch.",
                "report_index": 1,
                "source_domain": "first.example",
                "source_link": "https://first.example/story",
                "relevance": "RELEVANT",
                "classification": "SUPPORTS",
                "scope": "PARTIAL",
                "explanation": "It reports the announcement.",
            }],
            "contradictions": [],
            "consistency_groups": [],
            "agent_responses": {
                role: {"prediction": label}
                for role, label in (
                    ("P", "True"),
                    ("M", "Half"),
                    ("N", "False"),
                )
            },
            "synthesizer_analysis": {
                "feedback": "Check the launch date.",
                "reassessment_instructions": {},
            },
        }

    def initial_score(self):
        return {
            "reliability_score": 0.4,
            "score_status": "provisional",
            "agent_agreement": {"score": 0.67},
            "average_agent_confidence": {"selected": 0.6},
            "evidence_strength": {
                "score": 0.3,
                "components": {"coverage": 0.5},
            },
        }

    def report_pool(self):
        return [
            {
                "content": "Acme announced the Aurora launch.",
                "domain": "first.example",
                "link": "https://first.example/story",
            },
            {
                "content": (
                    "Acme confirmed that the Aurora launch occurred in "
                    "2024 according to its official announcement."
                ),
                "domain": "second.example",
                "link": "https://second.example/story",
            },
            {
                "content": (
                    "A separate unrelated report describes a local sports event."
                ),
                "domain": "sports.example",
                "link": "https://sports.example/story",
            },
        ]

    def test_triggers_and_query_reformulation_are_deterministic(self):
        item = self.initial_item()
        first = adaptive_verification.evaluate_adaptive_triggers(
            item, self.initial_score()
        )
        second = adaptive_verification.evaluate_adaptive_triggers(
            item, self.initial_score()
        )
        self.assertTrue(first["required"])
        self.assertEqual(first, second)
        codes = {reason["code"] for reason in first["reasons"]}
        self.assertIn("LOW_RELIABILITY_INDEX", codes)
        self.assertIn("AGENT_DISAGREEMENT", codes)
        queries = adaptive_verification.reformulate_queries(
            item["claim"],
            evidence_assessments=item["evidence_assessments"],
            missing_information=first["required_additional_information"],
            synthesizer_feedback="Check the launch date.",
        )
        self.assertTrue(queries)
        self.assertEqual(
            queries,
            adaptive_verification.reformulate_queries(
                item["claim"],
                evidence_assessments=item["evidence_assessments"],
                missing_information=first["required_additional_information"],
                synthesizer_feedback="Check the launch date.",
            ),
        )
        self.assertTrue(any("2024" in entry["query"] for entry in queries))

    def test_operational_verification_failure_is_not_an_evidence_trigger(self):
        item = self.initial_item()
        item["verification_status"] = "failed"
        result = adaptive_verification.evaluate_adaptive_triggers(
            item, self.initial_score()
        )
        self.assertFalse(result["required"])
        self.assertTrue(result["operational_failure"])
        self.assertIn(
            "VERIFICATION_EXECUTION_INCOMPLETE",
            {reason["code"] for reason in result["reasons"]},
        )

    def test_retrieval_excludes_used_and_duplicate_reports_and_keeps_source(self):
        reports = self.report_pool()
        reports[1]["content"] = reports[0]["content"]
        selected = adaptive_verification.retrieve_unused_reports(
            reports,
            self.claim,
            [{"query": "Acme Aurora launch 2024"}],
            used_report_indices={1},
            top_k=3,
        )
        self.assertTrue(selected["reports"])
        selected_indices = {
            report["report_index"] for report in selected["reports"]
        }
        self.assertNotIn(1, selected_indices)
        self.assertNotIn(2, selected_indices)
        selected_report = selected["reports"][0]
        self.assertIn("domain", selected_report["report"])
        self.assertIn("link", selected_report["report"])
        self.assertIn("relevance_score", selected_report)

    def test_evidence_merge_retains_distinct_source_provenance(self):
        evidence = "The launch occurred in 2024."
        merged = adaptive_verification.merge_report_evidence(
            [{
                "evidence_index": 1,
                "evidence_text": evidence,
                "report_index": 1,
                "source_domain": "one.example",
                "source_link": "https://one.example",
            }],
            [{
                "report_index": 2,
                "domain": "two.example",
                "link": "https://two.example",
                "evidence": evidence,
            }],
        )
        self.assertEqual(len(merged), 2)
        self.assertEqual(
            [row["report_index"] for row in merged], [1, 2]
        )
        self.assertEqual(merged[0]["domain"], "one.example")
        self.assertEqual(merged[1]["link"], "https://two.example")

    def test_no_unused_reports_has_explicit_stop_reason(self):
        result = adaptive_verification.evaluate_stopping_conditions(
            1,
            2,
            self.initial_score(),
            {"required": True},
            "no_unused_reports",
            False,
            False,
            False,
            0.75,
        )
        self.assertEqual(
            result,
            {"stop": True, "reason": "no_unused_reports_available"},
        )

    def test_reliability_target_precedes_adaptive_round_cap(self):
        result = adaptive_verification.evaluate_stopping_conditions(
            2,
            2,
            {
                "reliability_score": 0.8,
                "score_status": "provisional",
                "agent_agreement": {"score": 1.0},
            },
            {"required": False},
            "retrieved",
            True,
            True,
            False,
            0.75,
        )
        self.assertEqual(
            result,
            {"stop": True, "reason": "reliability_target_reached"},
        )

    def test_adaptive_api_failure_preserves_prior_prediction_without_details(self):
        fail_extraction = Mock(
            side_effect=RuntimeError("request failed with token=do-not-log")
        )
        result = adaptive_verification.run_adaptive_verification(
            self.initial_item(),
            self.report_pool(),
            self.initial_score(),
            {
                "extract_reports": fail_extraction,
                "verify_reports": Mock(return_value={}),
                "reassess": Mock(return_value={}),
                "score": Mock(return_value={}),
            },
            max_rounds=1,
        )
        self.assertEqual(
            result["stop_reason"], "extraction_or_verification_failure"
        )
        self.assertEqual(result["item"]["prediction"], "Half")
        self.assertEqual(len(result["item"]["evidence_assessments"]), 1)
        failure_json = json.dumps(result["history"])
        self.assertNotIn("do-not-log", failure_json)
        self.assertIn("RuntimeError", failure_json)

    def test_mocked_adaptive_cycle_combines_evidence_and_logs_deltas(self):
        item = self.initial_item()
        selected_indices = []

        def extract_reports(selected, claim):
            self.assertEqual(claim, item["claim"])
            selected_indices.extend(
                report["report_index"] for report in selected
            )
            return [{
                "report_index": report["report_index"],
                "report_id": f"report-{report['report_index']}",
                "domain": report["report"].get("domain"),
                "link": report["report"].get("link"),
                "evidence": [
                    "Acme confirmed the Aurora launch occurred in 2024."
                ],
            } for report in selected]

        def verify_reports(claim, combined_reports):
            self.assertEqual(claim, item["claim"])
            self.assertEqual(len(combined_reports), 2)
            assessments = []
            for index, report in enumerate(combined_reports, start=1):
                assessments.append({
                    "evidence_index": index,
                    "evidence_text": report["evidence"],
                    "report_index": report["report_index"],
                    "relevance": "RELEVANT",
                    "classification": "SUPPORTS",
                    "scope": "FULL",
                    "explanation": "The report directly supports the claim.",
                    "verification_status": "success",
                })
            return {
                "verified_evidence": [
                    assessment["evidence_text"]
                    for assessment in assessments
                ],
                "evidence_assessments": assessments,
                "contradictions": [],
                "consistency_groups": [],
                "verification_summary": {"overall_status": "completed"},
                "verification_status": "success",
            }

        def reassess(updated, prior_responses, prior_synthesizer, round_number):
            self.assertEqual(updated["claim"], item["claim"])
            self.assertEqual(round_number, 1)
            self.assertIsNotNone(prior_responses)
            self.assertIsNotNone(prior_synthesizer)
            return {
                "agent_responses": {
                    role: {"prediction": "True"}
                    for role in ("P", "M", "N")
                },
                "prediction": "True",
                "finalizer_response": {"reasoning": "Evidence is consistent."},
                "synthesizer_analysis": {
                    "feedback": "",
                    "disagreement_exists": False,
                    "reassessment_instructions": {},
                },
                "round_history": [{"round": 1}],
            }

        def score(updated, responses, prediction):
            self.assertEqual(len(updated["evidence_assessments"]), 2)
            self.assertEqual(set(responses), {"P", "M", "N"})
            self.assertEqual(prediction, "True")
            return {
                "reliability_score": 0.8,
                "score_status": "provisional",
                "agent_agreement": {"score": 1.0},
                "average_agent_confidence": {"selected": 0.9},
                "evidence_strength": {
                    "score": 0.7,
                    "components": {"coverage": 1.0},
                },
            }

        result = adaptive_verification.run_adaptive_verification(
            item,
            self.report_pool(),
            self.initial_score(),
            {
                "extract_reports": extract_reports,
                "verify_reports": verify_reports,
                "reassess": reassess,
                "score": score,
            },
            max_rounds=2,
            additional_reports_per_round=1,
            reliability_target=0.75,
        )
        updated = result["item"]
        self.assertEqual(selected_indices, [2])
        self.assertEqual(updated["claim"], item["claim"])
        self.assertEqual(updated["prediction"], "True")
        self.assertEqual(
            [entry["report_index"] for entry in updated["evidence_assessments"]],
            [1, 2],
        )
        self.assertEqual(result["adaptive_rounds"], 1)
        self.assertEqual(result["stop_reason"], "reliability_target_reached")
        self.assertEqual(
            updated["adaptive_verification"]["history"][0][
                "newly_retrieved_report_indices"
            ],
            [2],
        )
        self.assertEqual(
            updated["adaptive_verification"]["history"][0][
                "reliability_score_delta"
            ],
            0.4,
        )


class EvaluationTests(unittest.TestCase):
    def test_manual_metrics_match_expected_values_and_label_order(self):
        metrics = evaluation.calculate_metrics(
            ["True", "Half", "False"],
            ["true", "false", "false"],
        )

        self.assertAlmostEqual(metrics["accuracy"], 2 / 3)
        self.assertAlmostEqual(metrics["macro_precision"], 0.5)
        self.assertAlmostEqual(metrics["macro_recall"], 2 / 3)
        self.assertAlmostEqual(metrics["macro_f1"], 5 / 9)
        self.assertEqual(
            metrics["confusion_matrix"].tolist(),
            [[1, 0, 0], [0, 0, 1], [0, 0, 1]],
        )

    def test_empty_incomplete_and_invalid_inputs_fail_clearly(self):
        for actual, predicted in (
            ([], []),
            (["true"], []),
            (["true", "false"], ["true"]),
            (["unknown"], ["true"]),
            (["true"], ["unknown"]),
        ):
            with self.subTest(actual=actual, predicted=predicted):
                with self.assertRaises(ValueError):
                    evaluation.calculate_metrics(actual, predicted)

    def test_directory_evaluation_rejects_empty_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset_dir = Path(directory) / "dataset"
            prediction_dir = Path(directory) / "predictions"
            dataset_dir.mkdir()
            prediction_dir.mkdir()

            with self.assertRaisesRegex(ValueError, "No valid predictions"):
                evaluation.evaluate_directories(dataset_dir, prediction_dir)

    def test_directory_evaluation_excludes_bad_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset_dir = Path(directory) / "dataset"
            prediction_dir = Path(directory) / "predictions"
            dataset_dir.mkdir()
            prediction_dir.mkdir()

            (dataset_dir / "1.json").write_text(
                json.dumps({"event_id": "1", "label": "half"}),
                encoding="utf-8",
            )
            (prediction_dir / "1.json").write_text(
                json.dumps({"event_id": "1", "prediction": "half-true"}),
                encoding="utf-8",
            )
            (dataset_dir / "2.json").write_text(
                json.dumps({"event_id": "2", "label": "true"}),
                encoding="utf-8",
            )
            (prediction_dir / "2.json").write_text(
                json.dumps({"event_id": "2", "prediction": "unknown"}),
                encoding="utf-8",
            )

            results = evaluation.evaluate_directories(
                dataset_dir, prediction_dir
            )

        self.assertEqual(results["y_true"], ["half-true"])
        self.assertEqual(results["y_pred"], ["half-true"])
        self.assertEqual(results["invalid_files"], ["2.json"])
        self.assertEqual(results["metrics"]["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
