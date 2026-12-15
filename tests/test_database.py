import sqlite3
import tempfile
import unittest
from pathlib import Path

import database


class DatabasePersistenceTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temporary_directory.name) / "history.sqlite"
        database.initialize_database(self.db_path)
        run = database.register_claim_and_run(
            "event-1",
            "A test claim",
            "half",
            "RAWFC",
            "test",
            run_id="run-1",
            db_path=self.db_path,
        )
        self.claim_id = run["claim_id"]
        self.run_id = run["run_id"]

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_schema_initialization_is_idempotent_and_versioned(self):
        database.initialize_database(self.db_path)
        with database.database_connection(self.db_path) as connection:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            claim_count = connection.execute(
                "SELECT COUNT(*) FROM claims"
            ).fetchone()[0]
        self.assertEqual(version, database.SCHEMA_VERSION)
        self.assertEqual(claim_count, 1)

    def test_v1_schema_migrates_without_losing_run_data(self):
        database.store_extraction_stage(
            self.run_id,
            [{
                "report_index": 1,
                "report": "Existing report.",
                "evidence": "Existing evidence.",
                "have_evidence": "true",
            }],
            db_path=self.db_path,
        )
        with database.database_connection(self.db_path) as connection:
            connection.execute("DROP TABLE failed_reports")
            connection.execute("DROP TABLE failed_claims")
            connection.execute("DROP TABLE prediction_outputs")
            connection.execute(
                "ALTER TABLE run_reports DROP COLUMN report_payload_json"
            )
            connection.execute("PRAGMA user_version = 1")

        database.initialize_database(self.db_path)

        with database.database_connection(self.db_path) as connection:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            row_count = connection.execute(
                "SELECT COUNT(*) FROM run_reports WHERE run_id = ?",
                (self.run_id,),
            ).fetchone()[0]
            columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(run_reports)"
                )
            }
            tables = {
                row["name"]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
        self.assertEqual(version, database.SCHEMA_VERSION)
        self.assertEqual(row_count, 1)
        self.assertIn("report_payload_json", columns)
        self.assertTrue({"failed_reports", "failed_claims"}.issubset(tables))
        self.assertEqual(
            database.get_extraction_results_for_run(self.run_id, self.db_path)[0][
                "report_content"
            ],
            "Existing report.",
        )
        self.assertIsNone(
            database.get_prediction_output(self.run_id, self.db_path)
        )

    def test_completed_prediction_payload_is_a_transactional_resume_checkpoint(self):
        prediction_data = {
            "finalizer_response": {
                "prediction": "Half",
                "reasoning": "Partially supported.",
            },
            "reliability_assessment": {},
        }
        output_payload = {
            "event_id": "event-1",
            "claim": "Claim text",
            "label": "half",
            "run_id": self.run_id,
            "prediction": "half-true",
            "justification": "Partially supported.",
        }
        database.store_prediction_stage(
            self.run_id,
            prediction_data,
            complete=True,
            db_path=self.db_path,
            output_payload=output_payload,
        )
        self.assertEqual(
            database.get_prediction_output(self.run_id, self.db_path),
            output_payload,
        )
        self.assertEqual(
            database.get_run_status(self.run_id, self.db_path),
            "completed",
        )

        with self.assertRaisesRegex(ValueError, "prediction_outputs"):
            database.store_prediction_stage(
                self.run_id,
                prediction_data,
                complete=True,
                db_path=self.db_path,
                output_payload={**output_payload, "prediction": "false"},
            )
        self.assertEqual(
            database.get_prediction_output(self.run_id, self.db_path),
            output_payload,
        )

    def test_compatible_runs_resume_and_new_experiments_are_isolated(self):
        configuration = {
            "model_name": "qwen-3.8-27b",
            "selection_strategy": "first",
            "top_k": 5,
        }
        first = database.get_or_resume_claim_run(
            "event-2",
            "A second claim",
            "true",
            "RAWFC",
            "test",
            configuration=configuration,
            db_path=self.db_path,
        )
        resumed = database.get_or_resume_claim_run(
            "event-2",
            "A second claim",
            "true",
            "RAWFC",
            "test",
            configuration=configuration,
            db_path=self.db_path,
        )
        self.assertFalse(first["resumed"])
        self.assertTrue(resumed["resumed"])
        self.assertEqual(first["run_id"], resumed["run_id"])

        experiment = database.get_or_resume_claim_run(
            "event-2",
            "A second claim",
            "true",
            "RAWFC",
            "test",
            configuration={**configuration, "experiment_id": "trial-2"},
            allow_new_run=True,
            db_path=self.db_path,
        )
        self.assertNotEqual(first["run_id"], experiment["run_id"])
        with self.assertRaisesRegex(ValueError, "different configuration"):
            database.get_or_resume_claim_run(
                "event-2",
                "A second claim",
                "true",
                "RAWFC",
                "test",
                configuration={
                    **configuration,
                    "experiment_id": "trial-2",
                    "top_k": 10,
                },
                allow_new_run=True,
                db_path=self.db_path,
            )

    def test_checkpoint_conflicts_and_failure_records_preserve_history(self):
        report = {
            "report_index": 1,
            "report": "Original report.",
            "evidence": "Original evidence.",
            "have_evidence": "true",
        }
        database.store_extraction_stage(
            self.run_id, [report], complete=False, db_path=self.db_path
        )
        with self.assertRaisesRegex(ValueError, "conflicts"):
            database.store_extraction_stage(
                self.run_id,
                [{
                    **report,
                    "report": "Conflicting report.",
                }],
                complete=False,
                db_path=self.db_path,
            )
        checkpoint = database.get_extraction_results_for_run(
            self.run_id, self.db_path
        )
        self.assertEqual(checkpoint[0]["report_content"], "Original report.")
        self.assertEqual(
            checkpoint[0]["report_payload"]["evidence"],
            "Original evidence.",
        )

        database.record_failed_report(
            self.run_id,
            2,
            3,
            "InvalidExtractionResponse",
            "Response was invalid after retries.",
            self.db_path,
        )
        database.record_failed_claim(
            self.run_id,
            "evidence_extraction",
            "ReportExtractionFailure",
            "Report 2 failed.",
            self.db_path,
        )
        with database.database_connection(self.db_path) as connection:
            report_failure = connection.execute(
                "SELECT report_index, attempt_count FROM failed_reports"
            ).fetchone()
            claim_failure = connection.execute(
                "SELECT stage, error_type FROM failed_claims"
            ).fetchone()
        self.assertEqual(tuple(report_failure), (2, 3))
        self.assertEqual(
            tuple(claim_failure),
            ("evidence_extraction", "ReportExtractionFailure"),
        )

    def test_stable_report_ordinals_resolve_duplicate_evidence_text(self):
        report = {
            "report_index": 1,
            "report": "One report contains repeated text.",
            "evidence": ["Repeated sentence.", "Repeated sentence."],
            "have_evidence": "true",
        }
        database.store_extraction_stage(
            self.run_id, [report], db_path=self.db_path
        )
        evidence = [
            {
                "evidence_index": index,
                "evidence_text": "Repeated sentence.",
                "report_index": 1,
                "evidence_ordinal": index,
                "evidence_key": f"1:{index}",
            }
            for index in (1, 2)
        ]
        assessments = [
            {
                **item,
                "relevance": "RELEVANT",
                "classification": "SUPPORTS",
                "scope": "PARTIAL",
                "explanation": f"Evidence occurrence {item['evidence_ordinal']}.",
            }
            for item in evidence
        ]
        database.store_verification_stage(
            self.run_id,
            evidence,
            assessments,
            verification_summary={"overall_status": "completed"},
            db_path=self.db_path,
        )
        saved = database.get_verification_stage(self.run_id, self.db_path)
        self.assertEqual(
            [item["evidence_key"] for item in saved["evidence_identities"]],
            ["1:1", "1:2"],
        )
        self.assertEqual(len(saved["evidence_assessments"]), 2)

        legacy_evidence = [
            {
                "evidence_index": index,
                "evidence_text": "Repeated sentence.",
                "report_index": 1,
            }
            for index in (1, 2)
        ]
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            database.store_verification_stage(
                self.run_id,
                legacy_evidence,
                [
                    {
                        **item,
                        "relevance": "RELEVANT",
                        "classification": "SUPPORTS",
                        "scope": "PARTIAL",
                        "explanation": "Duplicate text.",
                    }
                    for item in legacy_evidence
                ],
                db_path=self.db_path,
            )

    def test_foreign_keys_and_label_constraints_are_enforced(self):
        with self.assertRaises(sqlite3.IntegrityError):
            with database.database_connection(self.db_path) as connection:
                connection.execute(
                    """
                    INSERT INTO evidence (
                        run_id, report_id, evidence_ordinal, evidence_text,
                        extraction_status, created_at
                    ) VALUES ('missing-run', 999, 1, 'text', 'success', 'now')
                    """
                )
        with self.assertRaises(ValueError):
            database.register_claim_and_run(
                "event-bad",
                "Another claim",
                "unknown-label",
                "RAWFC",
                "test",
                db_path=self.db_path,
            )

    def test_failed_extraction_transaction_rolls_back_prior_records(self):
        reports = [
            {
                "report_index": 1,
                "report": "A report",
                "link": "https://example.test/a",
                "domain": "example.test",
                "evidence": "A sentence.",
                "have_evidence": "true",
            },
            {"report_index": "invalid", "report": "Bad report", "evidence": ""},
        ]
        with self.assertRaisesRegex(ValueError, "Report index"):
            database.store_extraction_stage(
                self.run_id, reports, db_path=self.db_path
            )
        self.assertEqual(
            database.get_reports_for_run(self.run_id, self.db_path), []
        )

    def test_complete_run_history_is_persisted_idempotently(self):
        reports = [
            {
                "report_index": 1,
                "report": "A report",
                "link": "https://example.test/a",
                "domain": "example.test",
                "report_id": "source-1",
                "evidence": "A sentence.",
                "have_evidence": "true",
                "relevance_score": 0.75,
            }
        ]
        evidence = [
            {
                "evidence_index": 1,
                "evidence_text": "A sentence.",
                "report_index": 1,
            }
        ]
        assessment = {
            "evidence_index": 1,
            "evidence_text": "A sentence.",
            "report_index": 1,
            "relevance": "RELEVANT",
            "classification": "SUPPORTS",
            "scope": "PARTIAL",
            "explanation": "It supports part of the claim.",
        }
        database.store_extraction_stage(
            self.run_id, reports, selection_strategy="first",
            db_path=self.db_path,
        )
        database.store_verification_stage(
            self.run_id,
            evidence,
            [assessment],
            verification_summary={"overall_status": "success"},
            db_path=self.db_path,
        )

        response = {
            "prediction": "Half",
            "reasoning": "The evidence is partial.",
            "class_probabilities": {"True": 0.2, "Half": 0.6, "False": 0.2},
            "supporting_evidence": [{"evidence_index": 1}],
            "refuting_evidence": [],
        }
        finalizer = {
            "prediction": "Half",
            "reasoning": "The claim is partly supported.",
            "supporting_evidence": [{"evidence_index": 1}],
            "refuting_evidence": [],
        }
        reliability = {
            "agent_agreement": {"score": 1.0},
            "average_agent_confidence": {"raw": 0.6, "selected": 0.6},
            "evidence_strength": {"score": 0.5, "components": {"coverage": 1}},
            "reliability_score": 0.7,
            "reliability_category": "MEDIUM",
            "weights": {"agreement": 1 / 3},
            "calibration_status": "not_fitted",
            "score_status": "provisional",
        }
        initial = {
            "round_history": [
                {"agent": role, "round": 1, "response": response}
                for role in ("P", "M", "N")
            ],
            "finalizer_response": finalizer,
            "reliability_assessment": reliability,
        }
        database.store_prediction_stage(
            self.run_id, initial, db_path=self.db_path
        )
        completed = {
            **initial,
            "round_history": initial["round_history"]
            + [{"agent": "P", "round": 1, "adaptive_cycle": 1,
                "response": response}],
            "adaptive_verification": {
                "history": [
                    {
                        "adaptive_round": 1,
                        "trigger": {"required": True},
                        "original_query": "claim",
                        "reformulated_queries": ["claim evidence"],
                        "newly_retrieved_report_indices": [2],
                        "newly_extracted_evidence": [],
                        "execution_status": "verified",
                        "stop_decision": True,
                        "stop_reason": "target_reached",
                        "reliability_assessment": reliability,
                        "finalizer_response": finalizer,
                    }
                ]
            },
        }
        database.store_prediction_stage(
            self.run_id, completed, complete=True, db_path=self.db_path
        )
        database.store_prediction_stage(
            self.run_id, completed, complete=True, db_path=self.db_path
        )

        history = database.get_complete_verification_history(
            self.run_id, self.db_path
        )
        self.assertEqual(history["run"]["run_status"], "completed")
        self.assertEqual(history["reports"][0]["source_domain"], "example.test")
        self.assertEqual(history["evidence"][0]["evidence_text"], "A sentence.")
        self.assertEqual(len(history["verification"]["assessments"]), 1)
        self.assertEqual(len(history["agent_responses"]), 4)
        self.assertEqual(len(history["final_predictions"]), 2)
        self.assertEqual(len(history["confidence_scores"]), 2)
        self.assertEqual(len(history["adaptive_history"]), 1)
        self.assertEqual(
            history["adaptive_history"][0]["history_payload"][
                "finalizer_response"
            ],
            finalizer,
        )
        with database.database_connection(self.db_path) as connection:
            self.assertEqual(
                connection.execute(
                    "SELECT COUNT(*) FROM agent_responses"
                ).fetchone()[0],
                4,
            )
            self.assertEqual(
                connection.execute(
                    "SELECT COUNT(*) FROM final_predictions"
                ).fetchone()[0],
                2,
            )


if __name__ == "__main__":
    unittest.main()
