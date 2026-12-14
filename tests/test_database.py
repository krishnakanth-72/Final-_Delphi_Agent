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
