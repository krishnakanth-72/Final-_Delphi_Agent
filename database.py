"""SQLite persistence for Delphi Agent claim-verification histories."""

import hashlib
import json
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_DATABASE_PATH = (
    Path(__file__).resolve().parent / "database" / "delphi_agent.db"
)
SCHEMA_VERSION = 3
_PREDICTIONS = {"true": "True", "half": "Half", "half-true": "Half",
                "halftrue": "Half", "false": "False"}
_RELEVANCE = {"RELEVANT", "IRRELEVANT", "UNCERTAIN"}
_CLASSIFICATIONS = {"SUPPORTS", "REFUTES", "NEUTRAL", "INSUFFICIENT"}
_SCOPES = {"FULL", "PARTIAL", "UNCLEAR"}
_AGENTS = {"P", "M", "N"}


_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS claims (
        claim_id INTEGER PRIMARY KEY AUTOINCREMENT,
        source_event_id TEXT NOT NULL,
        claim_text TEXT NOT NULL,
        dataset_name TEXT NOT NULL,
        dataset_split TEXT NOT NULL,
        ground_truth_label TEXT NOT NULL CHECK (
            lower(ground_truth_label) IN
            ('true', 'half', 'half-true', 'half_true', 'halftrue', 'false')
        ),
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        UNIQUE(dataset_name, dataset_split, source_event_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS verification_runs (
        run_id TEXT PRIMARY KEY,
        claim_id INTEGER NOT NULL REFERENCES claims(claim_id),
        run_status TEXT NOT NULL CHECK (
            run_status IN (
                'created', 'running', 'extraction_complete',
                'verification_complete', 'completed', 'failed'
            )
        ),
        adaptive_verification_enabled INTEGER NOT NULL DEFAULT 0
            CHECK (adaptive_verification_enabled IN (0, 1)),
        started_at TEXT NOT NULL,
        completed_at TEXT,
        error_summary TEXT,
        configuration_json TEXT NOT NULL DEFAULT '{}'
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS reports (
        report_id INTEGER PRIMARY KEY AUTOINCREMENT,
        claim_id INTEGER NOT NULL REFERENCES claims(claim_id),
        original_report_index INTEGER NOT NULL CHECK (original_report_index > 0),
        report_content TEXT NOT NULL,
        source_link TEXT,
        source_domain TEXT,
        content_hash TEXT NOT NULL,
        created_at TEXT NOT NULL,
        UNIQUE(claim_id, original_report_index)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS run_reports (
        run_id TEXT NOT NULL REFERENCES verification_runs(run_id),
        report_id INTEGER NOT NULL REFERENCES reports(report_id),
        adaptive_round INTEGER NOT NULL DEFAULT 0 CHECK (adaptive_round >= 0),
        selection_strategy TEXT,
        relevance_score REAL,
        extraction_status TEXT NOT NULL DEFAULT 'unknown',
        report_payload_json TEXT,
        selected_at TEXT NOT NULL,
        PRIMARY KEY(run_id, report_id, adaptive_round)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS evidence (
        evidence_id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT NOT NULL REFERENCES verification_runs(run_id),
        report_id INTEGER NOT NULL REFERENCES reports(report_id),
        adaptive_round INTEGER NOT NULL DEFAULT 0 CHECK (adaptive_round >= 0),
        evidence_ordinal INTEGER NOT NULL CHECK (evidence_ordinal > 0),
        evidence_text TEXT NOT NULL,
        extraction_status TEXT NOT NULL CHECK (
            extraction_status IN ('success', 'no_evidence', 'unknown')
        ),
        created_at TEXT NOT NULL,
        UNIQUE(run_id, report_id, adaptive_round, evidence_ordinal)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS verification_results (
        verification_result_id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT NOT NULL REFERENCES verification_runs(run_id),
        evidence_id INTEGER NOT NULL REFERENCES evidence(evidence_id),
        adaptive_round INTEGER NOT NULL DEFAULT 0 CHECK (adaptive_round >= 0),
        evidence_index INTEGER NOT NULL CHECK (evidence_index > 0),
        relevance TEXT NOT NULL CHECK (
            relevance IN ('RELEVANT', 'IRRELEVANT', 'UNCERTAIN')
        ),
        classification TEXT NOT NULL CHECK (
            classification IN ('SUPPORTS', 'REFUTES', 'NEUTRAL', 'INSUFFICIENT')
        ),
        scope TEXT NOT NULL CHECK (scope IN ('FULL', 'PARTIAL', 'UNCLEAR')),
        explanation TEXT NOT NULL,
        verification_status TEXT NOT NULL,
        created_at TEXT NOT NULL,
        UNIQUE(run_id, evidence_id, adaptive_round)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS verification_batches (
        run_id TEXT NOT NULL REFERENCES verification_runs(run_id),
        adaptive_round INTEGER NOT NULL DEFAULT 0 CHECK (adaptive_round >= 0),
        verification_status TEXT NOT NULL,
        summary_json TEXT NOT NULL,
        contradictions_json TEXT NOT NULL,
        consistency_groups_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        PRIMARY KEY(run_id, adaptive_round)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS agent_responses (
        agent_response_id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT NOT NULL REFERENCES verification_runs(run_id),
        agent_name TEXT NOT NULL CHECK (agent_name IN ('P', 'M', 'N')),
        prediction TEXT NOT NULL CHECK (prediction IN ('True', 'Half', 'False')),
        adaptive_round INTEGER NOT NULL DEFAULT 0 CHECK (adaptive_round >= 0),
        response_round INTEGER NOT NULL CHECK (response_round > 0),
        raw_class_probabilities TEXT,
        calibrated_class_probabilities TEXT,
        reasoning TEXT NOT NULL,
        supporting_evidence_json TEXT NOT NULL,
        refuting_evidence_json TEXT NOT NULL,
        response_json TEXT NOT NULL,
        response_status TEXT NOT NULL,
        created_at TEXT NOT NULL,
        UNIQUE(run_id, agent_name, adaptive_round, response_round)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS synthesizer_results (
        synthesizer_result_id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT NOT NULL REFERENCES verification_runs(run_id),
        adaptive_round INTEGER NOT NULL DEFAULT 0 CHECK (adaptive_round >= 0),
        response_round INTEGER NOT NULL CHECK (response_round > 0),
        disagreement_detected INTEGER NOT NULL
            CHECK (disagreement_detected IN (0, 1)),
        disagreement_analysis_json TEXT NOT NULL,
        feedback TEXT NOT NULL,
        follow_up_agents_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        UNIQUE(run_id, adaptive_round, response_round)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS reassessment_history (
        reassessment_id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT NOT NULL REFERENCES verification_runs(run_id),
        adaptive_round INTEGER NOT NULL DEFAULT 0 CHECK (adaptive_round >= 0),
        prediction_round INTEGER NOT NULL CHECK (prediction_round > 0),
        agent_name TEXT NOT NULL CHECK (agent_name IN ('P', 'M', 'N')),
        original_prediction TEXT NOT NULL
            CHECK (original_prediction IN ('True', 'Half', 'False')),
        revised_prediction TEXT NOT NULL
            CHECK (revised_prediction IN ('True', 'Half', 'False')),
        reassessment_explanation TEXT NOT NULL,
        synthesizer_feedback TEXT NOT NULL,
        created_at TEXT NOT NULL,
        UNIQUE(run_id, adaptive_round, prediction_round, agent_name)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS final_predictions (
        final_prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT NOT NULL REFERENCES verification_runs(run_id),
        adaptive_round INTEGER NOT NULL DEFAULT 0 CHECK (adaptive_round >= 0),
        prediction_round INTEGER NOT NULL CHECK (prediction_round > 0),
        prediction TEXT NOT NULL CHECK (prediction IN ('True', 'Half', 'False')),
        justification TEXT NOT NULL,
        evidence_references_json TEXT NOT NULL,
        finalizer_response_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        UNIQUE(run_id, adaptive_round)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS confidence_scores (
        confidence_score_id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT NOT NULL REFERENCES verification_runs(run_id),
        adaptive_round INTEGER NOT NULL DEFAULT 0 CHECK (adaptive_round >= 0),
        agent_agreement REAL,
        raw_average_agent_confidence REAL,
        calibrated_average_agent_confidence REAL,
        selected_average_agent_confidence REAL,
        evidence_strength REAL,
        reliability_score REAL,
        reliability_category TEXT,
        scoring_weights_json TEXT NOT NULL,
        evidence_strength_components_json TEXT NOT NULL,
        calibration_status TEXT NOT NULL,
        scoring_status TEXT NOT NULL,
        score_payload_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        UNIQUE(run_id, adaptive_round)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS adaptive_history (
        adaptive_history_id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT NOT NULL REFERENCES verification_runs(run_id),
        adaptive_round INTEGER NOT NULL CHECK (adaptive_round > 0),
        trigger_reasons_json TEXT NOT NULL,
        original_queries_json TEXT NOT NULL,
        reformulated_queries_json TEXT NOT NULL,
        retrieved_report_indices_json TEXT NOT NULL,
        newly_extracted_evidence_json TEXT NOT NULL,
        verification_status TEXT NOT NULL,
        previous_reliability_score REAL,
        updated_reliability_score REAL,
        stopping_decision INTEGER NOT NULL
            CHECK (stopping_decision IN (0, 1)),
        stopping_reason TEXT NOT NULL,
        execution_status TEXT NOT NULL,
        history_payload_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        UNIQUE(run_id, adaptive_round)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS failed_reports (
        failure_id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT NOT NULL REFERENCES verification_runs(run_id),
        report_index INTEGER NOT NULL CHECK (report_index > 0),
        attempt_count INTEGER NOT NULL CHECK (attempt_count > 0),
        error_type TEXT NOT NULL,
        error_summary TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS failed_claims (
        failure_id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT NOT NULL REFERENCES verification_runs(run_id),
        stage TEXT NOT NULL,
        error_type TEXT NOT NULL,
        error_summary TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS prediction_outputs (
        run_id TEXT PRIMARY KEY REFERENCES verification_runs(run_id),
        payload_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
)

_INDEX_STATEMENTS = (
    "CREATE INDEX IF NOT EXISTS idx_runs_claim ON verification_runs(claim_id, started_at)",
    "CREATE INDEX IF NOT EXISTS idx_reports_claim ON reports(claim_id, original_report_index)",
    "CREATE INDEX IF NOT EXISTS idx_run_reports_run ON run_reports(run_id, adaptive_round)",
    "CREATE INDEX IF NOT EXISTS idx_evidence_run ON evidence(run_id, adaptive_round)",
    "CREATE INDEX IF NOT EXISTS idx_verification_run ON verification_results(run_id, adaptive_round)",
    "CREATE INDEX IF NOT EXISTS idx_agents_run ON agent_responses(run_id, adaptive_round, response_round)",
    "CREATE INDEX IF NOT EXISTS idx_final_predictions_run ON final_predictions(run_id, adaptive_round)",
    "CREATE INDEX IF NOT EXISTS idx_failed_reports_run ON failed_reports(run_id, report_index)",
    "CREATE INDEX IF NOT EXISTS idx_failed_claims_run ON failed_claims(run_id, stage)",
)

_REQUIRED_TABLES = {
    "claims",
    "verification_runs",
    "reports",
    "run_reports",
    "evidence",
    "verification_results",
    "verification_batches",
    "agent_responses",
    "synthesizer_results",
    "reassessment_history",
    "final_predictions",
    "confidence_scores",
    "adaptive_history",
    "failed_reports",
    "failed_claims",
    "prediction_outputs",
}
_LEGACY_REQUIRED_TABLES = _REQUIRED_TABLES - {
    "failed_reports",
    "failed_claims",
    "prediction_outputs",
}


def validate_experiment_id(experiment_id):
    """Validate an optional isolated experiment directory/name."""
    if experiment_id is None:
        return None
    if (
        not isinstance(experiment_id, str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", experiment_id)
        or experiment_id in {".", ".."}
    ):
        raise ValueError(
            "experiment_id must be 1-64 letters, numbers, dots, underscores, "
            "or hyphens, and must start with a letter or number."
        )
    return experiment_id


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _prediction(value):
    if not isinstance(value, str):
        raise ValueError("Prediction must be True, Half, or False.")
    normalized = value.strip().lower().replace("_", "-").replace(" ", "-")
    if normalized not in _PREDICTIONS:
        raise ValueError("Prediction must be True, Half, or False.")
    return _PREDICTIONS[normalized]


def _connection_path(db_path):
    if db_path is None:
        return DEFAULT_DATABASE_PATH
    if str(db_path) == ":memory:":
        return ":memory:"
    return Path(db_path).expanduser()


@contextmanager
def database_connection(db_path=None, timeout=5.0):
    """Open one managed connection with foreign keys and reliable cleanup."""
    path = _connection_path(db_path)
    if path != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(
        str(path),
        timeout=timeout,
        isolation_level="DEFERRED",
    )
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute(f"PRAGMA busy_timeout = {int(timeout * 1000)}")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database(db_path=None, timeout=5.0):
    """Create or safely migrate the database; existing rows are never dropped."""
    path = _connection_path(db_path)
    with database_connection(path, timeout=timeout) as connection:
        if path != ":memory:":
            connection.execute("PRAGMA journal_mode = WAL")
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise RuntimeError(
                f"Database schema version {version} is newer than supported "
                f"version {SCHEMA_VERSION}."
            )
        existing_tables = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        app_tables = existing_tables & _LEGACY_REQUIRED_TABLES
        if (
            version == 0
            and app_tables
            and app_tables != _LEGACY_REQUIRED_TABLES
        ):
            raise RuntimeError(
                "Unversioned Delphi Agent database has an incomplete schema; "
                "preserving it and refusing an automatic migration."
            )
        if version == 0 and not app_tables:
            for statement in _SCHEMA_STATEMENTS:
                connection.execute(statement)
            for statement in _INDEX_STATEMENTS:
                connection.execute(statement)
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        elif version == 0:
            columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(run_reports)"
                )
            }
            if "report_payload_json" not in columns:
                connection.execute(
                    "ALTER TABLE run_reports ADD COLUMN report_payload_json TEXT"
                )
            for statement in _SCHEMA_STATEMENTS[-3:]:
                connection.execute(statement)
            for statement in _INDEX_STATEMENTS[-2:]:
                connection.execute(statement)
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        elif version == 1:
            columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(run_reports)"
                )
            }
            if "report_payload_json" not in columns:
                connection.execute(
                    "ALTER TABLE run_reports ADD COLUMN report_payload_json TEXT"
                )
            for statement in _SCHEMA_STATEMENTS[-3:]:
                connection.execute(statement)
            for statement in _INDEX_STATEMENTS[-2:]:
                connection.execute(statement)
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        elif version == 2:
            for statement in _SCHEMA_STATEMENTS[-1:]:
                connection.execute(statement)
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        elif version != SCHEMA_VERSION:
            raise RuntimeError(
                f"No migration path from database schema version {version}."
            )
        tables = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        missing = _REQUIRED_TABLES - tables
        if missing:
            raise RuntimeError(
                "Database schema initialization is incomplete: "
                + ", ".join(sorted(missing))
            )
    return {
        "path": str(path),
        "schema_version": SCHEMA_VERSION,
        "status": "ready",
    }


def _claim_row(connection, source_event_id, claim_text, dataset_name,
               dataset_split, ground_truth_label):
    if not all(
        isinstance(value, str) and value.strip()
        for value in (
            source_event_id,
            claim_text,
            dataset_name,
            dataset_split,
            ground_truth_label,
        )
    ):
        raise ValueError("Claim identifiers, text, dataset, split and label are required.")
    normalized = ground_truth_label.strip().lower().replace("_", "-")
    if normalized not in {"true", "half", "half-true", "halftrue", "false"}:
        raise ValueError("Ground-truth label must be a RAWFC class label.")
    timestamp = _now()
    connection.execute(
        """
        INSERT INTO claims (
            source_event_id, claim_text, dataset_name, dataset_split,
            ground_truth_label, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(dataset_name, dataset_split, source_event_id) DO NOTHING
        """,
        (
            source_event_id.strip(),
            claim_text.strip(),
            dataset_name.strip(),
            dataset_split.strip(),
            ground_truth_label.strip(),
            timestamp,
            timestamp,
        ),
    )
    row = connection.execute(
        """
        SELECT claim_id, claim_text, ground_truth_label
        FROM claims
        WHERE dataset_name = ? AND dataset_split = ? AND source_event_id = ?
        """,
        (dataset_name.strip(), dataset_split.strip(), source_event_id.strip()),
    ).fetchone()
    if row["claim_text"] != claim_text.strip():
        raise ValueError("Claim text conflicts with the existing claim record.")
    if row["ground_truth_label"] != ground_truth_label.strip():
        raise ValueError("Ground-truth label conflicts with the existing claim record.")
    return row["claim_id"]


def register_claim_and_run(
    source_event_id,
    claim_text,
    ground_truth_label,
    dataset_name,
    dataset_split,
    run_id=None,
    configuration=None,
    adaptive_verification_enabled=False,
    db_path=None,
):
    """Register one persistent claim and one independent verification run."""
    run_id = run_id or str(uuid.uuid4())
    with database_connection(db_path) as connection:
        claim_id = _claim_row(
            connection,
            source_event_id,
            claim_text,
            dataset_name,
            dataset_split,
            ground_truth_label,
        )
        connection.execute(
            """
            INSERT INTO verification_runs (
                run_id, claim_id, run_status,
                adaptive_verification_enabled, started_at, configuration_json
            ) VALUES (?, ?, 'running', ?, ?, ?)
            """,
            (
                run_id,
                claim_id,
                int(bool(adaptive_verification_enabled)),
                _now(),
                _json(configuration or {}),
            ),
        )
    return {"claim_id": claim_id, "run_id": run_id}


def get_or_resume_claim_run(
    source_event_id,
    claim_text,
    ground_truth_label,
    dataset_name,
    dataset_split,
    configuration=None,
    preferred_run_id=None,
    allow_new_run=False,
    adaptive_verification_enabled=False,
    db_path=None,
):
    """Reuse a compatible claim run or create an isolated new run."""
    requested = configuration or {}
    with database_connection(db_path) as connection:
        claim_id = _claim_row(
            connection,
            source_event_id,
            claim_text,
            dataset_name,
            dataset_split,
            ground_truth_label,
        )
        runs = connection.execute(
            """
            SELECT run_id, run_status, configuration_json
            FROM verification_runs
            WHERE claim_id = ?
            ORDER BY started_at DESC, run_id DESC
            """,
            (claim_id,),
        ).fetchall()

        def compatible(row):
            stored = json.loads(row["configuration_json"])
            return all(stored.get(key) == value for key, value in requested.items())

        if preferred_run_id is not None:
            preferred = next(
                (row for row in runs if row["run_id"] == preferred_run_id),
                None,
            )
            if preferred is None or not compatible(preferred):
                raise ValueError(
                    "Existing output run does not match the requested "
                    "experiment configuration."
                )
            selected = preferred
        else:
            selected = next((row for row in runs if compatible(row)), None)

        if selected is not None:
            return {
                "claim_id": claim_id,
                "run_id": selected["run_id"],
                "run_status": selected["run_status"],
                "resumed": True,
            }

        experiment_id = requested.get("experiment_id")
        if experiment_id is not None and any(
            json.loads(row["configuration_json"]).get("experiment_id")
            == experiment_id
            for row in runs
        ):
            raise ValueError(
                f"Experiment ID {experiment_id!r} already exists with a "
                "different configuration. Use a new experiment ID."
            )
        if runs and not allow_new_run:
            raise ValueError(
                "A run already exists for this claim with a different "
                "configuration. Supply a new --experiment_id and separate "
                "output directory to start an experiment."
            )

        run_id = str(uuid.uuid4())
        connection.execute(
            """
            INSERT INTO verification_runs (
                run_id, claim_id, run_status,
                adaptive_verification_enabled, started_at, configuration_json
            ) VALUES (?, ?, 'running', ?, ?, ?)
            """,
            (
                run_id,
                claim_id,
                int(bool(adaptive_verification_enabled)),
                _now(),
                _json(requested),
            ),
        )
    return {
        "claim_id": claim_id,
        "run_id": run_id,
        "run_status": "running",
        "resumed": False,
    }


def ensure_claim_run(
    source_event_id,
    claim_text,
    ground_truth_label,
    dataset_name,
    dataset_split,
    run_id=None,
    configuration=None,
    adaptive_verification_enabled=False,
    db_path=None,
):
    """Reuse a compatible JSON-carried run ID or create a new legacy run."""
    if run_id is None:
        return register_claim_and_run(
            source_event_id,
            claim_text,
            ground_truth_label,
            dataset_name,
            dataset_split,
            configuration=configuration,
            adaptive_verification_enabled=adaptive_verification_enabled,
            db_path=db_path,
        )
    with database_connection(db_path) as connection:
        claim_id = _claim_row(
            connection,
            source_event_id,
            claim_text,
            dataset_name,
            dataset_split,
            ground_truth_label,
        )
        existing = connection.execute(
            "SELECT claim_id FROM verification_runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if existing:
            if existing["claim_id"] != claim_id:
                raise ValueError("Run ID is already associated with another claim.")
            return {"claim_id": claim_id, "run_id": run_id}
        connection.execute(
            """
            INSERT INTO verification_runs (
                run_id, claim_id, run_status,
                adaptive_verification_enabled, started_at, configuration_json
            ) VALUES (?, ?, 'running', ?, ?, ?)
            """,
            (
                run_id,
                claim_id,
                int(bool(adaptive_verification_enabled)),
                _now(),
                _json(configuration or {}),
            ),
        )
    return {"claim_id": claim_id, "run_id": run_id}


def update_run_status(run_id, status, db_path=None, error_summary=None):
    valid_statuses = {
        "created",
        "running",
        "extraction_complete",
        "verification_complete",
        "completed",
        "failed",
    }
    if status not in valid_statuses:
        raise ValueError(f"Invalid verification run status: {status!r}.")
    completed_at = _now() if status in {"completed", "failed"} else None
    with database_connection(db_path) as connection:
        cursor = connection.execute(
            """
            UPDATE verification_runs
            SET run_status = ?,
                completed_at = CASE
                    WHEN ? = 'running' THEN NULL
                    ELSE COALESCE(?, completed_at)
                END,
                error_summary = CASE
                    WHEN ? = 'running' THEN NULL
                    ELSE ?
                END
            WHERE run_id = ?
            """,
            (
                status,
                status,
                completed_at,
                status,
                error_summary,
                run_id,
            ),
        )
        if cursor.rowcount != 1:
            raise KeyError(f"Unknown verification run ID: {run_id}")


def get_run_status(run_id, db_path=None):
    with database_connection(db_path) as connection:
        row = connection.execute(
            "SELECT run_status FROM verification_runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Unknown verification run ID: {run_id}")
        return row["run_status"]


def get_run_configuration(run_id, db_path=None):
    with database_connection(db_path) as connection:
        row = connection.execute(
            "SELECT configuration_json FROM verification_runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Unknown verification run ID: {run_id}")
        return json.loads(row["configuration_json"])


def _run_claim(connection, run_id):
    row = connection.execute(
        """
        SELECT r.claim_id
        FROM verification_runs AS r
        WHERE r.run_id = ?
        """,
        (run_id,),
    ).fetchone()
    if row is None:
        raise KeyError(f"Unknown verification run ID: {run_id}")
    return row["claim_id"]


def _report_values(report_result):
    report = report_result.get("report")
    if isinstance(report, dict):
        source = report
        content = report.get("content")
    else:
        source = report_result
        content = report
    if not isinstance(content, str):
        raise ValueError("Selected report must contain string report content.")
    report_index = report_result.get("report_index")
    if not isinstance(report_index, int) or isinstance(report_index, bool) or report_index <= 0:
        raise ValueError("Report index must be a positive integer.")
    return report_index, content, source


def _store_report(connection, claim_id, report_result):
    report_index, content, source = _report_values(report_result)
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    connection.execute(
        """
        INSERT INTO reports (
            claim_id, original_report_index, report_content, source_link,
            source_domain, content_hash, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(claim_id, original_report_index) DO NOTHING
        """,
        (
            claim_id,
            report_index,
            content,
            source.get("link"),
            source.get("domain"),
            digest,
            _now(),
        ),
    )
    row = connection.execute(
        """
        SELECT report_id, report_content, source_link, source_domain
        FROM reports WHERE claim_id = ? AND original_report_index = ?
        """,
        (claim_id, report_index),
    ).fetchone()
    if (
        row["report_content"] != content
        or row["source_link"] != source.get("link")
        or row["source_domain"] != source.get("domain")
    ):
        raise ValueError(
            f"Report index {report_index} conflicts with its existing claim record."
        )
    return row["report_id"], report_index, content, source


def _evidence_texts(report_result):
    evidence = report_result.get("evidence", [])
    if isinstance(evidence, str):
        evidence = [evidence] if evidence.strip() else []
    if not isinstance(evidence, list) or any(
        not isinstance(text, str) or not text.strip() for text in evidence
    ):
        raise ValueError("Extracted evidence must be a string or non-empty string list.")
    return evidence


def record_failed_report(
    run_id,
    report_index,
    attempt_count,
    error_type,
    error_summary,
    db_path=None,
):
    if (
        not isinstance(report_index, int)
        or isinstance(report_index, bool)
        or report_index <= 0
    ):
        raise ValueError("Failed report index must be a positive integer.")
    if (
        not isinstance(attempt_count, int)
        or isinstance(attempt_count, bool)
        or attempt_count <= 0
    ):
        raise ValueError("Failed report attempt count must be positive.")
    if not isinstance(error_type, str) or not error_type.strip():
        raise ValueError("Failed report error type is required.")
    if not isinstance(error_summary, str) or not error_summary.strip():
        raise ValueError("Failed report error summary is required.")
    with database_connection(db_path) as connection:
        _run_claim(connection, run_id)
        connection.execute(
            """
            INSERT INTO failed_reports (
                run_id, report_index, attempt_count, error_type,
                error_summary, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                report_index,
                attempt_count,
                error_type,
                error_summary,
                _now(),
            ),
        )


def record_failed_claim(run_id, stage, error_type, error_summary, db_path=None):
    if not isinstance(stage, str) or not stage.strip():
        raise ValueError("Failed claim stage is required.")
    if not isinstance(error_type, str) or not error_type.strip():
        raise ValueError("Failed claim error type is required.")
    if not isinstance(error_summary, str) or not error_summary.strip():
        raise ValueError("Failed claim error summary is required.")
    with database_connection(db_path) as connection:
        _run_claim(connection, run_id)
        connection.execute(
            """
            INSERT INTO failed_claims (
                run_id, stage, error_type, error_summary, created_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (run_id, stage, error_type, error_summary, _now()),
        )


def store_extraction_stage(
    run_id,
    report_results,
    selection_strategy="first",
    adaptive_round=0,
    complete=True,
    db_path=None,
):
    """Persist selected report provenance and extracted evidence atomically."""
    if not isinstance(report_results, list):
        raise ValueError("Report results must be a list.")
    adaptive_round = _validate_adaptive_round(adaptive_round)
    stored = []
    with database_connection(db_path) as connection:
        claim_id = _run_claim(connection, run_id)
        for report_result in report_results:
            report_id, report_index, content, source = _store_report(
                connection, claim_id, report_result
            )
            status = (
                "success"
                if str(report_result.get("have_evidence", "true")).lower()
                == "true"
                else "no_evidence"
            )
            relevance_score = report_result.get("relevance_score")
            connection.execute(
                """
                INSERT INTO run_reports (
                    run_id, report_id, adaptive_round, selection_strategy,
                    relevance_score, extraction_status, report_payload_json,
                    selected_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, report_id, adaptive_round) DO NOTHING
                """,
                (
                    run_id,
                    report_id,
                    adaptive_round,
                    selection_strategy,
                    relevance_score,
                    status,
                    _json(report_result),
                    _now(),
                ),
            )
            stored_payload = connection.execute(
                """
                SELECT report_payload_json FROM run_reports
                WHERE run_id = ? AND report_id = ? AND adaptive_round = ?
                """,
                (run_id, report_id, adaptive_round),
            ).fetchone()["report_payload_json"]
            serialized_payload = _json(report_result)
            if stored_payload is None:
                connection.execute(
                    """
                    UPDATE run_reports SET report_payload_json = ?
                    WHERE run_id = ? AND report_id = ? AND adaptive_round = ?
                    """,
                    (
                        serialized_payload,
                        run_id,
                        report_id,
                        adaptive_round,
                    ),
                )
            elif stored_payload != serialized_payload:
                raise ValueError(
                    f"Report {report_index} conflicts with its existing "
                    "run checkpoint."
                )
            evidence_texts = _evidence_texts(report_result)
            for ordinal, evidence_text in enumerate(evidence_texts, start=1):
                existing = connection.execute(
                    """
                    SELECT evidence_id, evidence_text
                    FROM evidence
                    WHERE run_id = ? AND report_id = ? AND adaptive_round = ?
                        AND evidence_ordinal = ?
                    """,
                    (run_id, report_id, adaptive_round, ordinal),
                ).fetchone()
                if existing:
                    if existing["evidence_text"] != evidence_text:
                        raise ValueError(
                            "Extracted evidence conflicts with its existing "
                            "run/report/cycle record."
                        )
                    evidence_id = existing["evidence_id"]
                else:
                    cursor = connection.execute(
                        """
                        INSERT INTO evidence (
                            run_id, report_id, adaptive_round,
                            evidence_ordinal, evidence_text,
                            extraction_status, created_at
                        ) VALUES (?, ?, ?, ?, ?, 'success', ?)
                        """,
                        (
                            run_id,
                            report_id,
                            adaptive_round,
                            ordinal,
                            evidence_text,
                            _now(),
                        ),
                    )
                    evidence_id = cursor.lastrowid
            stored.append({
                "report_id": report_id,
                "report_index": report_index,
                "adaptive_round": adaptive_round,
                "evidence_count": len(evidence_texts),
                "content_hash": hashlib.sha256(
                    content.encode("utf-8")
                ).hexdigest(),
                "source_domain": source.get("domain"),
                "source_link": source.get("link"),
            })
        if complete:
            connection.execute(
                """
                UPDATE verification_runs
                SET run_status = 'extraction_complete'
                WHERE run_id = ?
                  AND run_status IN (
                      'created', 'running', 'extraction_complete'
                  )
                """,
                (run_id,),
            )
    return stored


def _validate_adaptive_round(adaptive_round):
    """Validate and return a non-negative adaptive verification round."""
    if (
        not isinstance(adaptive_round, int)
        or isinstance(adaptive_round, bool)
        or adaptive_round < 0
    ):
        raise ValueError("Adaptive round must be a non-negative integer.")
    return adaptive_round


def _evidence_record_for_assessment(connection, run_id, evidence_item,
                                    adaptive_round):
    """Resolve evidence by stable report/ordinal identity when available."""
    adaptive_round = _validate_adaptive_round(adaptive_round)
    report_index = evidence_item.get("report_index")
    evidence_ordinal = evidence_item.get("evidence_ordinal")
    evidence_text = evidence_item.get("evidence_text")
    if (
        not isinstance(report_index, int)
        or isinstance(report_index, bool)
        or report_index <= 0
        or not isinstance(evidence_text, str)
        or not evidence_text.strip()
    ):
        raise ValueError(
            "Verification evidence must include a positive report index "
            "and non-empty evidence text."
        )

    if evidence_ordinal is not None:
        if (
            not isinstance(evidence_ordinal, int)
            or isinstance(evidence_ordinal, bool)
            or evidence_ordinal <= 0
        ):
            raise ValueError("Evidence ordinal must be a positive integer.")
        row = connection.execute(
            """
            SELECT e.evidence_id, e.evidence_text, e.evidence_ordinal
            FROM evidence AS e
            JOIN reports AS rp ON rp.report_id = e.report_id
            WHERE e.run_id = ?
              AND rp.original_report_index = ?
              AND e.adaptive_round = ?
              AND e.evidence_ordinal = ?
            """,
            (run_id, report_index, adaptive_round, evidence_ordinal),
        ).fetchone()
        if row is None:
            raise ValueError(
                f"Evidence identity report={report_index}, "
                f"ordinal={evidence_ordinal} was not stored before "
                f"verification cycle {adaptive_round}."
            )
        if row["evidence_text"] != evidence_text:
            raise ValueError(
                f"Evidence identity report={report_index}, "
                f"ordinal={evidence_ordinal} has conflicting text."
            )
        return row["evidence_id"]

    rows = connection.execute(
        """
        SELECT e.evidence_id, e.evidence_text
        FROM evidence AS e
        JOIN reports AS rp ON rp.report_id = e.report_id
        WHERE e.run_id = ?
          AND rp.original_report_index = ?
          AND e.adaptive_round = ?
        ORDER BY e.evidence_ordinal
        """,
        (run_id, report_index, adaptive_round),
    ).fetchall()
    normalized = " ".join(evidence_text.split()).casefold()
    matches = [
        row for row in rows
        if " ".join(row["evidence_text"].split()).casefold() == normalized
    ]
    if len(matches) == 1:
        return matches[0]["evidence_id"]
    if len(matches) > 1:
        raise ValueError(
            f"Evidence text is ambiguous for report index {report_index}; "
            "include evidence_ordinal."
        )

    raise ValueError(
        f"Evidence for report index {report_index} was not stored before "
        f"verification cycle {adaptive_round}."
    )


def store_verification_stage(
    run_id,
    evidence_items,
    assessments,
    contradictions=None,
    consistency_groups=None,
    verification_summary=None,
    verification_status="success",
    adaptive_round=0,
    db_path=None,
):
    if not isinstance(evidence_items, list) or not isinstance(assessments, list):
        raise ValueError("Verification evidence and assessments must be lists.")
    adaptive_round = _validate_adaptive_round(adaptive_round)
    if not isinstance(verification_status, str) or not verification_status.strip():
        raise ValueError("Verification status must be a non-empty string.")
    contradictions = contradictions or []
    consistency_groups = consistency_groups or []
    verification_summary = verification_summary or {}
    with database_connection(db_path) as connection:
        _run_claim(connection, run_id)
        by_index = {}
        for item in evidence_items:
            if not isinstance(item, dict):
                raise ValueError("Each verification evidence item must be an object.")
            evidence_index = item.get("evidence_index")
            if (
                not isinstance(evidence_index, int)
                or isinstance(evidence_index, bool)
                or evidence_index <= 0
            ):
                raise ValueError(
                    "Each verification evidence item must have a positive "
                    "integer evidence_index."
                )
            if evidence_index in by_index:
                raise ValueError(
                    f"Duplicate verification evidence index {evidence_index}."
                )
            by_index[evidence_index] = item

        for assessment in assessments:
            if not isinstance(assessment, dict):
                raise ValueError("Each verification assessment must be an object.")
            evidence_index = assessment.get("evidence_index")
            if (
                not isinstance(evidence_index, int)
                or isinstance(evidence_index, bool)
                or evidence_index <= 0
            ):
                raise ValueError(
                    "Verification assessment must reference a positive "
                    "integer evidence_index."
                )
            evidence_item = by_index.get(evidence_index)
            if evidence_item is None:
                raise ValueError(
                    "Verification assessment references missing evidence."
                )
            relevance = assessment.get("relevance")
            classification = assessment.get("classification")
            scope = assessment.get("scope")
            if relevance not in _RELEVANCE:
                raise ValueError(f"Invalid evidence relevance: {relevance!r}.")
            if classification not in _CLASSIFICATIONS:
                raise ValueError(
                    f"Invalid evidence classification: {classification!r}."
                )
            if scope not in _SCOPES:
                raise ValueError(f"Invalid evidence scope: {scope!r}.")
            evidence_id = _evidence_record_for_assessment(
                connection, run_id, evidence_item, adaptive_round
            )
            _insert_or_validate(
                connection,
                "verification_results",
                ("run_id", "evidence_id", "adaptive_round"),
                {
                    "run_id": run_id,
                    "evidence_id": evidence_id,
                    "adaptive_round": adaptive_round,
                    "evidence_index": evidence_index,
                    "relevance": relevance,
                    "classification": classification,
                    "scope": scope,
                    "explanation": assessment.get("explanation", ""),
                    "verification_status": assessment.get(
                        "verification_status", verification_status
                    ),
                    "created_at": _now(),
                },
            )
        assessment_indexes = [
            assessment.get("evidence_index")
            for assessment in assessments
            if isinstance(assessment, dict)
        ]
        if (
            len(assessment_indexes) != len(set(assessment_indexes))
            or set(by_index) != set(assessment_indexes)
        ):
            raise ValueError(
                "Verification must assess every supplied evidence item exactly once."
            )
        _insert_or_validate(
            connection,
            "verification_batches",
            ("run_id", "adaptive_round"),
            {
                "run_id": run_id,
                "adaptive_round": adaptive_round,
                "verification_status": verification_status,
                "summary_json": _json(verification_summary),
                "contradictions_json": _json(contradictions),
                "consistency_groups_json": _json(consistency_groups),
                "created_at": _now(),
            },
        )
        connection.execute(
            """
            UPDATE verification_runs SET run_status = 'verification_complete'
            WHERE run_id = ? AND run_status NOT IN ('completed', 'failed')
            """,
            (run_id,),
        )


def _get_row(connection, query, parameters=()):
    return [dict(row) for row in connection.execute(query, parameters).fetchall()]


def _decode_json_fields(records, fields):
    for record in records:
        for field in fields:
            value = record.get(field)
            if value is not None:
                record[field.removesuffix("_json")] = json.loads(value)
    return records


def get_claim(claim_id, db_path=None, dataset_name=None, dataset_split=None):
    with database_connection(db_path) as connection:
        if isinstance(claim_id, int):
            row = connection.execute(
                "SELECT * FROM claims WHERE claim_id = ?", (claim_id,)
            ).fetchone()
        else:
            query = "SELECT * FROM claims WHERE source_event_id = ?"
            parameters = [str(claim_id)]
            if dataset_name is not None:
                query += " AND dataset_name = ?"
                parameters.append(dataset_name)
            if dataset_split is not None:
                query += " AND dataset_split = ?"
                parameters.append(dataset_split)
            rows = connection.execute(query, parameters).fetchall()
            if len(rows) > 1:
                raise ValueError(
                    "Claim event ID is ambiguous; supply dataset and split."
                )
            row = rows[0] if rows else None
        return dict(row) if row else None


def _resolve_claim_id(connection, claim_id):
    if isinstance(claim_id, int):
        return claim_id
    rows = connection.execute(
        "SELECT claim_id FROM claims WHERE source_event_id = ?",
        (str(claim_id),),
    ).fetchall()
    if len(rows) > 1:
        raise ValueError(
            "Claim event ID is ambiguous; use the database claim_id."
        )
    return rows[0]["claim_id"] if rows else None


def get_reports(claim_id, db_path=None):
    with database_connection(db_path) as connection:
        resolved = _resolve_claim_id(connection, claim_id)
        if resolved is None:
            return []
        return _get_row(
            connection,
            """
            SELECT * FROM reports
            WHERE claim_id = ?
            ORDER BY original_report_index
            """,
            (resolved,),
        )


def get_reports_for_run(run_id, db_path=None):
    with database_connection(db_path) as connection:
        return _get_row(
            connection,
            """
            SELECT rp.*, rr.adaptive_round, rr.selection_strategy,
                   rr.relevance_score, rr.extraction_status, rr.selected_at
            FROM run_reports AS rr
            JOIN reports AS rp ON rp.report_id = rr.report_id
            WHERE rr.run_id = ?
            ORDER BY rr.adaptive_round, rp.original_report_index
            """,
            (run_id,),
        )


def get_extraction_results_for_run(run_id, db_path=None, adaptive_round=0):
    """Return report checkpoints and their stable, ordered evidence records."""
    adaptive_round = _validate_adaptive_round(adaptive_round)
    with database_connection(db_path) as connection:
        reports = _get_row(
            connection,
            """
            SELECT rp.*, rr.adaptive_round, rr.selection_strategy,
                   rr.relevance_score, rr.extraction_status,
                   rr.report_payload_json, rr.selected_at
            FROM run_reports AS rr
            JOIN reports AS rp ON rp.report_id = rr.report_id
            WHERE rr.run_id = ? AND rr.adaptive_round = ?
            ORDER BY rp.original_report_index
            """,
            (run_id, adaptive_round),
        )
        for report in reports:
            payload = report.pop("report_payload_json")
            report["report_payload"] = json.loads(payload) if payload else None
            report["evidence_records"] = _get_row(
                connection,
                """
                SELECT evidence_id, evidence_ordinal, evidence_text,
                       extraction_status
                FROM evidence
                WHERE run_id = ? AND report_id = ? AND adaptive_round = ?
                ORDER BY evidence_ordinal
                """,
                (run_id, report["report_id"], adaptive_round),
            )
        return reports


def get_verification_stage(run_id, db_path=None, adaptive_round=0):
    """Return a complete saved verification stage or None if absent."""
    adaptive_round = _validate_adaptive_round(adaptive_round)
    with database_connection(db_path) as connection:
        batch = connection.execute(
            """
            SELECT * FROM verification_batches
            WHERE run_id = ? AND adaptive_round = ?
            """,
            (run_id, adaptive_round),
        ).fetchone()
        if batch is None:
            return None

        evidence_rows = _get_row(
            connection,
            """
            SELECT e.evidence_id, e.evidence_ordinal, e.evidence_text,
                   e.extraction_status, rp.original_report_index,
                   rp.source_link, rp.source_domain
            FROM evidence AS e
            JOIN reports AS rp ON rp.report_id = e.report_id
            WHERE e.run_id = ? AND e.adaptive_round = ?
            ORDER BY rp.original_report_index, e.evidence_ordinal
            """,
            (run_id, adaptive_round),
        )
        assessments = _get_row(
            connection,
            """
            SELECT vr.*, e.evidence_ordinal, e.evidence_text,
                   rp.original_report_index, rp.source_link, rp.source_domain
            FROM verification_results AS vr
            JOIN evidence AS e ON e.evidence_id = vr.evidence_id
            JOIN reports AS rp ON rp.report_id = e.report_id
            WHERE vr.run_id = ? AND vr.adaptive_round = ?
            ORDER BY vr.evidence_index
            """,
            (run_id, adaptive_round),
        )
        expected_count = sum(
            row["extraction_status"] == "success" for row in evidence_rows
        )
        if len(assessments) != expected_count:
            raise RuntimeError(
                f"Saved verification for run {run_id} is incomplete: "
                f"{len(assessments)} assessments for {expected_count} evidence items."
            )

        for assessment in assessments:
            report_index = assessment.pop("original_report_index")
            assessment["report_index"] = report_index
            assessment["evidence_key"] = (
                f"{report_index}:{assessment['evidence_ordinal']}"
            )
        decoded_batch = dict(batch)
        _decode_json_fields(
            [decoded_batch],
            (
                "summary_json",
                "contradictions_json",
                "consistency_groups_json",
            ),
        )
        return {
            "verification_status": decoded_batch["verification_status"],
            "verification_summary": decoded_batch["summary"],
            "contradictions": decoded_batch["contradictions"],
            "consistency_groups": decoded_batch["consistency_groups"],
            "evidence_assessments": assessments,
            "evidence_identities": [
                {
                    "evidence_key": (
                        f"{row['original_report_index']}:{row['evidence_ordinal']}"
                    ),
                    "report_index": row["original_report_index"],
                    "evidence_ordinal": row["evidence_ordinal"],
                    "evidence_text": row["evidence_text"],
                }
                for row in evidence_rows
                if row["extraction_status"] == "success"
            ],
            "verified_evidence": [
                row["evidence_text"]
                for row in evidence_rows
                if row["extraction_status"] == "success"
            ],
        }


def get_verification_runs(claim_id, db_path=None):
    with database_connection(db_path) as connection:
        resolved = _resolve_claim_id(connection, claim_id)
        if resolved is None:
            return []
        return _get_row(
            connection,
            """
            SELECT * FROM verification_runs
            WHERE claim_id = ?
            ORDER BY started_at, run_id
            """,
            (resolved,),
        )


def get_evidence(run_id, db_path=None):
    with database_connection(db_path) as connection:
        return _get_row(
            connection,
            """
            SELECT e.*, rp.original_report_index, rp.source_link,
                   rp.source_domain
            FROM evidence AS e
            JOIN reports AS rp ON rp.report_id = e.report_id
            WHERE e.run_id = ?
            ORDER BY e.adaptive_round, rp.original_report_index,
                     e.evidence_ordinal
            """,
            (run_id,),
        )


def get_verification_results(run_id, db_path=None):
    with database_connection(db_path) as connection:
        results = _get_row(
            connection,
            """
            SELECT vr.*, e.evidence_text, rp.original_report_index,
                   rp.source_link, rp.source_domain
            FROM verification_results AS vr
            JOIN evidence AS e ON e.evidence_id = vr.evidence_id
            JOIN reports AS rp ON rp.report_id = e.report_id
            WHERE vr.run_id = ?
            ORDER BY vr.adaptive_round, vr.evidence_index
            """,
            (run_id,),
        )
        batches = _get_row(
            connection,
            """
            SELECT * FROM verification_batches
            WHERE run_id = ? ORDER BY adaptive_round
            """,
            (run_id,),
        )
        _decode_json_fields(
            batches,
            (
                "summary_json",
                "contradictions_json",
                "consistency_groups_json",
            ),
        )
        return {"assessments": results, "batches": batches}


def get_agent_responses(run_id, db_path=None, agent_name=None):
    query = "SELECT * FROM agent_responses WHERE run_id = ?"
    parameters = [run_id]
    if agent_name is not None:
        if agent_name not in _AGENTS:
            raise ValueError("agent_name must be P, M, or N.")
        query += " AND agent_name = ?"
        parameters.append(agent_name)
    query += " ORDER BY adaptive_round, response_round, agent_name"
    with database_connection(db_path) as connection:
        results = _get_row(connection, query, parameters)
        return _decode_json_fields(
            results,
            (
                "raw_class_probabilities",
                "calibrated_class_probabilities",
                "supporting_evidence_json",
                "refuting_evidence_json",
                "response_json",
            ),
        )


def get_synthesizer_history(run_id, db_path=None):
    with database_connection(db_path) as connection:
        results = _get_row(
            connection,
            """
            SELECT * FROM synthesizer_results WHERE run_id = ?
            ORDER BY adaptive_round, response_round
            """,
            (run_id,),
        )
        return _decode_json_fields(
            results,
            ("disagreement_analysis_json", "follow_up_agents_json"),
        )


def get_reassessment_history(run_id, db_path=None):
    with database_connection(db_path) as connection:
        return _get_row(
            connection,
            """
            SELECT * FROM reassessment_history WHERE run_id = ?
            ORDER BY adaptive_round, prediction_round, agent_name
            """,
            (run_id,),
        )


def get_final_predictions(run_id, db_path=None):
    with database_connection(db_path) as connection:
        results = _get_row(
            connection,
            """
            SELECT * FROM final_predictions WHERE run_id = ?
            ORDER BY adaptive_round
            """,
            (run_id,),
        )
        return _decode_json_fields(
            results,
            ("evidence_references_json", "finalizer_response_json"),
        )


def get_latest_final_prediction(run_id, db_path=None):
    predictions = get_final_predictions(run_id, db_path)
    return predictions[-1] if predictions else None


def get_confidence_scores(run_id, db_path=None):
    with database_connection(db_path) as connection:
        results = _get_row(
            connection,
            """
            SELECT * FROM confidence_scores WHERE run_id = ?
            ORDER BY adaptive_round
            """,
            (run_id,),
        )
        return _decode_json_fields(
            results,
            (
                "scoring_weights_json",
                "evidence_strength_components_json",
                "score_payload_json",
            ),
        )


def get_adaptive_history(run_id, db_path=None):
    with database_connection(db_path) as connection:
        results = _get_row(
            connection,
            """
            SELECT * FROM adaptive_history WHERE run_id = ?
            ORDER BY adaptive_round
            """,
            (run_id,),
        )
        return _decode_json_fields(
            results,
            (
                "trigger_reasons_json",
                "original_queries_json",
                "reformulated_queries_json",
                "retrieved_report_indices_json",
                "newly_extracted_evidence_json",
                "history_payload_json",
            ),
        )


def _canonical_agent(agent):
    if not isinstance(agent, str) or agent.strip().upper() not in _AGENTS:
        raise ValueError("Agent name must be P, M, or N.")
    return agent.strip().upper()


def _insert_or_validate(connection, table, unique_fields, values):
    """Make repeated snapshot writes idempotent without overwriting history."""
    where_clause = " AND ".join(f"{field} = ?" for field in unique_fields)
    existing = connection.execute(
        f"SELECT * FROM {table} WHERE {where_clause}",
        tuple(values[field] for field in unique_fields),
    ).fetchone()
    if existing is not None:
        mutable_values = {
            key: value
            for key, value in values.items()
            if key not in {"created_at", *unique_fields}
        }
        if any(existing[key] != value for key, value in mutable_values.items()):
            raise ValueError(
                f"Conflicting duplicate history record for {table}."
            )
        return False
    columns = ", ".join(values)
    placeholders = ", ".join("?" for _ in values)
    connection.execute(
        f"INSERT INTO {table} ({columns}) VALUES ({placeholders})",
        tuple(values.values()),
    )
    return True


def _store_confidence(connection, run_id, cycle, assessment):
    if not isinstance(assessment, dict):
        return
    agreement = assessment.get("agent_agreement", {})
    averages = assessment.get("average_agent_confidence", {})
    strength = assessment.get("evidence_strength", {})
    _insert_or_validate(
        connection,
        "confidence_scores",
        ("run_id", "adaptive_round"),
        {
            "run_id": run_id,
            "adaptive_round": cycle,
            "agent_agreement": (
                agreement.get("score") if isinstance(agreement, dict) else None
            ),
            "raw_average_agent_confidence": (
                averages.get("raw") if isinstance(averages, dict) else None
            ),
            "calibrated_average_agent_confidence": (
                averages.get("calibrated")
                if isinstance(averages, dict)
                else None
            ),
            "selected_average_agent_confidence": (
                averages.get("selected") if isinstance(averages, dict) else None
            ),
            "evidence_strength": (
                strength.get("score") if isinstance(strength, dict) else None
            ),
            "reliability_score": assessment.get("reliability_score"),
            "reliability_category": assessment.get("reliability_category"),
            "scoring_weights_json": _json(assessment.get("weights", {})),
            "evidence_strength_components_json": _json(
                strength.get("components", {})
                if isinstance(strength, dict)
                else {}
            ),
            "calibration_status": assessment.get(
                "calibration_status", "not_fitted"
            ),
            "scoring_status": assessment.get("score_status", "incomplete"),
            "score_payload_json": _json(assessment),
            "created_at": _now(),
        },
    )


def _insert_agent_response(connection, run_id, cycle, response_round,
                           role, response, reliability):
    role = _canonical_agent(role)
    if not isinstance(response, dict):
        raise ValueError("Agent response must be a JSON object.")
    prediction = _prediction(response.get("prediction"))
    scores = (
        reliability.get("agent_scores", {})
        if isinstance(reliability, dict)
        else {}
    )
    role_score = scores.get(role, {}) if isinstance(scores, dict) else {}
    calibrated = (
        role_score.get("calibrated_probabilities")
        if isinstance(role_score, dict)
        else None
    )
    _insert_or_validate(
        connection,
        "agent_responses",
        ("run_id", "agent_name", "adaptive_round", "response_round"),
        {
            "run_id": run_id,
            "agent_name": role,
            "prediction": prediction,
            "adaptive_round": cycle,
            "response_round": response_round,
            "raw_class_probabilities": (
                _json(response["class_probabilities"])
                if response.get("class_probabilities") is not None
                else None
            ),
            "calibrated_class_probabilities": (
                _json(calibrated) if calibrated is not None else None
            ),
            "reasoning": response.get("reasoning", ""),
            "supporting_evidence_json": _json(
                response.get("supporting_evidence", [])
            ),
            "refuting_evidence_json": _json(
                response.get("refuting_evidence", [])
            ),
            "response_json": _json(response),
            "response_status": "success",
            "created_at": _now(),
        },
    )


def store_prediction_stage(
    run_id,
    prediction_data,
    complete=False,
    db_path=None,
    output_payload=None,
):
    """Persist agent, synthesizer, reassessment, final and scoring history."""
    if not isinstance(prediction_data, dict):
        raise ValueError("Prediction output must be a JSON object.")
    with database_connection(db_path) as connection:
        _run_claim(connection, run_id)
        rounds = prediction_data.get("round_history", [])
        if not isinstance(rounds, list):
            raise ValueError("Prediction round history must be a list.")
        initial_reliability = prediction_data.get(
            "initial_reliability_assessment",
            prediction_data.get("reliability_assessment", {}),
        )
        cycle_reliability = {0: initial_reliability}
        adaptive_summary = prediction_data.get("adaptive_verification", {})
        adaptive_records = (
            adaptive_summary.get("history", [])
            if isinstance(adaptive_summary, dict)
            else []
        )
        if not isinstance(adaptive_records, list):
            raise ValueError("Adaptive history must be a list.")
        for record in adaptive_records:
            if isinstance(record, dict):
                cycle = record.get("adaptive_round")
                if isinstance(cycle, int) and isinstance(
                    record.get("reliability_assessment"), dict
                ):
                    cycle_reliability[cycle] = record["reliability_assessment"]

        for entry in rounds:
            if not isinstance(entry, dict):
                continue
            cycle = entry.get("adaptive_cycle", 0)
            if not isinstance(cycle, int) or cycle < 0:
                raise ValueError("Adaptive cycle number must be non-negative.")
            response_round = entry.get("round", 1)
            if not isinstance(response_round, int) or response_round <= 0:
                raise ValueError("Prediction response round must be positive.")
            reliability = cycle_reliability.get(cycle, initial_reliability)
            role = entry.get("agent")
            response = entry.get("response")
            if role in _AGENTS and isinstance(response, dict):
                _insert_agent_response(
                    connection,
                    run_id,
                    cycle,
                    response_round,
                    role,
                    response,
                    reliability,
                )
                original = entry.get("original_prediction")
                revised = entry.get("revised_prediction")
                if original is not None and revised is not None:
                    _insert_or_validate(
                        connection,
                        "reassessment_history",
                        (
                            "run_id",
                            "adaptive_round",
                            "prediction_round",
                            "agent_name",
                        ),
                        {
                            "run_id": run_id,
                            "adaptive_round": cycle,
                            "prediction_round": response_round,
                            "agent_name": role,
                            "original_prediction": _prediction(original),
                            "revised_prediction": _prediction(revised),
                            "reassessment_explanation": entry.get(
                                "reassessment_explanation", ""
                            ),
                            "synthesizer_feedback": entry.get(
                                "synthesizer_feedback", ""
                            ),
                            "created_at": _now(),
                        },
                    )
            analysis = entry.get("synthesizer")
            if isinstance(analysis, dict):
                follow_up_agents = analysis.get(
                    "agents_involved",
                    list(
                        analysis.get("reassessment_instructions", {}).keys()
                    ),
                )
                _insert_or_validate(
                    connection,
                    "synthesizer_results",
                    ("run_id", "adaptive_round", "response_round"),
                    {
                        "run_id": run_id,
                        "adaptive_round": cycle,
                        "response_round": response_round,
                        "disagreement_detected": int(
                            bool(analysis.get("disagreement_exists"))
                        ),
                        "disagreement_analysis_json": _json(analysis),
                        "feedback": analysis.get("feedback", ""),
                        "follow_up_agents_json": _json(follow_up_agents),
                        "created_at": _now(),
                    },
                )

        finalizer_response = prediction_data.get(
            "initial_finalizer_response",
            prediction_data.get("finalizer_response"),
        )
        if isinstance(finalizer_response, dict):
            prediction = _prediction(finalizer_response.get("prediction"))
            evidence_refs = {
                "supporting_evidence": finalizer_response.get(
                    "supporting_evidence", []
                ),
                "refuting_evidence": finalizer_response.get(
                    "refuting_evidence", []
                ),
            }
            _insert_or_validate(
                connection,
                "final_predictions",
                ("run_id", "adaptive_round"),
                {
                    "run_id": run_id,
                    "adaptive_round": 0,
                    "prediction_round": max(
                        (
                            entry.get("round", 1)
                            for entry in rounds
                            if isinstance(entry, dict)
                            and entry.get("adaptive_cycle", 0) == 0
                        ),
                        default=1,
                    ),
                    "prediction": prediction,
                    "justification": finalizer_response.get("reasoning", ""),
                    "evidence_references_json": _json(evidence_refs),
                    "finalizer_response_json": _json(finalizer_response),
                    "created_at": _now(),
                },
            )
        _store_confidence(connection, run_id, 0, initial_reliability)

        for record in adaptive_records:
            if not isinstance(record, dict):
                continue
            cycle = record.get("adaptive_round")
            if not isinstance(cycle, int) or cycle <= 0:
                continue
            cycle_rel = record.get("reliability_assessment")
            if isinstance(cycle_rel, dict):
                cycle_reliability[cycle] = cycle_rel
            cycle_finalizer = record.get("finalizer_response")
            if isinstance(cycle_finalizer, dict):
                _insert_or_validate(
                    connection,
                    "final_predictions",
                    ("run_id", "adaptive_round"),
                    {
                        "run_id": run_id,
                        "adaptive_round": cycle,
                        "prediction_round": max(
                            (
                                entry.get("round", 1)
                                for entry in rounds
                                if isinstance(entry, dict)
                                and entry.get("adaptive_cycle") == cycle
                            ),
                            default=1,
                        ),
                        "prediction": _prediction(
                            cycle_finalizer.get("prediction")
                        ),
                        "justification": cycle_finalizer.get("reasoning", ""),
                        "evidence_references_json": _json({
                            "supporting_evidence": cycle_finalizer.get(
                                "supporting_evidence", []
                            ),
                            "refuting_evidence": cycle_finalizer.get(
                                "refuting_evidence", []
                            ),
                        }),
                        "finalizer_response_json": _json(cycle_finalizer),
                        "created_at": _now(),
                    },
                )
            _store_confidence(connection, run_id, cycle, cycle_rel)
            _insert_or_validate(
                connection,
                "adaptive_history",
                ("run_id", "adaptive_round"),
                {
                    "run_id": run_id,
                    "adaptive_round": cycle,
                    "trigger_reasons_json": _json(record.get("trigger", {})),
                    "original_queries_json": _json(record.get("original_query")),
                    "reformulated_queries_json": _json(
                        record.get("reformulated_queries", [])
                    ),
                    "retrieved_report_indices_json": _json(
                        record.get("newly_retrieved_report_indices", [])
                    ),
                    "newly_extracted_evidence_json": _json(
                        record.get("newly_extracted_evidence", [])
                    ),
                    "verification_status": record.get(
                        "verification_status", "unknown"
                    ),
                    "previous_reliability_score": record.get(
                        "previous_reliability_score"
                    ),
                    "updated_reliability_score": record.get(
                        "updated_reliability_score"
                    ),
                    "stopping_decision": int(
                        bool(record.get("stop_decision", False))
                    ),
                    "stopping_reason": record.get("stop_reason", "unknown"),
                    "execution_status": record.get("execution_status", "unknown"),
                    "history_payload_json": _json(record),
                    "created_at": _now(),
                },
            )

        if complete:
            completed_payload = (
                prediction_data if output_payload is None else output_payload
            )
            if not isinstance(completed_payload, dict):
                raise ValueError(
                    "Completed prediction output must be a JSON object."
                )
            _insert_or_validate(
                connection,
                "prediction_outputs",
                ("run_id",),
                {
                    "run_id": run_id,
                    "payload_json": _json(completed_payload),
                    "created_at": _now(),
                },
            )
            connection.execute(
                """
                UPDATE verification_runs
                SET run_status = 'completed', completed_at = ?, error_summary = NULL
                WHERE run_id = ?
                """,
                (_now(), run_id),
            )


def get_prediction_output(run_id, db_path=None):
    """Return the immutable completed prediction JSON checkpoint, if present."""
    with database_connection(db_path) as connection:
        row = connection.execute(
            """
            SELECT payload_json FROM prediction_outputs
            WHERE run_id = ?
            """,
            (run_id,),
        ).fetchone()
        return json.loads(row["payload_json"]) if row else None


def get_complete_verification_history(run_id, db_path=None):
    """Return all run history as one JSON-serializable object."""
    with database_connection(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM verification_runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Unknown verification run ID: {run_id}")
        run = dict(row)
        run["configuration"] = json.loads(run.pop("configuration_json"))
        claim_row = connection.execute(
            "SELECT * FROM claims WHERE claim_id = ?", (run["claim_id"],)
        ).fetchone()
        claim = dict(claim_row)
        reports = _get_row(
            connection,
            """
            SELECT rp.*, rr.adaptive_round, rr.selection_strategy,
                   rr.relevance_score, rr.extraction_status, rr.selected_at
            FROM run_reports AS rr
            JOIN reports AS rp ON rp.report_id = rr.report_id
            WHERE rr.run_id = ?
            ORDER BY rr.adaptive_round, rp.original_report_index
            """,
            (run_id,),
        )
        evidence = _get_row(
            connection,
            """
            SELECT e.*, rp.original_report_index, rp.source_link,
                   rp.source_domain
            FROM evidence AS e
            JOIN reports AS rp ON rp.report_id = e.report_id
            WHERE e.run_id = ?
            ORDER BY e.adaptive_round, rp.original_report_index,
                     e.evidence_ordinal
            """,
            (run_id,),
        )
        assessments = _get_row(
            connection,
            """
            SELECT vr.*, e.evidence_text, rp.original_report_index,
                   rp.source_link, rp.source_domain
            FROM verification_results AS vr
            JOIN evidence AS e ON e.evidence_id = vr.evidence_id
            JOIN reports AS rp ON rp.report_id = e.report_id
            WHERE vr.run_id = ?
            ORDER BY vr.adaptive_round, vr.evidence_index
            """,
            (run_id,),
        )
        batches = _get_row(
            connection,
            "SELECT * FROM verification_batches WHERE run_id = ? ORDER BY adaptive_round",
            (run_id,),
        )
        _decode_json_fields(
            batches,
            ("summary_json", "contradictions_json", "consistency_groups_json"),
        )
    return {
        "claim": claim,
        "run": run,
        "reports": reports,
        "evidence": evidence,
        "verification": {
            "assessments": assessments,
            "batches": batches,
        },
        "agent_responses": get_agent_responses(run_id, db_path),
        "synthesizer_history": get_synthesizer_history(run_id, db_path),
        "reassessment_history": get_reassessment_history(run_id, db_path),
        "final_predictions": get_final_predictions(run_id, db_path),
        "confidence_scores": get_confidence_scores(run_id, db_path),
        "adaptive_history": get_adaptive_history(run_id, db_path),
    }


def get_history_for_claim(claim_id, db_path=None, dataset_name=None,
                          dataset_split=None):
    claim = get_claim(
        claim_id,
        db_path,
        dataset_name=dataset_name,
        dataset_split=dataset_split,
    )
    if claim is None:
        return None
    return {
        "claim": claim,
        "verification_runs": [
            get_complete_verification_history(run["run_id"], db_path)
            for run in get_verification_runs(claim["claim_id"], db_path)
        ],
    }


def _insert_verified_assessments_for_output(
    run_id,
    evidence_items,
    verification_output,
    adaptive_round,
    db_path,
):
    store_verification_stage(
        run_id,
        evidence_items,
        verification_output.get("evidence_assessments", []),
        verification_output.get("contradictions", []),
        verification_output.get("consistency_groups", []),
        verification_output.get("verification_summary", {}),
        verification_output.get("verification_status", "success"),
        adaptive_round,
        db_path,
    )
