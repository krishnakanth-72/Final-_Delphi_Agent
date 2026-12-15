# Delphi Agent

Delphi Agent is a staged, LLM-assisted fact-checking pipeline for the RAWFC
dataset. It extracts evidence, verifies the evidence, produces a claim
prediction, and evaluates the predictions.

## Requirements

- Python 3.10 or newer
- A Cerebras API key with access to one of the configured models
- The RAWFC dataset in `dataset/RAWFC`

Dependencies are declared in `requirements.txt` for pip.

## Installation

### pip

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Configuration

Set the API key before running the LLM stages:

```powershell
$env:CEREBRAS_API_KEY = "YOUR_API_KEY_HERE"
```

The default model is `qwen-3.8-27b`. The configured Cerebras models are
`qwen-3.8-27b`, `gpt-oss-120b`, and `inkling-2-small`; select another model
with `--model_name`. Cerebras' OpenAI-compatible endpoint is used through
AutoGen, so the Cerebras SDK is not required.

## Running the pipeline

For a fresh Windows laptop, use the complete setup and execution sequence in
[`commands_complete_setup.txt`](commands_complete_setup.txt):

1. Evidence extraction
2. Evidence verification
3. Claim prediction
4. Evaluation

Run the commands from the repository root. The first three stages call the
configured API and write JSON files below `results/`. Evidence extraction uses
deterministic batches; pass `--start_index` and `--max_claims` to select a
specific consecutive range without repeating claims. Evidence verification
processes all extraction results, and prediction processes all verification
results in sorted order.

Malformed or semantically invalid extraction and verification responses are
retried up to three times, with validation feedback included in each retry.
Failed reports and claims are recorded separately, and processing continues
with remaining claims. Evidence extraction checkpoints each completed report
in SQLite; rerunning the same configuration resumes from those checkpoints and
restores missing JSON outputs when the saved records are sufficient. Completed
verification results are likewise reused rather than regenerated. Runs with a
different configuration require an explicit `--experiment_id`, which isolates
both the run history and stage output directories. Each stage prints counts of
completed, resumed, failed, and retried claims.

Evidence extraction defaults to the original first-K report selection in
dataset order (`K=5`). BM25 ranking remains available as an optional
experimental strategy. The top-K count can be changed with `--top_k`.

You can also run an individual stage:

```powershell
python evidence_extraction.py --dataset RAWFC --task test --start_index 0 --max_claims 50
# Optional BM25 ranking; --top_k defaults to 5 for either strategy.
python evidence_extraction.py --dataset RAWFC --task test --selection_strategy bm25
# Either strategy supports a custom selection limit.
python evidence_extraction.py --dataset RAWFC --task test --top_k 10
python evidence_extraction.py --dataset RAWFC --task test --selection_strategy bm25 --top_k 10
python evidence_verifier.py --dataset RAWFC --task test
python get_predition.py --dataset RAWFC --task test
python evaluation.py
```

For an intentionally separate extraction/verification experiment, use the same
experiment ID in both stages:

```powershell
python evidence_extraction.py --dataset RAWFC --task test --selection_strategy bm25 --experiment_id bm25
python evidence_verifier.py --dataset RAWFC --task test --experiment_id bm25
```

### SQLite run history

The extraction, verification, and prediction stages persist their structured
claim history to SQLite by default, while continuing to write the existing
JSON stage outputs. The default database is `database/delphi_agent.db`.
Each claim execution gets a unique `run_id`, carried through the JSON files
between stages. Claims, source reports, extracted evidence, verification
assessments, agent and Synthesizer responses, Finalizer predictions,
reliability scores, and adaptive-cycle history are stored with their
provenance.

Use the same database path for every stage when overriding the default:

```powershell
python evidence_extraction.py --dataset RAWFC --task test --db_path .\database\experiment.db
python evidence_verifier.py --dataset RAWFC --task test --db_path .\database\experiment.db
python get_predition.py --dataset RAWFC --task test --db_path .\database\experiment.db
```

The database API initializes or checks the schema with
`database.initialize_database(path)` and retrieves a complete serialized run
with `database.get_complete_verification_history(run_id, path)`. To look up
all runs for a claim, use `database.get_history_for_claim(claim_id, path)`.
Schema version changes must use an additive migration; initialization refuses
unsupported or incomplete schemas rather than dropping existing data. Back up
the database using SQLite's backup API (or a consistent SQLite-aware backup
tool), especially while write-ahead logging is active. The database, WAL, and
shared-memory files are excluded from version control.

### Evidence verification output

The verifier evaluates every non-empty extracted evidence string independently
using only the supplied claim and text. It records relevance
(`RELEVANT`/`IRRELEVANT`/`UNCERTAIN`), classification
(`SUPPORTS`/`REFUTES`/`NEUTRAL`/`INSUFFICIENT`), scope
(`FULL`/`PARTIAL`/`UNCLEAR`), an evidence-grounded explanation, and source
fields that were present in the extraction result. Contradictions are reported
as pairs of evidence indices with their source references; they are not resolved
into a claim verdict.

Verification JSON retains the legacy `verified_evidence` list of original
extracted strings for compatibility and adds `evidence_assessments`,
`verification_summary`, `contradictions`, `consistency_groups`, and
`verification_status`. Consistency groups identify corroborating reports or
partial support for different claim components. The fact-checking stage
displays the structured assessments when available and continues to accept
older verification files. Claims with no extracted evidence are recorded as `no_evidence` without an
LLM request. Provider/API failures are recorded as failures; they are not
reclassified as insufficient evidence.

### Multi-agent claim prediction

The prediction stage runs Fact Checkers P, M, and N independently against the
same claim and verified evidence. Each response must identify its role and
include a True/Half/False prediction, reasoning, limitations, and supporting
and refuting evidence references. References are checked against the supplied
evidence catalog and its verified classifications; invented evidence indices
or incorrect report indices stop processing.

The Synthesizer reviews differences in predictions, evidence use, reasoning,
coverage, and unsupported shared conclusions. It can provide role-specific
reassessment instructions; only the named agents are rerun. The process is
capped at three prediction rounds. The Finalizer decides from the evidence and
agent reasoning, not by majority vote, and its own evidence references are
validated. Prediction JSON retains the `prediction` and `justification` fields
used by evaluation, and also records the latest agent responses, round history,
Synthesizer analysis, and validated Finalizer response.

Deterministic mocked tests cover structured responses, citation validation,
selective reassessment, the three-round cap, and the complete extraction-to-
evaluation flow. No live API quality or paid end-to-end execution has been
verified by those tests.

### Confidence and reliability scoring

Fact Checkers P, M, and N now request a `class_probabilities` object with
exactly `True`, `Half`, and `False`. Values must be finite probabilities in
`[0, 1]`, sum to one, and assign a maximum probability to the response's
prediction. These are uncalibrated model estimates, not verified probabilities
of correctness. The system derives each agent's raw confidence from the
probability of its predicted class. If a valid legacy response omits
probabilities, the prediction is retained but confidence and the complete
reliability score are marked unavailable; invalid supplied distributions fail
validation.

The additional `reliability_assessment` output does not replace or alter the
Finalizer's `prediction`. Its signals are calculated as follows:

- **Agent agreement:** count of agents predicting the modal label divided by
  the number with valid predictions. The three individual predictions and
  unanimity state remain in the result.
- **Average confidence:** arithmetic mean of the three predicted-class
  confidences. The raw mean is retained. A calibrated mean is selected only
  when train-fitted temperatures are available for all three agents; otherwise
  the raw mean is used and marked uncalibrated. A missing agent confidence
  prevents a complete reliability score.
- **Evidence strength:** `direct evidence coverage × scope quality × report
  breadth × evidence consistency`. Coverage is the share of relevant report
  groups containing successful SUPPORTS/REFUTES assessments; scope is the
  mean group scope (`FULL=1`, `PARTIAL=0.5`, `UNCLEAR=0`); breadth is the
  number of direct report groups divided by a configurable saturation of
  three, capped at one; consistency is one minus the share of possible
  support/refute group pairs recorded as contradictory. NEUTRAL and INSUFFICIENT
  assessments do not count as direct evidence. Duplicate indices are grouped
  before counting breadth. Unknown source provenance is surfaced as a
  limitation, and report indices are not proof that sources are independent.
  Failed or incomplete verification yields unavailable evidence strength,
  rather than being treated as weak evidence. No-evidence cases explicitly
  recorded by the verifier receive evidence strength zero.
- **Composite reliability index:** `R = w_A × agreement + w_C × selected
  confidence + w_E × evidence strength`. Initially all weights are `1/3`,
  explicitly provisional and not experimentally optimal. A complete score is
  required; otherwise `reliability_score` and its category are null with an
  explanatory `score_status`. The score is a heuristic index, not a calibrated
  probability of correctness.
- **Categories:** provisional `LOW < 0.50`, `MEDIUM` from `0.50` to below
  `0.75`, and `HIGH` from `0.75` onward. Both thresholds are recorded and may
  be supplied through a scoring configuration. They are not validation-tuned
  in the absence of real prediction records.

When genuine agent outputs are available, fit one temperature parameter per
agent using the train split and tune composite weights using the validation
split only. The fitting command requires 30 records per agent by default:

```powershell
python confidence_scoring.py fit-calibration `
  --split train `
  --prediction_dir results/prediction/RAWFC/train `
  --dataset_dir dataset/RAWFC/train `
  --output_file results/calibration/RAWFC_temperature.json

python confidence_scoring.py optimize-weights `
  --split val `
  --prediction_dir results/prediction/RAWFC/val `
  --dataset_dir dataset/RAWFC/val `
  --output_file results/calibration/RAWFC_scoring_config.json

python confidence_scoring.py optimize-thresholds `
  --split val `
  --prediction_dir results/prediction/RAWFC/val `
  --dataset_dir dataset/RAWFC/val `
  --output_file results/calibration/RAWFC_thresholds.json

python get_predition.py --dataset RAWFC --task test `
  --calibration_file results/calibration/RAWFC_temperature.json `
  --scoring_config results/calibration/RAWFC_scoring_config.json `
  --thresholds_file results/calibration/RAWFC_thresholds.json
```

Calibration minimizes multiclass negative log-likelihood on training records.
ECE uses ten equal-width confidence bins (empty bins are ignored and
confidence `1.0` is included in the final bin); the multiclass Brier score is
the mean per-example sum of squared class-probability errors. Weight tuning is
a deterministic non-negative grid search, constrained to weights summing to
one, minimizing squared error against final-prediction correctness on
validation records. The fitting command refuses non-train calibration data;
both tuning commands refuse non-validation data. Weight search minimizes
validation squared error against final-prediction correctness. Threshold
selection maximizes the observed HIGH-minus-LOW correctness gap subject to
non-decreasing LOW/MEDIUM/HIGH correctness and minimum bucket sizes. These
validation procedures are model-selection heuristics and are not claims of
scientifically optimal parameters. No parameters are tuned on the test split.

`evaluation.py` keeps prediction metrics separate and reports per-agent raw
and, when fitted, calibrated ECE and multiclass Brier scores, plus agreement,
confidence, evidence-strength, reliability-index and category summaries. The
un-calibrated composite index is reported only as an index, with observed
category accuracy—not as a probability. To write raw/calibrated per-agent
reliability diagrams as dependency-free SVG files, run:

```powershell
python evaluation.py --reliability_diagram_dir results/evaluation/diagrams
```

The repository currently has 1,612 train, 200 validation, and 200 test RAWFC
claims but no saved prediction records for those splits. Therefore the
calibrator, validation-selected weights, and empirical thresholds have not
been fitted; no empirical confidence or reliability result is claimed.
Constructed deterministic tests validate the calculations only and are not
reported as model-performance results.

The RAWFC test split provides sentence-level `is_evidence` and `is_repeat`
annotations, but these do not label whether a sentence supports or refutes the
claim. They therefore do not justify quantitative support/refutation metrics.
The verifier's classification behavior is covered by deterministic constructed
cases; live LLM classification quality has not been evaluated without API
access.

### Bounded adaptive verification (RAWFC)

Adaptive verification is an opt-in extension of prediction. It is enabled with
`--adaptive_verification` and uses only unused reports already associated with
the same claim in the local RAWFC split. It does not call a web search service
or change the claim. Deterministic query variants target prediction
disagreement, verifier-reported contradictions, partial/unclear coverage, and
missing information; the existing BM25 ranker prioritizes candidates within
that fixed report pool. Previously used report indices and their detected
duplicate members are excluded. Selected reports retain original indices and
available source metadata.

Each adaptive cycle extracts and verifies additional report evidence together
with the prior verified evidence, then re-runs the existing fact-checkers,
Synthesizer, Finalizer, and Phase 5 reliability calculation. Adaptive cycles
are separate from the existing maximum of three prediction rounds. The
default adaptive limit is two cycles, with up to three additional reports per
cycle. These limits can be changed with `--max_adaptive_rounds` and
`--adaptive_top_k`. The default trigger threshold is a reliability index below
`0.50`; agent disagreement, contradictions, mostly neutral/insufficient
evidence, partial/unclear scope, or unavailable structured assessments can
also trigger a cycle. The reliability index is still a provisional heuristic,
not a probability of correctness.

The output includes adaptive-cycle history, queries, original report indices,
extracted and verified evidence, updated predictions, reliability score and
component deltas, and stop/failure reasons. Processing stops when the
reliability target is reached, evidence/disagreement conditions resolve, there
are no unused reports or meaningful new evidence, an operational step fails,
or the adaptive-cycle limit is reached. An extraction, verification,
reassessment, or scoring failure is recorded and does not replace the last
successfully finalized prediction.

Example (additional model/API calls may be made; no paid or live run is part
of the offline test suite):

```powershell
python get_predition.py --dataset RAWFC --task test --adaptive_verification
# Optional bounds/threshold overrides:
python get_predition.py --dataset RAWFC --task test --adaptive_verification `
  --max_adaptive_rounds 1 --adaptive_top_k 2 `
  --adaptive_reliability_threshold 0.45
```

Adaptive verification has deterministic mocked tests only. No live retrieval
or LLM quality, external search coverage, or empirical accuracy improvement is
claimed.

Compare first-five and ranked top-five selection using RAWFC's sentence-level
`is_evidence` annotations (offline; no API calls):

```powershell
python report_ranking.py --dataset_dir dataset/RAWFC/test --top_k 5
```

On the current RAWFC test split, the reported comparison across 200 claims
found first-five Precision@5/Recall@5 of 0.8300/0.3711 and BM25 top-five
scores of 0.7770/0.3491. BM25 performed worse than the original first-five
method in this experiment; do not interpret it as a retrieval improvement.
Relevance is assigned to a report when at least one of its sentence-level
`is_evidence` annotations is `1`. For BM25 duplicate groups, a selected group
counts as a precision hit if any member report is annotated as relevant; all
annotated source report indices in a selected duplicate group count toward
recall. Precision uses K as its denominator. On the evaluated split all 200
claims have annotations and at least five reports, and BM25 returns at least
five unique reports for each, so both methods use the same Precision@5
denominator.

The ranker collapsed 72 report instances across the full candidate sets:
41 had matching raw text ignoring surrounding whitespace and case, 11 more
had identical normalized tokens (normalization also removes punctuation and
stopwords), and 20 more crossed the ranker's 0.8 five-token shingle Jaccard
threshold. Inspection of representative pairs found copied or syndicated
content across different sources. The detector compares report text, not
publisher identity, and keeps original report indices and available source
fields. This is an automated near-duplicate signal, not a human-verified count
of genuinely identical articles.

Each extracted report retains its original source fields and one-based source
`report_index`. The first-K selector marks detected near-duplicates among the
selected reports without dropping them; BM25 collapses detected duplicate
groups for selection and retains their original indices and source metadata.
Evidence scoring groups the duplicate indices before measuring report breadth.
RAWFC records currently expose report content, link, domain, and sentence-level
evidence annotations; the extractor does not invent titles, dates, or report
IDs that are not present.

To evaluate a different prediction directory or dataset, update the paths at
the top of `evaluation.py`.

## Tests

Run the deterministic unit and mocked pipeline tests without making API calls:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Project layout

```text
dataset/RAWFC/       RAWFC train, validation, and test data
prompt/              LLM system prompts
results/             Generated extraction, verification, and prediction JSON
evidence_extraction.py
evidence_verifier.py
adaptive_verification.py
get_predition.py
evaluation.py
```

## Notes

- Do not commit API keys. `.env` files are ignored by Git.
- Generated result files can be removed and regenerated with the cleanup
  commands in [`commands_complete_setup.txt`](commands_complete_setup.txt).
- The RAWFC dataset is described in
  [`dataset/RAWFC/README.MD`](dataset/RAWFC/README.MD).
#   F i n a l - _ D e l p h i _ A g e n t  
 