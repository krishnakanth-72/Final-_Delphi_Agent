import json
import os
from http.server import HTTPServer
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import DEFAULT, patch

import web_app
from web_app import RequestValidationError, validate_request


class ValidateRequestTests(unittest.TestCase):
    def test_quick_check_can_run_without_sources(self):
        request = validate_request({
            "mode": "quick",
            "claim": "A test claim.",
        })

        self.assertEqual(request["mode"], "quick")
        self.assertEqual(request["claim"], "A test claim.")
        self.assertEqual(request["sources"], [])

    def test_rejects_non_string_mode(self):
        with self.assertRaisesRegex(RequestValidationError, "Choose"):
            validate_request({
                "mode": [],
                "claim": "A test claim.",
            })

    def test_pipeline_can_search_without_pasted_sources(self):
        request = validate_request({
            "mode": "pipeline",
            "claim": "A test claim.",
        })

        self.assertEqual(request["sources"], [])

    def test_pipeline_accepts_source_metadata_and_trims_text(self):
        request = validate_request({
            "mode": "pipeline",
            "claim": " A test claim. ",
            "sources": [{
                "name": " Test publisher ",
                "link": " https://example.test/article ",
                "content": " Article text. ",
            }],
        })

        self.assertEqual(request["claim"], "A test claim.")
        self.assertEqual(request["sources"][0]["name"], "Test publisher")
        self.assertEqual(request["sources"][0]["link"], "https://example.test/article")
        self.assertEqual(request["sources"][0]["content"], "Article text.")

    def test_pipeline_rejects_empty_source_text(self):
        with self.assertRaisesRegex(
            RequestValidationError,
            "Paste article text",
        ):
            validate_request({
                "mode": "pipeline",
                "claim": "A test claim.",
                "sources": [{"content": "  "}],
            })

    def test_pipeline_connects_existing_stages_for_custom_sources(self):
        evidence_items = [{
            "evidence_index": 1,
            "evidence_text": "The source evidence.",
        }]
        verification = {
            "verified_evidence": ["The source evidence."],
            "evidence_assessments": [{
                "evidence_index": 1,
                "evidence_text": "The source evidence.",
                "classification": "SUPPORTS",
            }],
            "contradictions": [],
            "consistency_groups": [],
            "verification_summary": {"supporting_evidence_items": 1},
            "verification_status": "success",
        }
        prediction_run = {
            "latest_responses": {"P": {}, "M": {}, "N": {}},
            "synthesizer_analysis": {},
            "round_history": [],
        }
        finalizer_response = {
            "agent": "Finalizer",
            "prediction": "True",
            "reasoning": "Supported by the supplied source.",
            "limitations": [],
        }

        with patch.multiple(
            web_app,
            _get_llm_config=DEFAULT,
            search_web_sources=DEFAULT,
            PromptHandler=DEFAULT,
            _make_assistant=DEFAULT,
            _make_proxy=DEFAULT,
            extract_selected_report=DEFAULT,
            collect_evidence_items=DEFAULT,
            verify_evidence_items=DEFAULT,
            run_fact_checking_rounds=DEFAULT,
            finalize_prediction=DEFAULT,
        ) as mocks:
            mocks["PromptHandler"].return_value.handle_prompt.side_effect = (
                lambda name: name
            )
            mocks["search_web_sources"].return_value = [{
                "title": "Web source",
                "url": "https://example.test/web",
                "content": "Web source text.",
                "content_kind": "full_text",
                "snippet": "Web source excerpt.",
                "score": 0.9,
                "truncated": False,
            }]
            mocks["_make_assistant"].return_value = object()
            mocks["_make_proxy"].return_value = object()
            mocks["extract_selected_report"].side_effect = (
                lambda selected, *_args: {
                    "report_index": selected["report_index"],
                    "report": selected["report"]["content"],
                    "domain": selected["report"].get("domain", ""),
                    "link": selected["report"].get("link", ""),
                    "source_kind": selected["report"]["source_kind"],
                    "source_text_kind": selected["report"]["source_text_kind"],
                    "search_excerpt": selected["report"].get(
                        "search_excerpt",
                        "",
                    ),
                    "source_truncated": selected["report"].get(
                        "source_truncated",
                        False,
                    ),
                    "have_evidence": "true",
                    "evidence": ["The source evidence."],
                }
            )
            mocks["collect_evidence_items"].return_value = evidence_items
            mocks["verify_evidence_items"].return_value = verification
            mocks["run_fact_checking_rounds"].return_value = prediction_run
            mocks["finalize_prediction"].return_value = finalizer_response

            result = web_app._run_pipeline({
                "mode": "pipeline",
                "claim": "A test claim.",
                "sources": [{
                    "name": "Example source",
                    "link": "https://example.test/article",
                    "content": "Source article text.",
                }],
            })

        prediction_item = mocks["run_fact_checking_rounds"].call_args.args[0]
        self.assertNotIn("label", prediction_item)
        mocks["search_web_sources"].assert_called_once_with(
            "A test claim.",
            max_results=3,
        )
        self.assertEqual(result["search"]["provider"], "Tavily")
        self.assertEqual(result["search"]["sources"][0]["title"], "Web source")
        self.assertEqual(len(result["extraction"]), 2)
        self.assertEqual(result["extraction"][0]["have_evidence"], "true")
        self.assertEqual(result["extraction"][0]["source_kind"], "web_search")
        self.assertEqual(result["extraction"][1]["source_kind"], "user_supplied")
        self.assertEqual(
            result["extraction"][1]["source_link"],
            "https://example.test/article",
        )
        self.assertIs(result["verification"], verification)
        self.assertIs(result["prediction"]["final"], finalizer_response)


class TavilySearchTests(unittest.TestCase):
    class FakeResponse:
        def __init__(self, payload):
            self.payload = json.dumps(payload).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            return self.payload

    def test_search_uses_full_text_and_keeps_source_provenance(self):
        response = self.FakeResponse({
            "results": [{
                "title": "Example article",
                "url": "https://example.test/article",
                "content": "Relevant search excerpt.",
                "raw_content": "Full source article text.",
                "score": 0.91,
            }],
        })
        with patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"}), patch(
            "web_app.urlopen",
            return_value=response,
        ) as urlopen_mock:
            sources = web_app.search_web_sources("A test claim.", max_results=1)

        request = urlopen_mock.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        self.assertEqual(payload["query"], "A test claim.")
        self.assertEqual(payload["include_raw_content"], "text")
        self.assertEqual(sources[0]["content"], "Full source article text.")
        self.assertEqual(sources[0]["content_kind"], "full_text")
        self.assertEqual(sources[0]["snippet"], "Relevant search excerpt.")

    def test_search_requires_server_side_api_key(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "TAVILY_API_KEY"):
                web_app.search_web_sources("A test claim.", max_results=1)

    def test_search_uses_excerpt_when_full_text_is_unavailable(self):
        response = self.FakeResponse({
            "results": [{
                "title": "Excerpt article",
                "url": "https://example.test/excerpt",
                "content": "Relevant excerpt only.",
                "raw_content": "",
            }],
        })
        with patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"}), patch(
            "web_app.urlopen",
            return_value=response,
        ):
            sources = web_app.search_web_sources("A test claim.", max_results=1)

        self.assertEqual(sources[0]["content"], "Relevant excerpt only.")
        self.assertEqual(sources[0]["content_kind"], "search_excerpt")

    def test_search_fails_clearly_when_no_result_has_usable_text(self):
        response = self.FakeResponse({"results": []})
        with patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"}), patch(
            "web_app.urlopen",
            return_value=response,
        ):
            with self.assertRaisesRegex(ValueError, "no usable article text"):
                web_app.search_web_sources("A test claim.", max_results=1)


class HandlerErrorTests(unittest.TestCase):
    def test_unexpected_check_errors_return_json(self):
        server = HTTPServer(("127.0.0.1", 0), web_app.DelphiAgentHandler)
        thread = Thread(target=server.handle_request)
        request = Request(
            f"http://127.0.0.1:{server.server_port}/api/check",
            data=json.dumps({
                "mode": "quick",
                "claim": "A test claim.",
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with patch(
            "web_app.run_check",
            side_effect=LookupError("unexpected test failure"),
        ), patch("web_app.traceback.print_exc"):
            thread.start()
            try:
                with self.assertRaises(HTTPError) as response:
                    urlopen(request, timeout=3)
                self.assertEqual(response.exception.code, 500)
                payload = json.loads(response.exception.read().decode("utf-8"))
                self.assertIn("Check the terminal", payload["error"])
            finally:
                thread.join(timeout=3)
                server.server_close()


if __name__ == "__main__":
    unittest.main()
