import io
import json
import sys
import unittest
import urllib.error
from io import StringIO
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from genoma_llm.classroom import (
    GeminiAPIError,
    GeminiTutor,
    LearningSession,
)
from genoma_llm.dashboard import DashboardState


def lesson_response():
    return {
        "title": "Introdução",
        "explanation": "Uma explicação didática.",
        "key_points": ["Ponto A", "Ponto B", "Ponto C"],
        "questions": [
            {
                "id": f"q{index}",
                "question": f"Questão {index}?",
                "reference_answer": f"Resposta {index}",
                "rubric": "Explica o conceito corretamente.",
            }
            for index in range(1, 6)
        ],
    }


class FakeTutor:
    model = "gemini-test"
    primary_model = "gemini-test"

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def generate_json(self, system_instruction, prompt, response_schema):
        self.prompts.append((system_instruction, prompt, response_schema))
        return self.responses.pop(0)


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, _limit):
        return self.payload


class GeminiTutorTests(unittest.TestCase):
    def test_api_key_is_sent_in_header_not_url_and_json_is_parsed(self):
        payload = {
            "status": "completed",
            "steps": [{
                "type": "model_output",
                "content": [{"type": "text", "text": '{"ok": true}'}],
            }],
        }
        tutor = GeminiTutor("private-api-key", "gemini-example")
        with patch(
            "urllib.request.urlopen",
            return_value=FakeResponse(json.dumps(payload).encode("utf-8")),
        ) as open_url:
            result = tutor.generate_json("system", "prompt", {"type": "object"})

        request = open_url.call_args.args[0]
        request_body = json.loads(request.data)
        self.assertEqual(result, {"ok": True})
        self.assertEqual(request.get_header("X-goog-api-key"), "private-api-key")
        self.assertEqual(request.get_header("Api-revision"), "2026-05-20")
        self.assertNotIn("private-api-key", request.full_url)
        self.assertEqual(request.full_url, (
            "https://generativelanguage.googleapis.com/v1beta/interactions"
        ))
        self.assertFalse(request_body["store"])
        self.assertEqual(request_body["input"], "prompt")
        self.assertEqual(request_body["system_instruction"], "system")
        self.assertEqual(request_body["generation_config"]["max_output_tokens"], 4096)
        self.assertEqual(
            request_body["response_format"]["schema"], {"type": "object"}
        )

    def test_primary_uses_flash_lite_fallback_order(self):
        response_body = {
            "status": "completed",
            "steps": [{
                "type": "model_output",
                "content": [{"type": "text", "text": '{"ok": true}'}],
            }],
        }
        requests = []

        def respond(request, timeout):
            requests.append(json.loads(request.data)["model"])
            if len(requests) < 3:
                raise urllib.error.HTTPError(
                    request.full_url, 404, "model unavailable", {}, io.BytesIO()
                )
            return FakeResponse(json.dumps(response_body).encode("utf-8"))

        tutor = GeminiTutor("key")
        with patch("urllib.request.urlopen", side_effect=respond):
            result = tutor.generate_json("system", "prompt", {"type": "object"})

        self.assertEqual(result, {"ok": True})
        self.assertEqual(requests, [
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-2.5-flash-lite",
        ])
        self.assertEqual(tutor.model, "gemini-2.5-flash-lite")

    def test_invalid_key_model_and_provider_json_are_rejected(self):
        with self.assertRaises(ValueError):
            GeminiTutor("", "gemini-example")
        with self.assertRaises(ValueError):
            GeminiTutor("key", "not-a-gemini-model")

        tutor = GeminiTutor("key")
        with patch(
            "urllib.request.urlopen",
            return_value=FakeResponse(b'{"status": "completed", "steps": []}'),
        ):
            with self.assertRaises(GeminiAPIError):
                tutor.generate_json("system", "prompt", {"type": "object"})

    def test_provider_auth_error_does_not_expose_response_body(self):
        tutor = GeminiTutor("private-api-key")
        error = urllib.error.HTTPError(
            "https://example.test", 401, "denied", {}, io.BytesIO(b"private-api-key")
        )
        with patch("urllib.request.urlopen", side_effect=error) as open_url:
            with self.assertRaises(GeminiAPIError) as raised:
                tutor.generate_json("system", "prompt", {"type": "object"})
        self.assertNotIn("private-api-key", str(raised.exception))
        self.assertEqual(open_url.call_count, 1)


class LearningSessionTests(unittest.TestCase):
    def test_passed_assessment_advances_and_hides_answer_key(self):
        grading = {
            "results": [
                {"score": 100 if index < 4 else 0, "feedback": "Revisar."}
                for index in range(5)
            ],
        }
        tutor = FakeTutor([lesson_response(), grading])
        session = LearningSession("biologia", 1, tutor)
        lesson = session.generate_lesson("Trecho local com fonte.")

        self.assertEqual(len(lesson["questions"]), 5)
        self.assertNotIn("reference_answer", json.dumps(lesson))
        self.assertNotIn("Resposta 1", json.dumps(session.snapshot()))
        outcome = session.assess(["resposta"] * 5)

        self.assertEqual(outcome["score"], 80)
        self.assertTrue(outcome["passed"])
        self.assertTrue(outcome["completed"])
        self.assertEqual(outcome["current_level"], 1)

    def test_failed_assessment_keeps_level_and_adapts_retry(self):
        grading = {
            "results": [
                {"score": 100 if index < 3 else 0, "feedback": "Reforce o tema."}
                for index in range(5)
            ],
        }
        tutor = FakeTutor([lesson_response(), grading, lesson_response()])
        session = LearningSession("matemática", 3, tutor)
        session.generate_lesson()
        outcome = session.assess(["resposta"] * 5)
        self.assertEqual(outcome["score"], 60)
        self.assertFalse(outcome["passed"])
        self.assertEqual(outcome["current_level"], 1)

        session.generate_lesson()
        self.assertIn("Reforce o tema.", tutor.prompts[-1][1])

    def test_invalid_answers_do_not_call_grader(self):
        tutor = FakeTutor([lesson_response()])
        session = LearningSession("história", 2, tutor)
        session.generate_lesson()
        with self.assertRaises(ValueError):
            session.assess(["resposta"])
        with self.assertRaises(ValueError):
            session.assess([""] * 5)
        self.assertEqual(len(tutor.prompts), 1)

    def test_invalid_grading_scores_do_not_advance(self):
        tutor = FakeTutor([
            lesson_response(),
            {"results": [{"score": True, "feedback": "Inválido."}] * 5},
        ])
        session = LearningSession("ciência", 2, tutor)
        session.generate_lesson()
        with self.assertRaises(GeminiAPIError):
            session.assess(["resposta"] * 5)
        self.assertEqual(session.snapshot()["level"], 1)
        self.assertTrue(session.snapshot()["awaiting_assessment"])

    def test_dashboard_keeps_key_out_of_status_and_terminal_events(self):
        state = DashboardState()
        state.model = object()
        terminal = StringIO()
        tutor = FakeTutor([
            lesson_response(),
            {"results": [
                {"score": 80, "feedback": "Resposta adequada."}
                for _ in range(5)
            ]},
        ])
        with (
            patch("genoma_llm.dashboard.GeminiTutor",
                  return_value=tutor),
            patch.object(state, "_classroom_context",
                         return_value="Trecho de referência."),
            patch.object(state, "_generate_response",
                         return_value={"response": "Resposta da Maria."}) as generate,
            redirect_stdout(terminal),
        ):
            result = state.start_classroom({
                "api_key": "private-api-key",
                "model": "gemini-test",
                "topic": "biologia",
                "target_level": 1,
            })

        exposed = json.dumps({
            "course": result["course"],
            "events": state.read_events(0),
            "terminal": terminal.getvalue(),
        })
        self.assertNotIn("private-api-key", exposed)
        self.assertNotIn("reference_answer", json.dumps(result))
        self.assertEqual(generate.call_count, 5)
        self.assertTrue(result["assessment"]["passed"])
        self.assertEqual(
            result["assessment"]["results"][0]["answer"], "Resposta da Maria."
        )
        self.assertIn("Resposta da Maria.", tutor.prompts[-1][1])
        self.assertNotIn("Resposta manual", tutor.prompts[-1][1])
        with redirect_stdout(terminal):
            state.stop_classroom()

    def test_classroom_requires_a_loaded_local_maria_checkpoint(self):
        state = DashboardState()
        with patch("genoma_llm.dashboard.GeminiTutor",
                   return_value=FakeTutor([])):
            with self.assertRaisesRegex(RuntimeError, "checkpoint local da Maria"):
                state.start_classroom({
                    "api_key": "test-key",
                    "model": "gemini-test",
                    "topic": "ciência",
                    "target_level": 1,
                })

    def test_failed_maria_response_keeps_lesson_available_for_retry(self):
        state = DashboardState()
        state.model = object()
        terminal = StringIO()
        with (
            patch("genoma_llm.dashboard.GeminiTutor",
                  return_value=FakeTutor([lesson_response()])),
            patch.object(state, "_classroom_context", return_value=""),
            patch.object(state, "_generate_response",
                         side_effect=RuntimeError("Geração local falhou.")),
            redirect_stdout(terminal),
        ):
            with self.assertRaisesRegex(RuntimeError, "Geração local falhou"):
                state.start_classroom({
                    "api_key": "test-key",
                    "model": "gemini-test",
                    "topic": "ciência",
                    "target_level": 1,
                })

        course = state.classroom.snapshot()
        self.assertTrue(course["awaiting_assessment"])
        self.assertFalse(course["generating"])
        self.assertEqual(len(course["lesson"]["questions"]), 5)
        self.assertIn("sessão foi mantida para nova tentativa",
                      terminal.getvalue())
        with redirect_stdout(terminal):
            state.stop_classroom()


if __name__ == "__main__":
    unittest.main()
