import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from genoma_llm.dashboard import (build_chat_prompt, build_command,
                                  hidden_neuron_count, read_corpus_status,
                                  DashboardState)
from genoma_llm.semantic_agent import SemanticAgent
from run_dialogue import dialogue_text


class DashboardCommandTests(unittest.TestCase):
    def test_chat_can_use_semantic_layer_without_neural_generation(self):
        state = DashboardState()
        state.model = object()
        state.shape = SimpleNamespace(n_layer=3)
        state.semantic_agent = SemanticAgent(use_fallback=False)

        result = state.chat({
            "messages": [{"role": "user", "content": "O pinguim voa?"}],
            "semantic": True,
        })

        self.assertEqual(result["route"], "semantico")
        self.assertEqual(result["intent"], "pergunta_relacao")
        self.assertIn("não voa", result["response"])
        self.assertEqual(result["generated_tokens"], 0)

    def test_chat_rejects_non_boolean_semantic_mode(self):
        state = DashboardState()
        with self.assertRaises(ValueError):
            state.chat({"messages": [{"role": "user", "content": "Oi"}],
                        "semantic": "true"})

    def test_training_resumes_the_selected_body_without_shell(self):
        command = build_command("train", {
            "preset": "metade",
            "checkpoint": "checkpoint-experiencia.pt",
        })

        self.assertEqual(command[1:3], ["run_v4.py", "--preset"])
        checkpoint_index = command.index("--checkpoint")
        self.assertEqual(command[checkpoint_index + 1], str(
            Path("data") / "checkpoint-experiencia.pt"
        ))
        self.assertIn("--manter-corpo", command)

    def test_training_can_create_initial_body_without_checkpoint(self):
        command = build_command("train", {"preset": "leve", "new": True})

        self.assertEqual(command[1], "run_v4.py")
        self.assertIn("--novo", command)
        self.assertNotIn("--manter-corpo", command)
        self.assertNotIn("--checkpoint", command)
        with self.assertRaises(ValueError):
            build_command("train", {"preset": "leve", "new": "sim"})

    def test_experience_and_dialogue_accept_a_selected_checkpoint(self):
        experience = build_command("experience", {
            "preset": "metade",
            "checkpoint": "checkpoint-metade.pt",
            "rounds": 2,
        })
        dialogue = build_command("dialogue", {
            "preset": "leve",
            "checkpoint": "checkpoint-leve.pt",
            "steps": 100,
        })

        self.assertEqual(experience[1], "run_experience.py")
        self.assertEqual(experience[experience.index("--checkpoint") + 1], (
            str(Path("data") / "checkpoint-metade.pt")
        ))
        self.assertEqual(experience[experience.index("--saida") + 1], (
            str(Path("data") / "checkpoint-metade.pt")
        ))
        self.assertEqual(dialogue[1], "run_dialogue.py")
        self.assertEqual(dialogue[dialogue.index("--saida") + 1], (
            str(Path("data") / "checkpoint-leve.pt")
        ))

    def test_semantic_command_writes_v4_and_v5_outputs(self):
        v4 = build_command("semantic", {
            "preset": "metade",
            "checkpoint": "checkpoint-dialogo.pt",
            "steps": 150,
            "examples": 1200,
        })
        self.assertEqual(v4[1], "run_semantic.py")
        self.assertEqual(v4[v4.index("--checkpoint") + 1], (
            str(Path("data") / "checkpoint-dialogo.pt")
        ))
        self.assertEqual(v4[v4.index("--saida") + 1], (
            str(Path("data") / "checkpoint-dialogo.pt")
        ))
        self.assertEqual(v4[v4.index("--passos") + 1], "150")
        self.assertEqual(v4[v4.index("--exemplos") + 1], "1200")

        v5 = build_command("semantic", {
            "preset": "metade",
            "checkpoint": "checkpoint-v5-grown.pt",
        })
        self.assertEqual(v5[v5.index("--saida") + 1], (
            str(Path("data") / "checkpoint-v5-grown.pt")
        ))

    def test_semantic_command_rejects_untrusted_checkpoint(self):
        with self.assertRaises(ValueError):
            build_command("semantic", {
                "preset": "metade",
                "checkpoint": "..\\outside.pt",
            })
        with self.assertRaises(ValueError):
            build_command("semantic", {
                "preset": "metade",
                "checkpoint": "checkpoint-v5.pt",
                "steps": 0,
            })

    def test_v5_commands_build_safe_arguments(self):
        train = build_command("train_v5", {
            "checkpoint": "checkpoint-v5.pt",
            "budget_mib": 32,
            "steps": 200,
            "token_budget": 8192,
            "resume": True,
        })
        self.assertEqual(train[1], "run_v5.py")
        self.assertIn("--resume", train)
        self.assertEqual(train[train.index("--budget-mib") + 1], "32")
        self.assertEqual(train[train.index("--checkpoint") + 1],
                         str(Path("data") / "checkpoint-v5.pt"))

        evolve = build_command("evolve_v5", {
            "population": 4, "generations": 2, "steps": 50,
            "budget_mib": 8,
            "semantic_examples": 128, "semantic_cases": 12,
            "semantic_weight": 2.0,
        })
        self.assertEqual(evolve[1], "run_evolve_v5.py")
        self.assertEqual(evolve[evolve.index("--geracoes") + 1], "2")
        self.assertEqual(
            evolve[evolve.index("--exemplos-semanticos") + 1], "128")
        self.assertEqual(
            evolve[evolve.index("--casos-semanticos") + 1], "12")
        self.assertEqual(
            evolve[evolve.index("--peso-semantica") + 1], "2.0")

        grow = build_command("grow", {
            "checkpoint": "checkpoint-v5.pt",
            "add_layers": 3, "add_experts": 1, "add_context": 256,
        })
        self.assertEqual(grow[1], "run_grow.py")
        self.assertEqual(grow[grow.index("--out") + 1],
                         str(Path("data") / "checkpoint-v5-grown.pt"))
        self.assertIn("--add-layers", grow)

        moe = build_command("grow", {
            "checkpoint": "checkpoint-v5.pt",
            "moe_experts": 16, "moe_topk": 2,
        })
        self.assertEqual(moe[moe.index("--moe-experts") + 1], "16")
        self.assertEqual(moe[moe.index("--moe-topk") + 1], "2")

        cycle = build_command("grow_train", {
            "checkpoint": "checkpoint-v5.pt",
            "moe_experts": 8, "steps": 300,
        })
        self.assertEqual(cycle[1], "run_grow_train.py")
        self.assertEqual(cycle[cycle.index("--moe-experts") + 1], "8")
        self.assertEqual(cycle[cycle.index("--steps") + 1], "300")

    def test_v5_commands_reject_untrusted_names(self):
        for action, payload in (
            ("train_v5", {"checkpoint": "..\\outside.pt"}),
            ("train_v5", {"genome": "../segredo.json"}),
            ("grow", {"checkpoint": "checkpoint-v4.pt"}),
            ("grow", {"out": "checkpoint-outside.pt"}),
            ("evolve_v5", {"population": 1000}),
            ("evolve_v5", {"semantic_cases": 84}),
            ("evolve_v5", {"semantic_examples": 0}),
        ):
            with self.subTest(action=action):
                with self.assertRaises(ValueError):
                    build_command(action, payload)
        with self.assertRaises(ValueError):
            build_command("train_v5", {"novo": True, "resume": True})

    def test_commands_reject_unbounded_or_untrusted_parameters(self):
        cases = (
            ("train", {"checkpoint": "..\\outside.pt"}),
            ("evolve", {"population": 100000}),
            ("curriculum", {"exercises": True}),
            ("dialogue", {"preset": ["metade"]}),
        )
        for action, payload in cases:
            with self.subTest(action=action):
                with self.assertRaises(ValueError):
                    build_command(action, payload)

    def test_forage_commands_cover_initial_acquisition(self):
        curation = build_command("forage", {
            "mode": "curadoria", "source": "wikipedia", "limit": 20,
        })
        self.assertEqual(curation[1], "run_forage.py")
        self.assertIn("--curadoria", curation)
        self.assertEqual(curation[curation.index("--limite") + 1], "20")
        self.assertEqual(curation[curation.index("--fonte") + 1], "wikipedia")

        gutenberg = build_command("forage", {
            "mode": "gutenberg", "limit": 5,
        })
        self.assertIn("--gutenberg", gutenberg)
        self.assertNotIn("--fonte", gutenberg)

        titles = build_command("forage", {
            "mode": "titulos", "source": "wikibooks",
            "titles": "Lógica; DNA", "limit": 3,
        })
        self.assertEqual(titles[titles.index("--titulos") + 1], "Lógica; DNA")
        self.assertEqual(titles[titles.index("--fonte") + 1], "wikibooks")

        search = build_command("forage", {
            "mode": "busca", "query": "fotossíntese", "limit": 4,
        })
        self.assertEqual(search[search.index("--busca") + 1], "fotossíntese")

        dump = build_command("forage", {
            "mode": "dump", "limit": 50_000_000,
        })
        self.assertEqual(dump[1], "run_dump.py")
        self.assertEqual(
            dump[dump.index("--limite-caracteres") + 1], "50000000")

    def test_forage_local_file_command_checks_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "livro.txt"
            path.write_text("conteúdo confiável para estudo.",
                            encoding="utf-8")
            command = build_command("forage", {
                "mode": "arquivo", "path": str(path), "title": "Livro",
                "license": "CC BY 4.0", "author": "Autora",
            })
            self.assertEqual(command[command.index("--arquivo") + 1], str(path))
            self.assertEqual(command[command.index("--titulo") + 1], "Livro")
            self.assertEqual(command[command.index("--licenca") + 1],
                             "CC BY 4.0")
            self.assertEqual(command[command.index("--autor") + 1], "Autora")
            self.assertEqual(
                command[command.index("--min-caracteres") + 1], "200")

        with self.assertRaises(FileNotFoundError):
            build_command("forage", {
                "mode": "arquivo", "path": "nao-existe.txt",
                "title": "Livro", "license": "CC BY 4.0",
            })

    def test_forage_rejects_invalid_parameters(self):
        cases = (
            {"mode": "outro"},
            {"mode": "curadoria", "limit": 0},
            {"mode": "curadoria", "source": "invalido"},
            {"mode": "titulos", "titles": "   "},
            {"mode": "busca", "query": "x" * 201},
            {"mode": "dump", "limit": 999},
        )
        for payload in cases:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    build_command("forage", payload)

    def test_read_corpus_status_summarizes_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.jsonl"
            entries = [
                {"pageid": 1, "title": "DNA", "chars": 100,
                 "retrieved_at": "2026-01-01T00:00:00+00:00"},
                {"pageid": 2, "title": "Dom Casmurro", "chars": 300,
                 "source": "gutenberg.org",
                 "retrieved_at": "2026-01-02T00:00:00+00:00"},
            ]
            manifest.write_text(
                "\n".join(json.dumps(entry) for entry in entries) + "\n",
                encoding="utf-8")
            summary = read_corpus_status(manifest)

            self.assertEqual(summary["texts"], 2)
            self.assertEqual(summary["chars"], 400)
            self.assertEqual(summary["sources"][0]["source"], "gutenberg.org")
            self.assertEqual(summary["sources"][1]["source"],
                             "pt.wikipedia.org")
            self.assertEqual(summary["recent"][0]["title"], "Dom Casmurro")
            self.assertEqual(len(summary["recent"]), 2)
            self.assertIsNotNone(summary["updated_at"])

            empty = read_corpus_status(Path(directory) / "missing.jsonl")
            self.assertEqual(empty["texts"], 0)
            self.assertEqual(empty["sources"], [])

    def test_ui_exposes_acquisition_steps_and_workflow(self):
        html = (Path(__file__).parent.parent / "ui" / "index.html").read_text(
            encoding="utf-8")
        for marker in (
            'id="corpusTexts"',
            'id="recentAcquisitions"',
            'id="checkpointHint"',
            'id="trainButton"',
            'data-action="experience" data-requires-checkpoint="true"',
            'data-action="semantic" data-requires-checkpoint="true"',
            'id="semanticCheckpoint"',
            'data-action="forage" data-mode="dump"',
            'data-action="forage" data-mode="curadoria"',
            'data-action="forage" data-mode="gutenberg"',
            'data-action="forage" data-mode="titulos"',
            'data-action="forage" data-mode="busca"',
            'data-action="forage" data-mode="arquivo"',
            'id="useSemantic"',
            'id="skillList"',
            'id="skillTestForm"',
            'id="skillChoice"',
            'id="geminiApiKey"',
            'id="classroomTopic"',
            'id="classroomTarget"',
            'id="classroomApiDelay"',
            'id="classroomQuestions"',
            'id="classroomHistory"',
            'id="v5SemanticExamples"',
            'id="v5SemanticCases"',
            'id="v5SemanticWeight"',
            "Maria ${String(course.model_version).toUpperCase()}",
            "Aprendizado acumulado",
            "checkpoint atualizado mais recentemente é destacado",
            "Prática recursiva",
            "Maria responder e avaliar",
            'value="gemini-3.5-flash-lite"',
            "3.1 e 2.5 Flash Lite",
            '"/api/classroom/assessment"',
        ):
            self.assertIn(marker, html)
        self.assertNotIn('id="classroomAssessmentForm"', html)
        self.assertNotIn('id="classroomAssessButton"', html)

    def test_neuron_counter_uses_hidden_transformer_width(self):
        shape = SimpleNamespace(n_layer=4, d_model=64, ffn_dim=192)

        self.assertEqual(hidden_neuron_count(shape), 1024)

    def test_dialogue_examples_match_the_chat_prompt_format(self):
        text = dialogue_text(random.Random(1), count=5)

        self.assertIn("Usuário: Problema:", text)
        self.assertIn("\nMaria: ", text)

    def test_chat_prompt_builds_dialogue_and_maria_start(self):
        self.assertEqual(
            build_chat_prompt([{"role": "user", "content": " Oi! "}]),
            "Usuário: Oi!\nMaria:",
        )
        self.assertEqual(
            build_chat_prompt([
                {"role": "user", "content": "Oi!"},
                {"role": "assistant", "content": "Olá!"},
                {"role": "user", "content": "Tudo bem?"},
            ]),
            "Usuário: Oi!\nMaria: Olá!\nUsuário: Tudo bem?\nMaria:",
        )
        self.assertEqual(build_chat_prompt([], start=True), "Maria:")

    def test_chat_prompt_rejects_invalid_conversation(self):
        too_many = [{"role": "user", "content": "Oi"}] * 9
        cases = (
            ([], False),
            ([{"role": "user", "content": "Oi"}], True),
            ([{"role": "assistant", "content": "Olá"}], False),
            ([{"role": "system", "content": "Oi"}], False),
            ([{"role": "user", "content": 3}], False),
            ([{"role": "user", "content": "x" * 1001}], False),
            (too_many, False),
        )
        for messages, start in cases:
            with self.subTest(messages=messages, start=start):
                with self.assertRaises(ValueError):
                    build_chat_prompt(messages, start=start)
