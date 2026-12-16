import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from genoma_llm.dashboard import DashboardState
from genoma_llm.semantic_agent import SemanticAgent
from genoma_llm.semantic_memory import SemanticMemory
from genoma_llm.skill_router import SkillRouter
from genoma_llm.skills import build_default_catalog
from genoma_llm.skills.math import MathSkill


class MathSkillTests(unittest.TestCase):
    def setUp(self):
        self.skill = MathSkill()

    def test_arithmetic_has_verifiable_steps(self):
        result = self.skill.run("Quanto é (4 + 5) vezes 6?")

        self.assertIn("54", result.text)
        self.assertIn("4 + 5 = 9", result.evidence)
        self.assertIn("9 × 6 = 54", result.evidence)

    def test_percentage_and_linear_equation(self):
        percentage = self.skill.run("Quanto é 15% de 200?")
        equation = self.skill.run("Resolva x + 3 = 10")
        scaled_equation = self.skill.run("Resolva 2x + 3 = 7")

        self.assertIn("30", percentage.text)
        self.assertIn("x = 7", equation.text)
        self.assertIn("x = 2", scaled_equation.text)
        self.assertIn("Verificação por substituição", equation.text)

    def test_portuguese_number_words_and_safe_expression_parser(self):
        result = self.skill.run("Quanto é vinte e dois mais oito?")

        self.assertIn("30", result.text)
        with self.assertRaises(ValueError):
            self.skill.run("__import__('os').system('whoami')")


class SkillCatalogTests(unittest.TestCase):
    def test_research_returns_excerpt_and_source_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / "wiki"
            corpus.mkdir()
            (corpus / "1.txt").write_text(
                "A fotossíntese transforma energia luminosa em energia química.",
                encoding="utf-8",
            )
            (corpus / "manifest.jsonl").write_text(
                json.dumps({
                    "pageid": 1,
                    "title": "Fotossíntese",
                    "file": "1.txt",
                    "source": "pt.wikipedia.org",
                    "url": "https://pt.wikipedia.org/wiki/Fotoss%C3%ADntese",
                    "license": "CC BY-SA 4.0",
                }, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            catalog = build_default_catalog(
                metrics_path=Path(directory) / "skills" / "metrics.json",
                corpus_dir=corpus,
            )

            result = catalog.execute("pesquisa", "O que é fotossíntese?")

            self.assertIn("energia luminosa", result.text)
            self.assertIn("pt.wikipedia.org", result.evidence[0])
            self.assertIn("CC BY-SA 4.0", result.text)

    def test_metrics_persist_and_do_not_claim_mastery_before_enough_tests(self):
        with tempfile.TemporaryDirectory() as directory:
            metrics_path = Path(directory) / "metrics.json"
            catalog = build_default_catalog(metrics_path=metrics_path)
            catalog.execute("matematica", "2 + 3")
            refreshed = build_default_catalog(metrics_path=metrics_path)
            math = next(
                item for item in refreshed.list_skills()
                if item["id"] == "matematica"
            )

            self.assertEqual(math["tests"], 1)
            self.assertEqual(math["success_rate"], 1.0)
            self.assertEqual(math["mastery"], "em desenvolvimento")
            self.assertEqual(len(math["history"]), 1)

    def test_router_detects_math_without_routing_regular_questions(self):
        with tempfile.TemporaryDirectory() as directory:
            catalog = build_default_catalog(
                metrics_path=Path(directory) / "metrics.json")
            router = SkillRouter(catalog)

            self.assertTrue(router.math_candidate("Quanto é 8 vezes 7?"))
            self.assertFalse(router.math_candidate("O que é fotossíntese?"))


class DashboardSkillTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        corpus = root / "wiki"
        corpus.mkdir()
        (corpus / "42.txt").write_text(
            "A astrofísica estuda os fenômenos físicos dos corpos celestes.",
            encoding="utf-8",
        )
        (corpus / "manifest.jsonl").write_text(
            json.dumps({
                "pageid": 42, "title": "Astrofísica", "file": "42.txt",
                "source": "acervo.local", "url": "https://example.test/astro",
                "license": "CC BY 4.0",
            }, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        catalog = build_default_catalog(
            metrics_path=root / "metrics.json", corpus_dir=corpus)
        self.state = DashboardState(skill_catalog=catalog)
        self.state.model = object()
        self.state.shape = SimpleNamespace(n_layer=2)
        self.state.semantic_agent = SemanticAgent(
            memory=SemanticMemory(seed=[]), use_fallback=False)

    def tearDown(self):
        self.temporary.cleanup()

    def test_chat_routes_math_to_skill_and_records_zero_lm_tokens(self):
        result = self.state.chat({
            "messages": [{"role": "user", "content": "Quanto é 20% de 50?"}],
            "semantic": True,
        })

        self.assertEqual(result["route"], "habilidade:matematica")
        self.assertIn("10", result["response"])
        self.assertEqual(result["generated_tokens"], 0)
        self.assertEqual(result["reason"],
                         "intenção matemática reconhecida; execução determinística")

    def test_chat_uses_local_research_after_semantic_abstention(self):
        result = self.state.chat({
            "messages": [{"role": "user", "content": "O que é astrofísica?"}],
            "semantic": True,
        })

        self.assertEqual(result["route"], "habilidade:pesquisa")
        self.assertIn("fenômenos físicos", result["response"])
        self.assertIn("CC BY 4.0", result["evidence"][0])

    def test_skill_interface_runs_without_model_and_reports_metrics(self):
        result = self.state.test_skill({
            "skill_id": "matematica", "input": "2 + 3",
        })

        self.assertTrue(result["success"])
        self.assertEqual(result["metadata"]["result"], 5)
        self.assertEqual(result["skills"][0]["tests"], 1)


if __name__ == "__main__":
    unittest.main()
