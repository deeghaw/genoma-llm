import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from genoma_llm.corpus_v2 import generate_text
from genoma_llm.develop import develop, develop_baseline
from genoma_llm.genome import Genome

try:
    import numpy  # noqa: F401
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


class TestCorpusV2(unittest.TestCase):
    def test_deterministic_and_sized(self):
        a = generate_text(20_000, seed=42)
        b = generate_text(20_000, seed=42)
        self.assertEqual(a, b)
        self.assertGreaterEqual(len(a), 20_000)

    def test_different_seed_different_text(self):
        self.assertNotEqual(generate_text(5_000, seed=1), generate_text(5_000, seed=2))


class TestDevelopV2(unittest.TestCase):
    def test_long_context_and_budget(self):
        for budget in (16 * 1024, 64 * 1024, 512 * 1024):
            arch = develop(Genome.default(), budget, 27, profile="v2")
            self.assertGreaterEqual(arch.context, 16)
            self.assertLessEqual(arch.size_bytes, budget)
            base = develop_baseline(budget, 27, profile="v2")
            self.assertLessEqual(base.size_bytes, budget)


@unittest.skipUnless(HAS_NUMPY, "numpy nao instalado")
class TestFastModel(unittest.TestCase):
    def test_learns(self):
        from genoma_llm.experiment_v2 import CorpusV2, train_fast
        import math

        corpus = CorpusV2(train_chars=40_000, val_chars=8_000)
        arch = develop(Genome.default(), 64 * 1024, corpus.vocab_size, profile="v2")
        _, val_loss, _, _ = train_fast(arch, corpus, steps=150, seed=0)
        self.assertLess(val_loss, math.log(corpus.vocab_size))


if __name__ == "__main__":
    unittest.main()
