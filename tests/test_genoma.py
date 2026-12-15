import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from genoma_llm.data import load_dataset, normalize
from genoma_llm.develop import develop, develop_baseline
from genoma_llm.experiment import train_and_evaluate
from genoma_llm.genome import Genome

CORPUS = Path(__file__).resolve().parents[1] / "data" / "corpus.txt"


class TestGenome(unittest.TestCase):
    def test_genome_is_tiny(self):
        self.assertEqual(Genome.default().size_bytes, 48)

    def test_genes_are_clamped(self):
        genome = Genome(tuple([2.0] * 12))
        self.assertTrue(all(0.0 <= g <= 1.0 for g in genome.genes))

    def test_mutation_and_crossover_stay_valid(self):
        rng = random.Random(1)
        child = Genome.default().crossover(Genome.random(rng), rng).mutate(rng)
        self.assertEqual(len(child.genes), 12)

    def test_round_trip_serialization(self):
        genome = Genome.random(random.Random(2))
        self.assertEqual(Genome.from_dict(genome.to_dict()).genes,
                         tuple(round(g, 6) for g in genome.genes))


class TestDevelopment(unittest.TestCase):
    def setUp(self):
        self.vocab = load_dataset(CORPUS).vocab_size

    def test_respects_budget(self):
        for budget in (4 * 1024, 16 * 1024, 64 * 1024):
            arch = develop(Genome.default(), budget, self.vocab)
            self.assertLessEqual(arch.size_bytes, budget)
            base = develop_baseline(budget, self.vocab)
            self.assertLessEqual(base.size_bytes, budget)

    def test_same_genome_grows_with_memory(self):
        small = develop(Genome.default(), 4 * 1024, self.vocab)
        large = develop(Genome.default(), 64 * 1024, self.vocab)
        self.assertGreater(large.param_count, small.param_count * 8)

    def test_development_is_deterministic(self):
        a = develop(Genome.default(), 16 * 1024, self.vocab)
        b = develop(Genome.default(), 16 * 1024, self.vocab)
        self.assertEqual(a.hidden_dims, b.hidden_dims)
        self.assertEqual(a.masks, b.masks)
        self.assertEqual(a.activations, b.activations)

    def test_no_neuron_is_born_isolated(self):
        arch = develop(Genome.random(random.Random(3)), 16 * 1024, self.vocab)
        for mask in arch.masks:
            for row in mask:
                self.assertTrue(any(row))


class TestLearning(unittest.TestCase):
    def test_network_learns_better_than_chance(self):
        dataset = load_dataset(CORPUS)
        arch = develop(Genome.default(), 16 * 1024, dataset.vocab_size)
        _, val_loss, _ = train_and_evaluate(arch, dataset, epochs=3, seed=0)
        import math
        self.assertLess(val_loss, math.log(dataset.vocab_size))

    def test_normalize_strips_accents(self):
        self.assertEqual(normalize("Ação e Reação!"), "acao e reacao!")


if __name__ == "__main__":
    unittest.main()
