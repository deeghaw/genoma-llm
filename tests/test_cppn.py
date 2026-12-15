import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from genoma_llm.cppn import GENOME_LENGTH, CPPNGenome, generate_weights
from genoma_llm.develop import develop
from genoma_llm.experiment_v3 import ARCH_GENOME


class TestCPPN(unittest.TestCase):
    def setUp(self):
        self.genome = CPPNGenome.random(random.Random(7))
        self.arch = develop(ARCH_GENOME, 64 * 1024, 27, profile="v2")

    def test_genome_is_small(self):
        self.assertEqual(len(self.genome.weights), GENOME_LENGTH)
        self.assertLess(self.genome.size_bytes, 2048)

    def test_generate_weights_shapes_and_mask(self):
        generated = generate_weights(self.genome, self.arch)
        self.assertEqual(generated["embedding"].shape, (27, self.arch.embedding_dim))
        for w, mask, n_out in zip(
            generated["weights"], self.arch.masks, self.arch.hidden_dims
        ):
            self.assertEqual(w.shape[0], n_out)
            mask_np = np.array(mask)
            self.assertTrue(np.all(w[~mask_np] == 0.0))
        self.assertEqual(generated["out_w"].shape, (27, self.arch.hidden_dims[-1]))

    def test_deterministic(self):
        a = generate_weights(self.genome, self.arch)
        b = generate_weights(self.genome, self.arch)
        self.assertTrue(np.allclose(a["weights"][0], b["weights"][0]))

    def test_same_genome_scales_to_bigger_budget(self):
        big = develop(ARCH_GENOME, 4 * 1024 * 1024, 27, profile="v2")
        generated = generate_weights(self.genome, big)
        self.assertEqual(generated["weights"][0].shape[0], big.hidden_dims[0])
        self.assertGreater(big.param_count, self.arch.param_count * 10)

    def test_mutation_and_crossover(self):
        rng = random.Random(3)
        child = self.genome.crossover(CPPNGenome.random(rng), rng).mutate(rng)
        self.assertEqual(len(child.weights), GENOME_LENGTH)


if __name__ == "__main__":
    unittest.main()
