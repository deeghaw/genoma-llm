import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from genoma_llm.experiment_local import PRESETS, effective_lr, pick_device


class TestPresets(unittest.TestCase):
    def test_metade_scales_beyond_v2(self):
        preset = PRESETS["metade"]
        self.assertGreaterEqual(max(preset["budgets_kib_cpu"]), 4096)
        self.assertGreaterEqual(max(preset["budgets_kib_gpu"]), 16384)
        self.assertGreaterEqual(preset["train_chars"], 1_000_000)

    def test_fitness_uses_multiple_budgets(self):
        # A correcao da v2.1: fitness nao pode ser num orcamento so.
        for preset in PRESETS.values():
            self.assertGreaterEqual(len(preset["fitness_budgets_kib"]), 2)
            self.assertEqual(
                len(preset["fitness_budgets_kib"]), len(preset["fitness_steps"])
            )

    def test_cpu_device_falls_back_to_numpy(self):
        backend, _ = pick_device("cpu")
        self.assertEqual(backend, "numpy")

    def test_metade_fitness_reaches_1mib(self):
        # A rodada na RTX 5060 colapsou a partir de 1 MiB: o fitness
        # precisa enxergar esse orcamento durante a selecao.
        self.assertIn(1024, PRESETS["metade"]["fitness_budgets_kib"])

    def test_development_fills_large_budget(self):
        # Regressao: em 16 MiB a rede usou so 7,2 MiB do orcamento.
        from genoma_llm.develop import develop
        from genoma_llm.genome import Genome

        arch = develop(Genome.default(), 4 * 1024 * 1024, 27, profile="v2")
        self.assertGreater(arch.size_bytes, 0.95 * 4 * 1024 * 1024)
        self.assertLessEqual(arch.size_bytes, 4 * 1024 * 1024)

    def test_effective_lr_shrinks_with_budget(self):
        self.assertEqual(effective_lr(0.008, 64), 0.008)
        self.assertLess(effective_lr(0.008, 16384), 0.002)
        self.assertGreater(effective_lr(0.008, 16384), 0.0)

    def test_device_index_for_vram_fraction(self):
        # Regressao: set_per_process_memory_fraction exige indice explicito.
        from genoma_llm.torch_model import device_index

        self.assertEqual(device_index("cuda", current=0), 0)
        self.assertEqual(device_index("cuda:1", current=0), 1)


if __name__ == "__main__":
    unittest.main()
