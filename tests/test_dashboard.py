import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from genoma_llm.dashboard import build_command, hidden_neuron_count
from run_dialogue import dialogue_text


class DashboardCommandTests(unittest.TestCase):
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
        self.assertEqual(dialogue[1], "run_dialogue.py")
        self.assertEqual(dialogue[dialogue.index("--saida") + 1], (
            "data/checkpoint-dialogo.pt"
        ))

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

    def test_neuron_counter_uses_hidden_transformer_width(self):
        shape = SimpleNamespace(n_layer=4, d_model=64, ffn_dim=192)

        self.assertEqual(hidden_neuron_count(shape), 1024)

    def test_dialogue_examples_match_the_chat_prompt_format(self):
        text = dialogue_text(random.Random(1), count=5)

        self.assertIn("Usuário: Problema:", text)
        self.assertIn("\nMaria: ", text)
