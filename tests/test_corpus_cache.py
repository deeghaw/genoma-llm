import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from genoma_llm.bpe import BPETokenizer
from genoma_llm.corpus_cache import tokenize_corpus
from run_v4 import load_extra_training_ids


class CorpusCacheTests(unittest.TestCase):
    def test_tokenize_corpus_roundtrip_cache_and_invalidation(self):
        text = "biologia e evolução. " * 120 + "\nfísica e química. " * 80
        tokenizer = BPETokenizer.train(text, vocab_size=300)
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "tokens.pt"
            meta_path = Path(directory) / "tokens.pt.meta.json"

            first_logs = []
            ids = tokenize_corpus(text, tokenizer, cache_path=cache,
                                  chunk_chars=97, log=first_logs.append)
            self.assertTrue(cache.exists())
            self.assertTrue(meta_path.exists())
            self.assertEqual(tokenizer.decode(ids.tolist()), text)
            self.assertTrue(any("tokenizando" in line for line in first_logs))

            second_logs = []
            cached = tokenize_corpus(text, tokenizer, cache_path=cache,
                                     chunk_chars=97, log=second_logs.append)
            self.assertEqual(ids.tolist(), cached.tolist())
            self.assertTrue(any("cache" in line for line in second_logs))

            changed = text + " astronomia."
            rebuilt = tokenize_corpus(changed, tokenizer, cache_path=cache,
                                      chunk_chars=97, log=lambda *_: None)
            self.assertEqual(tokenizer.decode(rebuilt.tolist()), changed)
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(meta["corpus_chars"], len(changed))
            self.assertEqual(meta["vocab_size"], tokenizer.vocab_size)

    def test_load_extra_training_ids_repeats_compact_tensor(self):
        tokenizer = BPETokenizer.train("soma resposta currículo " * 100,
                                       vocab_size=300)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "aula.txt"
            path.write_text("Exercício: 2 + 3 = 5.\n" * 20, encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                ids, repetitions = load_extra_training_ids(
                    path, tokenizer, corpus_chars=10000, fraction=0.05,
                    label="currículo")
            base = tokenizer.encode(path.read_text(encoding="utf-8"))
            self.assertEqual(repetitions, max(1, int(10000 * 0.05 /
                                                       len(path.read_text(
                                                           encoding="utf-8")))))
            self.assertEqual(ids.dtype.__str__(), "torch.int32")
            self.assertEqual(ids.numel(), len(base) * repetitions)
            self.assertEqual(ids[:len(base)].tolist(), base)

            empty, empty_repetitions = load_extra_training_ids(
                Path(directory) / "nao-existe.txt", tokenizer, 10000, 0.05,
                "diálogo")
            self.assertEqual(empty.numel(), 0)
            self.assertEqual(empty_repetitions, 0)


if __name__ == "__main__":
    unittest.main()
