import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from genoma_llm.catalog import GUTENBERG_LIVROS, WIKIPEDIA_TITULOS
from genoma_llm.sources import (GUTENBERG_LICENSE, decode_text,
                                forage_gutenberg, forage_local_file,
                                gutenberg_url, strip_gutenberg_boilerplate)
from genoma_llm.wiki_forager import (DEFAULT_SOURCE, WikiForager, _slug)


class SourcesTests(unittest.TestCase):
    def test_import_local_file_records_manifest_and_dedups(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "livro.txt"
            source.write_text("conteúdo confiável para estudo. " * 20,
                              encoding="utf-8")
            cache = root / "wiki"
            forager = WikiForager(cache_dir=cache, pause_s=0)

            article = forage_local_file(
                forager, source, "Livro de Teste", "CC BY 4.0",
                author="Autora Exemplo", url="https://exemplo.org/livro",
                min_chars=100)
            self.assertIsNotNone(article)
            self.assertEqual(article.source, "local")
            self.assertEqual(article.author, "Autora Exemplo")

            again = forage_local_file(
                forager, source, "Livro de Teste", "CC BY 4.0")
            self.assertIsNone(again)

            lines = (cache / "manifest.jsonl").read_text(
                encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            entry = json.loads(lines[0])
            self.assertEqual(entry["source"], "local")
            self.assertEqual(entry["license"], "CC BY 4.0")
            self.assertEqual(entry["author"], "Autora Exemplo")
            self.assertEqual(entry["url"], "https://exemplo.org/livro")
            self.assertTrue((cache / entry["file"]).is_file())

            reloaded = WikiForager(cache_dir=cache, pause_s=0)
            self.assertEqual(reloaded.read_count, 1)
            self.assertIn("conteúdo confiável", reloaded.corpus_text())

    def test_gutenberg_helpers_and_catalog(self):
        raw = (
            "The Project Gutenberg eBook of Teste\n"
            "*** START OF THE PROJECT GUTENBERG EBOOK TESTE ***\n"
            "Texto do livro em português.\n"
            "*** END OF THE PROJECT GUTENBERG EBOOK TESTE ***\n"
            "Licença"
        )
        self.assertEqual(strip_gutenberg_boilerplate(raw),
                         "Texto do livro em português.")
        self.assertIn("português", decode_text("português".encode("latin-1")))
        self.assertEqual(
            gutenberg_url(55752),
            "https://www.gutenberg.org/cache/epub/55752/pg55752.txt")
        self.assertTrue(GUTENBERG_LIVROS)
        self.assertTrue(WIKIPEDIA_TITULOS)
        self.assertIn("Dom Casmurro",
                      {book["titulo"] for book in GUTENBERG_LIVROS})

    def test_forage_gutenberg_imports_with_source_and_author(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "wiki"
            forager = WikiForager(cache_dir=cache, pause_s=0)
            books = [{"id": 123, "titulo": "Obra Livre", "autor": "Autor"}]
            with mock.patch("genoma_llm.sources.fetch_gutenberg_book",
                            return_value="capítulo de domínio público. " * 30):
                added = forage_gutenberg(
                    forager, books=books, min_chars=100, pause_s=0,
                    log=lambda *_: None)

            self.assertEqual(len(added), 1)
            self.assertEqual(added[0].source, "gutenberg.org")
            self.assertEqual(added[0].license, GUTENBERG_LICENSE)
            self.assertEqual(added[0].author, "Autor")
            self.assertEqual(added[0].pageid, 123)
            self.assertTrue(forager.has(123, source="gutenberg.org"))

            repeated = forage_gutenberg(
                forager, books=books, min_chars=100, pause_s=0,
                log=lambda *_: None)
            self.assertEqual(repeated, [])

    def test_corpus_text_places_wikipedia_last(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "wiki"
            forager = WikiForager(cache_dir=cache, pause_s=0)
            forager.import_local_text(
                "Livro local", "Texto local confiável.", "CC BY 4.0",
                source="gutenberg.org", pageid=1)
            forager.import_local_text(
                "Artigo wiki", "Texto da Wikipedia.", "CC BY-SA 4.0",
                source=DEFAULT_SOURCE, pageid=2)
            text = forager.corpus_text()
            self.assertLess(text.index("Texto local"),
                            text.index("Texto da Wikipedia"))
            self.assertEqual(forager.chars_by_source["gutenberg.org"],
                             len("Texto local confiável."))
            self.assertEqual(forager.chars_by_source[DEFAULT_SOURCE],
                             len("Texto da Wikipedia."))
            reloaded = WikiForager(cache_dir=cache, pause_s=0)
            self.assertEqual(reloaded.corpus_text(), text)

    def test_slugs_and_legacy_manifest_compatibility(self):
        self.assertEqual(_slug(DEFAULT_SOURCE), "")
        self.assertEqual(_slug("gutenberg.org"), "gutenberg")
        self.assertNotEqual(_slug("pt.wikisource.org"),
                            _slug("pt.wikibooks.org"))
        self.assertEqual(_slug("local"), "local")

        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            (cache / "7.txt").write_text("Texto legado.", encoding="utf-8")
            legacy = {
                "pageid": 7,
                "title": "DNA",
                "url": "https://pt.wikipedia.org/wiki/DNA",
                "retrieved_at": "2026-01-01T00:00:00+00:00",
                "license": "CC BY-SA 4.0 (texto da Wikipedia em português)",
                "chars": 12,
                "file": "7.txt",
            }
            (cache / "manifest.jsonl").write_text(
                json.dumps(legacy, ensure_ascii=False) + "\n", encoding="utf-8")
            forager = WikiForager(cache_dir=cache, pause_s=0)
            self.assertEqual(forager.read_count, 1)
            self.assertTrue(forager.has(7))
            self.assertTrue(forager.has_title("DNA"))


if __name__ == "__main__":
    unittest.main()
