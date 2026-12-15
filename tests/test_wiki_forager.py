import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from genoma_llm.wiki_forager import WikiForager, clean_text, parse_extract_response


def test_clean_text_collapses_whitespace():
    assert clean_text("a  b\n\n\n\nc  ") == "a b\n\nc"


def test_parse_extract_response_skips_empty_and_non_article():
    payload = {
        "query": {
            "pages": {
                "1": {"pageid": 1, "ns": 0, "title": "Fotossíntese", "extract": "Texto."},
                "2": {"pageid": 2, "ns": 0, "title": "Vazio", "extract": ""},
                "3": {"pageid": 3, "ns": 14, "title": "Categoria:X", "extract": "Texto."},
            }
        }
    }
    articles = parse_extract_response(payload)
    assert [a.title for a in articles] == ["Fotossíntese"]
    assert articles[0].url.endswith("Fotoss%C3%ADntese")
    assert "CC BY-SA" in articles[0].license


def test_store_and_dedup_via_manifest(tmp_path):
    forager = WikiForager(cache_dir=tmp_path, pause_s=0)
    payload = {
        "query": {
            "pages": {
                "7": {"pageid": 7, "ns": 0, "title": "DNA", "extract": "Ácido desoxirribonucleico."}
            }
        }
    }
    article = parse_extract_response(payload)[0]
    forager._store(article)
    assert forager.read_count == 1
    assert "desoxirribonucleico" in forager.corpus_text()
    # Nova instância relê o manifest e sabe o que já foi lido.
    again = WikiForager(cache_dir=tmp_path, pause_s=0)
    assert again.read_count == 1
