"""Offline tests for retrieval (no API key needed)."""
import app

def test_retrieval_finds_right_section():
    idx = app.Index(["sample_docs/acme_handbook.md"])
    hits = idx.search("How many days of paid leave do I get?")
    assert hits and "18 days of paid leave" in hits[0][0]
    hits = idx.search("learning budget for courses")
    assert any("40,000" in h[0] for h in hits)

def test_chunking_overlaps_and_limits():
    text = "Sentence number one is here. " * 200
    chunks = app.chunk(text, size=300, overlap=50)
    assert len(chunks) > 5 and all(len(c) <= 320 for c in chunks)

def test_prompt_contains_citations():
    p = app.build_prompt("Q?", [("alpha text", "a.md", 0.9), ("beta", "b.md", 0.5)])
    assert "[1] (source: a.md)" in p and "[2] (source: b.md)" in p

def test_answer_without_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    idx = app.Index(["sample_docs/acme_handbook.md"])
    hist, _, src = app.answer("sick leave", [], idx)
    assert "GEMINI_API_KEY" in hist[-1]["content"] and "acme_handbook.md" in src
