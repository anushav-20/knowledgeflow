import pytest

from knowledgeflow.chunking import FixedSizeChunker, RecursiveChunker, SemanticChunker
from knowledgeflow.embeddings import HashingEmbedder
from knowledgeflow.ingestion import load_directory, load_path
from knowledgeflow.schemas import Document, Section


def long_doc() -> Document:
    sentences = " ".join(f"Sentence number {i} talks about topic {i % 3} in some detail." for i in range(40))
    return Document("d1", "long.txt", "txt", [Section("Body", sentences, None)])


def test_fixed_chunks_have_overlap_and_size():
    chunks = FixedSizeChunker(30, 10).chunk(long_doc())
    assert len(chunks) > 3
    assert all(len(c.text.split()) <= 30 for c in chunks)
    assert set(chunks[0].text.split()[-10:]) & set(chunks[1].text.split()[:10])


def test_fixed_rejects_overlap_not_smaller_than_size():
    with pytest.raises(ValueError):
        FixedSizeChunker(10, 10)


def test_recursive_never_cuts_sentences_or_crosses_sections(corpus_dir):
    doc = load_path(corpus_dir / "employee_handbook.md")
    chunks = RecursiveChunker(60, 10).chunk(doc)
    sections = {s.heading: s.text for s in doc.sections}
    for chunk in chunks:
        assert chunk.text in sections[chunk.section] or chunk.text.split(". ")[0] in sections[chunk.section]
        assert chunk.text.rstrip().endswith((".", "?", "!"))


def test_recursive_overlap_repeats_trailing_sentence():
    chunks = RecursiveChunker(40, 20).chunk(long_doc())
    assert len(chunks) > 2
    last_sentence = chunks[0].text.split(". ")[-1].rstrip(".")
    assert last_sentence in chunks[1].text


def test_recursive_splits_overlong_sentence():
    doc = Document("d", "x.txt", "txt", [Section("S", " ".join(["word"] * 300) + ".", None)])
    assert all(len(c.text.split()) <= 50 for c in RecursiveChunker(50, 5).chunk(doc))


def test_chunk_ids_unique_and_metadata_present(corpus_dir):
    for doc in load_directory(corpus_dir):
        chunks = RecursiveChunker().chunk(doc)
        assert len({c.chunk_id for c in chunks}) == len(chunks)
        assert all(c.doc_name == doc.name and c.doc_id == doc.doc_id for c in chunks)


def test_semantic_chunker_uses_llamaindex_and_keeps_text(corpus_dir):
    doc = load_path(corpus_dir / "employee_handbook.md")
    chunks = SemanticChunker(HashingEmbedder(), max_words=200).chunk(doc)
    assert chunks
    joined = " ".join(c.text for c in chunks)
    assert "15 days of annual leave" in joined
    assert "managementCo" not in joined  # sentences stay separated


def test_every_evidence_sentence_survives_recursive_chunking(corpus_dir, qa_path):
    from knowledgeflow.evaluation.dataset import chunk_contains, load_qa

    chunks = [c for d in load_directory(corpus_dir) for c in RecursiveChunker().chunk(d)]
    missing = [
        e for q in load_qa(qa_path) for e in q.evidence if not any(chunk_contains(c.text, e) for c in chunks)
    ]
    assert missing == []  # loaders + chunker must not corrupt the labelled evidence (PDF and DOCX included)
