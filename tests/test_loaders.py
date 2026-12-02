import pytest

from knowledgeflow.ingestion import UnsupportedFileType, load_bytes, load_directory, load_path


def test_loads_every_sample_format(corpus_dir):
    docs = {d.name: d for d in load_directory(corpus_dir)}
    assert {d.source_type for d in docs.values()} == {"md", "txt", "docx", "pdf"}
    assert len(docs) == 13


def test_markdown_sections_and_title(corpus_dir):
    doc = load_path(corpus_dir / "employee_handbook.md")
    assert doc.title == "Meridian Systems Employee Handbook"
    assert "Annual leave" in [s.heading for s in doc.sections]


def test_docx_headings_become_sections(corpus_dir):
    doc = load_path(corpus_dir / "leave_management_policy.docx")
    assert doc.title.startswith("POL-HR-014")
    assert [s.heading for s in doc.sections][:3] == ["Purpose and scope", "Accrual", "Carry-over"]


def test_pdf_sections_keep_page_numbers(corpus_dir):
    doc = load_path(corpus_dir / "expense_policy.pdf")
    pages = {s.heading: s.page for s in doc.sections}
    assert pages["Approval thresholds"] == 1 and pages["Corporate cards"] == 3
    assert doc.title == "POL-FIN-007 Travel and Expense Policy"


def test_txt_numbered_headings(corpus_dir):
    doc = load_path(corpus_dir / "remote_work_policy.txt")
    assert doc.title == "POL-HR-021 Remote Work Policy"
    assert doc.sections[0].heading == "Eligibility"


def test_doc_id_is_content_hash():
    a = load_bytes("a.txt", b"1. Intro\nHello world, this is text.")
    b = load_bytes("b.txt", b"1. Intro\nHello world, this is text.")
    assert a.doc_id == b.doc_id


def test_unsupported_and_empty_files_are_rejected():
    with pytest.raises(UnsupportedFileType):
        load_bytes("malware.exe", b"MZ")
    with pytest.raises(ValueError):
        load_bytes("empty.txt", b"   \n  ")
