"""Runs the whole graph offline with stand-in models: no API key, no cost."""
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from pypdf import PdfWriter

import rag


def run(responses, history=None):
    pages = [Document(page_content="The contract ends on 31 May.",
                      metadata={"source": "contract.pdf", "page": 1})]
    index = rag.build_index(pages, DeterministicFakeEmbedding(size=64))
    graph = rag.build_graph(index, FakeListChatModel(responses=responses))
    return graph.invoke({"question": "When does it end?", "history": history or []})


def test_relevant_excerpts_are_answered_with_sources():
    result = run(["YES", "31 May (contract.pdf, page 1)"])
    assert result["answer"].startswith("31 May")
    assert result["documents"][0].metadata["source"] == "contract.pdf"


def test_rewrites_once_then_answers():
    result = run(["NO", "What is the end date?", "YES", "31 May"])
    assert result["rewrites"] == 1 and result["answer"] == "31 May"


def test_refuses_when_nothing_is_relevant():
    result = run(["NO", "What is the end date?", "NO"])
    assert result["answer"] == rag.NOT_FOUND and result["documents"] == []


def test_follow_up_is_made_standalone():
    result = run(["When does the contract end?", "YES", "31 May"],
                 history=[("user", "Tell me about the contract")])
    assert result["query"] == "When does the contract end?"


def test_pdf_without_text_is_skipped():
    buffer = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(buffer)
    assert rag.load_pdfs([buffer]) == []
