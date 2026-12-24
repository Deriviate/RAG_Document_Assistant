"""Streamlit interface for the RAG pipeline in rag.py."""
import os

import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from rag import build_graph, build_index, load_pdfs

load_dotenv()
MODEL = os.getenv("OPENAI_MODEL", "gpt-5.6-terra")

st.set_page_config(page_title="RAG Document Assistant", page_icon="📄")
st.title("📄 RAG Document Assistant")
st.caption("Upload PDFs and ask questions. Answers come with the passages they were based on.")

state = st.session_state
state.setdefault("graph", None)
state.setdefault("messages", [])


def show_sources(sources):
    if sources:
        with st.expander("Source passages"):
            for source, page, text in sources:
                st.markdown(f"**{source}, page {page}**")
                st.text(text)


with st.sidebar:
    # The key stays in this browser session: it is never written to disk or to os.environ.
    typed_key = st.text_input("OpenAI API key", type="password",
                              help="Leave empty to use OPENAI_API_KEY from your .env file.")
    api_key = typed_key or os.getenv("OPENAI_API_KEY")
    files = st.file_uploader("PDF documents", type="pdf", accept_multiple_files=True)
    if st.button("Process documents"):
        if not api_key:
            st.error("Add your OpenAI API key first.")
        elif not files:
            st.error("Upload at least one PDF.")
        else:
            try:
                with st.spinner("Reading and indexing..."):
                    pages = load_pdfs(files)
                    if not pages:
                        st.error("No text found. Scanned PDFs need OCR first.")
                    else:
                        index = build_index(pages, OpenAIEmbeddings(
                            model="text-embedding-3-small", api_key=api_key))
                        llm = ChatOpenAI(model=MODEL, api_key=api_key,
                                         use_responses_api=True, reasoning={"effort": "low"})
                        state.graph, state.messages = build_graph(index, llm), []
                        st.success(f"Indexed {len(pages)} pages. Ask a question.")
            except Exception as error:  # show API problems instead of a traceback
                st.error(f"Could not process the documents ({type(error).__name__}). "
                         "Check the API key and model name.")

for message in state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["text"])
        show_sources(message.get("sources"))

if question := st.chat_input("Ask about your documents"):
    if state.graph is None:
        st.warning("Upload and process a PDF first.")
    else:
        with st.chat_message("user"):
            st.markdown(question)
        try:
            with st.spinner("Searching..."):
                history = [(m["role"], m["text"]) for m in state.messages]
                result = state.graph.invoke({"question": question, "history": history})
        except Exception as error:
            st.error(f"The model call failed ({type(error).__name__}).")
        else:
            sources = [(d.metadata["source"], d.metadata["page"], d.page_content)
                       for d in result["documents"]]
            with st.chat_message("assistant"):
                st.markdown(result["answer"])
                show_sources(sources)
            state.messages += [{"role": "user", "text": question},
                               {"role": "assistant", "text": result["answer"], "sources": sources}]
