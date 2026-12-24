# RAG Document Assistant

Ask questions about your own PDF documents and see the passages each answer is based on.
Built with **LangGraph**, **LangChain**, **Chroma**, **OpenAI** and **Streamlit**.

## How it works

```mermaid
flowchart LR
    A[Question] --> B[Make it standalone]
    B --> C[Search the documents]
    C --> D{Relevant passages?}
    D -- yes --> E[Answer with file and page]
    D -- no, first try --> F[Rephrase] --> C
    D -- still no --> G[Say it is not in the documents]
```

## Run it

Needs Python 3.10+ and an [OpenAI API key](https://platform.openai.com/api-keys).

```bash
git clone https://github.com/Deriviate/RAG_Document_Assistant.git
cd RAG_Document_Assistant/folder
pip install -r requirements.txt
streamlit run app.py
```

Paste your key in the sidebar, or copy `.env.example` to `.env` and put it there.
The model can be changed with `OPENAI_MODEL` (default `gpt-5.6-terra`).

## Test it without a key

```bash
pip install pytest
pytest
```

The tests run the whole graph with stand-in models. They check the flow, not the quality of real model answers.

## Limits

- Scanned PDFs need OCR (text recognition) first.
- The index lives in memory and is rebuilt on each upload.

## Author

**Petros Thanos**, Aspiring AI Solutions Architect
