# RAG_Document_Assistant
# 🤖 Enterprise RAG Document Assistant

An end-to-end **Retrieval-Augmented Generation (RAG)** pipeline designed to query unstructured corporate documents (PDFs) using Natural Language. Built with **LangChain**, **OpenAI**, and **Streamlit**.

## 🚀 Key Features
* **RAG Architecture:** Implements the full ingestion-chunking-embedding-retrieval pipeline.
* **Vector Database:** Utilizes **ChromaDB** for efficient semantic search.
* **Interactive UI:** User-friendly interface built with **Streamlit** for real-time document analysis.
* **Source Transparency:** Displays the specific document chunks used to generate the answer (Explainable AI).

## 🛠️ Tech Stack
* **Python 3.10+**
* **LangChain:** For orchestration and chain management.
* **OpenAI GPT-3.5:** As the reasoning engine.
* **Streamlit:** For the frontend web application.

## 📦 How to Run
1.  Clone the repository.
2.  Install dependencies: `pip install -r requirements.txt`
3.  Add your API Key in `.env`.
4.  Run the app: `streamlit run app.py`

## 👨‍💻 Author
**Petros Thanos** - *Generative AI Engineer & Architect*
