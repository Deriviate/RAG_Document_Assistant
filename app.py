#%%
import streamlit as st
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA

# Load API keys from .env file
load_dotenv()

# --- CONFIGURATION ---
st.set_page_config(page_title="Corporate AI Assistant", layout="wide")
st.title("🤖 Corporate Policy AI Assistant (RAG Pipeline)")
st.markdown("Upload a PDF (e.g., HR Policy, Legal Contract) and ask questions about it.")

# --- SIDEBAR: API KEY & FILE UPLOAD ---
with st.sidebar:
    st.header("Configuration")
    # Option to input API key directly if not in .env
    user_api_key = st.text_input("OpenAI API Key", type="password")
    if user_api_key:
        os.environ["OPENAI_API_KEY"] = user_api_key
    
    uploaded_file = st.file_uploader("Upload a PDF Document", type="pdf")

# --- MAIN LOGIC ---
if uploaded_file is not None:
    # 1. Save the file temporarily
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    st.success("File Uploaded Successfully!")

    # 2. Load and Split Data (ETL Process)
    with st.spinner("Indexing document... This might take a moment."):
        loader = PyPDFLoader("temp.pdf")
        documents = loader.load()
        
        # Split text into chunks for the Vector DB
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=200 # Overlap ensures context isn't lost between chunks
        )
        splits = text_splitter.split_documents(documents)
        
        # 3. Create Vector Store (Embeddings)
        # We use ChromaDB as a local vector store
        embeddings = OpenAIEmbeddings()
        vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
        
        st.info(f"Knowledge Base Created! Split into {len(splits)} chunks.")

    # 4. RAG Interface (Question Answering)
    query = st.text_input("Ask a question about the document:")
    
    if query:
        # Setup the LLM (GPT-3.5-turbo is fast and cost-effective)
        llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)
        
        # Build the Retrieval Chain
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff", # 'Stuff' puts all relevant chunks into the prompt
            retriever=vectorstore.as_retriever()
        )
        
        with st.spinner("Thinking..."):
            response = qa_chain.invoke(query)
            st.write("### Answer:")
            st.write(response['result'])
            
            # Optional: Show Source Documents (Good for transparency)
            with st.expander("View Source Context"):
                # Simple retrieval to show sources
                docs = vectorstore.similarity_search(query)
                for doc in docs:
                    st.caption(doc.page_content)

else:
    st.info("Please upload a PDF to start.")

# Cleanup function (optional, for local run)
# if os.path.exists("temp.pdf"):
#     os.remove("temp.pdf")