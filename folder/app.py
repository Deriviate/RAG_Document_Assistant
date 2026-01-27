import streamlit as st
from PyPDF2 import PdfReader
from dotenv import load_dotenv
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain

# Φόρτωση API keys
load_dotenv()

def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text

def get_text_chunks(text):
    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_text(text)
    return chunks

def get_vectorstore(text_chunks):
    
    if not os.getenv("OPENAI_API_KEY"):
        st.error("Δεν βρέθηκε το OpenAI API Key! Ελέγξτε το αρχείο .env")
        return None
        
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_texts(texts=text_chunks, embedding=embeddings)
    return vectorstore

def get_conversation_chain(vectorstore):
    llm = ChatOpenAI(temperature=0.5, model_name='gpt-3.5-turbo')
    memory = ConversationBufferMemory(memory_key='chat_history', return_messages=True)
    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(),
        memory=memory
    )
    return conversation_chain

def handle_userinput(user_question):
    if st.session_state.conversation is not None:
        response = st.session_state.conversation({'question': user_question})
        st.session_state.chat_history = response['chat_history']

        for i, message in enumerate(st.session_state.chat_history):
            if i % 2 == 0:
                st.write(f"👤 **User:** {message.content}")
            else:
                st.write(f"🤖 **AI:** {message.content}")
    else:
        st.warning("Παρακαλώ φορτώστε πρώτα ένα PDF!")

import os 

def main():
    st.set_page_config(page_title="RAG AI Assistant", page_icon="🤖")
    st.header("🤖 RAG AI Assistant (Portfolio Project)")

    if "conversation" not in st.session_state:
        st.session_state.conversation = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = None

    user_question = st.text_input("Ρωτήστε κάτι για τα έγγραφά σας:")
    if user_question:
        handle_userinput(user_question)

    with st.sidebar:
        st.subheader("Διαχείριση Εγγράφων")
        pdf_docs = st.file_uploader("Ανεβάστε PDFs:", accept_multiple_files=True)
        if st.button("Επεξεργασία"):
            with st.spinner("Διαβάζω τα αρχεία..."):
                if pdf_docs:
                    # 1. Get Text
                    raw_text = get_pdf_text(pdf_docs)
                    # 2. Get Chunks
                    text_chunks = get_text_chunks(raw_text)
                    # 3. Vector Store
                    vectorstore = get_vectorstore(text_chunks)
                    # 4. Chain
                    if vectorstore:
                        st.session_state.conversation = get_conversation_chain(vectorstore)
                        st.success("Έτοιμο! Μπορείτε να ρωτήσετε.")
                else:
                    st.error("Παρακαλώ επιλέξτε αρχεία.")

if __name__ == '__main__':
    main()