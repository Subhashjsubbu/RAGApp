'''
This is single request chat where only one query is allowed, you cannot continue if you have any other questions in it.
'''

import streamlit as st
import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAI
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate

# --- App Configuration ---
st.set_page_config(page_title="AI", page_icon="📄", layout="centered")
st.title("Ask Questions About Your Documents")
st.markdown("""
This application allows you to upload a document and ask questions about its content. It provides answers based on the data inside the documents.

**Uses tools like:** LangChain, Huggingface embeddings, ChromaDB, Google Gemini, and Streamlit.
""")

# --- Google API Key Input ---
st.sidebar.header("Configuration")
google_api_key = st.sidebar.text_input("Enter your Google API Key:", type="password")


# --- Core Functions ---

def load_document(uploaded_file):
    """
    Loads a document from an uploaded file, extracts text content, and returns it.
    Supports .txt, .pdf, and .docx formats.
    """
    try:
        # Create a temporary file to store the uploaded content
        with open(uploaded_file.name, "wb") as f:
            f.write(uploaded_file.getbuffer())

        file_path = uploaded_file.name
        file_extension = os.path.splitext(file_path)[1].lower()

        if file_extension == ".txt":
            loader = TextLoader(file_path)
        elif file_extension == ".pdf":
            loader = PyPDFLoader(file_path)
        elif file_extension == ".docx":
            loader = Docx2txtLoader(file_path)
        else:
            st.error(f"Unsupported file format: {file_extension}")
            return None

        documents = loader.load()
        os.remove(file_path)  # Clean up the temporary file
        return documents

    except Exception as e:
        st.error(f"An error occurred while loading the document: {e}")
        return None


def get_text_chunks(documents):
    """
    Takes document content and splits it into smaller, manageable chunks.
    """
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    return chunks


def get_vector_store(text_chunks):
    """
    Generates embeddings for text chunks and stores them in a ChromaDB vector store.
    Uses an open-source Sentence Transformers model for embeddings.
    """
    if not text_chunks:
        st.warning("No text chunks to process. Please upload a valid document.")
        return None

    # Use a popular, high-performance open-source embedding model
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # Create the vector store
    vector_store = Chroma.from_documents(documents=text_chunks, embedding=embeddings)
    return vector_store


def get_conversational_chain():
    """
    Creates a conversational chain with a custom prompt for the Gemini model.
    """
    prompt_template = """
    **Instructions:**
    1. Answer the user's question based *only* on the provided context.
    2. If the answer is not found in the context, state clearly: "The answer is not available in the provided document."
    3. Be concise, clear, and directly address the question.

    **Context:**
    {context}

    **Question:**
    {question}

    **Answer:**
    """

    model = GoogleGenerativeAI(model="gemini-1.5-flash-latest", google_api_key=google_api_key)

    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    chain = load_qa_chain(model, chain_type="stuff", prompt=prompt)

    return chain


def handle_user_input(user_question):
    """

    Processes the user's question, retrieves relevant documents, and generates an answer.
    """
    if 'vector_store' not in st.session_state or not st.session_state.vector_store:
        st.warning("Please upload and process a document first.")
        return

    # Perform similarity search to find relevant document chunks
    docs = st.session_state.vector_store.similarity_search(user_question, k=5)

    # Get the conversational chain and run it
    chain = get_conversational_chain()
    response = chain({"input_documents": docs, "question": user_question}, return_only_outputs=True)

    st.subheader("Answer:")
    st.write(response["output_text"])


# --- Streamlit UI ---

# File Uploader
st.sidebar.header("Document Upload")
uploaded_file = st.sidebar.file_uploader("Upload your document (.pdf, .docx, .txt)", type=["pdf", "docx", "txt"])

if uploaded_file:
    if not google_api_key:
        st.sidebar.warning("Please enter your Google API Key to proceed.")
    else:
        if st.sidebar.button("Process Document"):
            with st.spinner("Processing document... This may take a moment."):
                try:
                    # 1. Load Document
                    raw_documents = load_document(uploaded_file)

                    if raw_documents:
                        # 2. Chunking
                        text_chunks = get_text_chunks(raw_documents)

                        # 3. Embedding and Indexing
                        vector_store = get_vector_store(text_chunks)

                        # Store the vector store in the session state
                        st.session_state.vector_store = vector_store

                        st.sidebar.success("Document processed successfully! You can now ask questions.")
                    else:
                        st.sidebar.error("Failed to load the document.")
                except Exception as e:
                    st.sidebar.error(f"An error occurred during processing: {e}")

# Question Input
st.header("Ask a Question")
user_question = st.text_input("Type your question about the document here:")

if user_question:
    if not google_api_key:
        st.warning("Please provide a Google API Key in the sidebar to ask questions.")
    elif 'vector_store' not in st.session_state:
        st.warning("Please upload and process a document before asking a question.")
    else:
        handle_user_input(user_question)