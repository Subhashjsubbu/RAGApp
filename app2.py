'''
This includes coding language selection so that we can ask if the coding looks good or any errors were present like that.
'''


import streamlit as st
import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter, Language
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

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
    """Loads a document from an uploaded file and returns its content."""
    try:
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
        os.remove(file_path)
        return documents
    except Exception as e:
        st.error(f"An error occurred while loading the document: {e}")
        return None


def get_text_chunks(documents, language_name):
    """Splits document content based on whether it is plain text or a specific code language."""

    if language_name == "Plain Text":
        # Use the standard text splitter for regular documents
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    else:
        # Use a language-specific splitter for code
        language_map = {
            "Python": Language.PYTHON,
            "JavaScript": Language.JS,
            "HTML": Language.HTML,
            "JAVA": Language.JAVA,
            "JS": Language.JS


            # Add other languages here as needed
        }
        selected_language = language_map.get(language_name)

        if selected_language:
            text_splitter = RecursiveCharacterTextSplitter.from_language(
                language=selected_language, chunk_size=1000, chunk_overlap=200
            )
        else:
            # Fallback to standard splitter if language not in map
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    return text_splitter.split_documents(documents)


def get_vector_store(text_chunks):
    """Generates embeddings and creates a Chroma vector store."""
    if not text_chunks:
        return None
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = Chroma.from_documents(documents=text_chunks, embedding=embeddings)
    return vector_store


def get_conversation_chain(vector_store):
    """Creates a conversational retrieval chain."""
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", google_api_key=google_api_key, temperature=0.3)

    # Memory to store chat history
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

    # The conversational chain
    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vector_store.as_retriever(),
        memory=memory
    )
    return conversation_chain


# --- Streamlit UI Initialization ---

if "conversation" not in st.session_state:
    st.session_state.conversation = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "document_processed" not in st.session_state:
    st.session_state.document_processed = False

# --- UI Layout ---

st.sidebar.header("Document Upload")

# Dropdown for language selection
language_options = ["Plain Text", "Python", "JavaScript", "HTML", "JAVA","JS"]
selected_lang = st.sidebar.selectbox(
    "Select the content type of the document:",
    language_options
)

uploaded_file = st.sidebar.file_uploader("Upload a document (.pdf, .docx, .txt)", type=["pdf", "docx", "txt"])

if uploaded_file is not None:
    if st.sidebar.button("Process Document"):
        if not google_api_key:
            st.sidebar.warning("Please enter your Google API Key first.")
        else:
            with st.spinner("Processing document..."):
                raw_documents = load_document(uploaded_file)
                if raw_documents:
                    # Pass the selected language to the function
                    text_chunks = get_text_chunks(raw_documents, selected_lang)
                    vector_store = get_vector_store(text_chunks)
                    if vector_store:
                        st.session_state.conversation = get_conversation_chain(vector_store)
                        st.session_state.document_processed = True
                        st.sidebar.success("Document processed! You can now start chatting.")
                    else:
                        st.sidebar.error("Could not create vector store.")
                else:
                    st.sidebar.error("Failed to load document.")

# --- Main chat interface ---

chat_container = st.container()
with chat_container:
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

st.markdown("---")

if st.session_state.document_processed:
    with st.form(key='my_form', clear_on_submit=True):
        user_question = st.text_area("Ask a question about your document:", key="user_question", height=150)
        submit_button = st.form_submit_button(label='Send')

    if submit_button and user_question:
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        with chat_container:
            with st.chat_message("user"):
                st.markdown(user_question)

        with chat_container:
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    if st.session_state.conversation:
                        response = st.session_state.conversation({'question': user_question})
                        ai_response = response['answer']
                        st.markdown(ai_response)
                        st.session_state.chat_history.append({"role": "assistant", "content": ai_response})
                    else:
                        st.error("Conversation chain not initialized.")

        st.rerun()

else:
    st.info("Please upload and process a document to begin the chat.")