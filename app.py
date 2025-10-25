import streamlit as st
import os
import time
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser

# --- ENV & API KEYS ---
if 'GROQ_API_KEY' not in os.environ:
    from dotenv import load_dotenv
    load_dotenv()

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
HF_TOKEN = os.environ.get("HF_TOKEN")

# --- SIDEBAR (Added Information) ---
with st.sidebar:
    st.title("About This App")
    st.markdown("""
    This is a Retrieval-Augmented Generation (RAG) chatbot. It lets you chat with a specific set of research papers.

    **How it works:**
    1.  **Pre-processing:** The research papers were loaded and split into chunks. Each chunk was converted into a vector embedding (a list of numbers) and stored in a FAISS vector database.
    2.  **Runtime (RAG):**
        -   When you ask a question, your query is embedded.
        -   The FAISS database finds the most relevant text chunks from the papers.
        -   These chunks (the "context") and your question are passed to the LLM.
        -   The LLM generates an answer *based only on the provided context*.

    **Source Documents:**
    The knowledge base for this app comes from the following papers:
    -   *A Comprehensive Overview of Large Language Models* (Naveed et al., 2024)
    -   *Attention Is All You Need* (Vaswani et al., 2017)

    **Tech Stack:**
    -   **LLM:** Llama 3.1 8B (via Groq)
    -   **Embeddings:** Hugging Face `all-MiniLM-L6-v2`
    -   **Vector Store:** FAISS
    -   **Orchestration:** LangChain (LCEL)
    -   **UI:** Streamlit
    """)
    st.markdown("---")
    st.markdown("⚠️ **Note:** The app answers *only* based on the pre-loaded documents. It may not be perfect and can sometimes 'hallucinate' or miss context.")

# --- @st.cache_resource to load models only once ---
@st.cache_resource
def load_models_and_index():
    # Load Embeddings
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # Load the local FAISS index
    vectorstore = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)

    # Load the LLM
    llm = ChatGroq(groq_api_key=GROQ_API_KEY, model_name="llama-3.1-8b-instant")

    return vectorstore, llm

# --- App Title ---
st.title("RAG Document Q&A With Groq And Llama3")

# --- Load everything and get retriever ---
try:
    vectorstore, llm = load_models_and_index()
    retriever = vectorstore.as_retriever()
except Exception as e:
    st.error(f"Error loading models or index: {e}")
    st.stop()

# --- Define the Prompt and RAG Chain ---
prompt = ChatPromptTemplate.from_template(
    """
    Answer the questions based on the provided context only.
    Please provide the most accurate respone based on the question
    <context>
    {context}
    <context>
    Question:{input}
    """
)

# RAG Chain
rag_chain = (
    {
        "context": retriever,
        "input": RunnablePassthrough()
    }
    | RunnablePassthrough.assign(
        answer=(prompt | llm | StrOutputParser())
      )
)

# --- App logic ---
user_prompt = st.text_input("Enter your query from the research paper")

if user_prompt:
    with st.spinner("Finding answer..."):
        start = time.process_time()

        response = rag_chain.invoke(user_prompt)

        response_time = time.process_time() - start
        st.write(response['answer'])

        with st.expander("Document similarity Search"):
            st.write(f"Response time: {response_time:.2f} seconds")
            for i, doc in enumerate(response['context']):
                st.write(f"--- Document {i+1} ---")
                st.write(doc.page_content)

