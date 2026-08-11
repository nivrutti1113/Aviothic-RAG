"""
Production-Ready RAG Chatbot powered by LangChain, Streamlit, Chroma, OpenAI, Google Gemini & HuggingFace
"""

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

import os
import glob
import shutil
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file if available
load_dotenv()

import streamlit as st

# LangChain core & prompts with fallbacks
try:
    from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
except ImportError:
    from langchain.prompts import PromptTemplate, ChatPromptTemplate

# Chains & Memory with fallbacks
try:
    from langchain.chains import ConversationalRetrievalChain
except (ImportError, ModuleNotFoundError, AttributeError):
    try:
        from langchain_community.chains import ConversationalRetrievalChain
    except (ImportError, ModuleNotFoundError, AttributeError):
        try:
            from langchain.chains.conversational_retrieval.base import ConversationalRetrievalChain
        except (ImportError, ModuleNotFoundError, AttributeError):
            ConversationalRetrievalChain = None

try:
    from langchain.memory import ConversationBufferMemory, ConversationSummaryBufferMemory
except (ImportError, ModuleNotFoundError, AttributeError):
    try:
        from langchain_community.memory import ConversationBufferMemory, ConversationSummaryBufferMemory
    except (ImportError, ModuleNotFoundError, AttributeError):
        try:
            from langchain_core.memory import ConversationBufferMemory, ConversationSummaryBufferMemory
        except (ImportError, ModuleNotFoundError, AttributeError):
            ConversationBufferMemory = None
            ConversationSummaryBufferMemory = None

# Document loaders
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    DirectoryLoader,
    CSVLoader,
    Docx2txtLoader,
)

# Text splitters with fallbacks
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter, CharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter, CharacterTextSplitter

# Chroma Vectorstore (try langchain_chroma first, fallback to community)
try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma

# Embeddings & LLM imports with graceful fallbacks
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

# HuggingFace imports (try langchain_huggingface first)
try:
    from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint
except ImportError:
    from langchain_community.embeddings import HuggingFaceInferenceAPIEmbeddings as HuggingFaceEmbeddings
    from langchain_community.llms import HuggingFaceHub as HuggingFaceEndpoint

# Retrievers & Compression
try:
    from langchain.retrievers.document_compressors import DocumentCompressorPipeline, EmbeddingsFilter
    from langchain.retrievers import ContextualCompressionRetriever
except (ImportError, ModuleNotFoundError, AttributeError):
    try:
        from langchain_classic.retrievers.document_compressors import DocumentCompressorPipeline, EmbeddingsFilter
        from langchain_classic.retrievers import ContextualCompressionRetriever
    except (ImportError, ModuleNotFoundError, AttributeError):
        try:
            from langchain_community.document_compressors import EmbeddingsFilter
            from langchain_community.retrievers import ContextualCompressionRetriever
            DocumentCompressorPipeline = None
        except (ImportError, ModuleNotFoundError, AttributeError):
            DocumentCompressorPipeline = None
            EmbeddingsFilter = None
            ContextualCompressionRetriever = None

try:
    from langchain_community.document_transformers import EmbeddingsRedundantFilter, LongContextReorder
except (ImportError, ModuleNotFoundError, AttributeError):
    try:
        from langchain_classic.document_transformers import EmbeddingsRedundantFilter, LongContextReorder
    except (ImportError, ModuleNotFoundError, AttributeError):
        EmbeddingsRedundantFilter = None
        LongContextReorder = None

# Cohere Rerank
try:
    from langchain_cohere import CohereRerank
except ImportError:
    try:
        from langchain_community.document_compressors import CohereRerank
    except ImportError:
        CohereRerank = None


####################################################################
#                    Paths & Constants
####################################################################
BASE_DIR = Path(__file__).resolve().parent
TMP_DIR = BASE_DIR.joinpath("data", "tmp")
LOCAL_VECTOR_STORE_DIR = BASE_DIR.joinpath("data", "vector_stores")

TMP_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

LIST_LLM_PROVIDERS = [
    "OpenAI",
    "Google Generative AI",
    "HuggingFace",
]

EMBEDDING_OPTIONS = [
    "Default (Matches Provider)",
    "🤗 Local Sentence-Transformers (Free / Offline - all-MiniLM-L6-v2)",
    "OpenAI Embeddings",
    "Google Embeddings (text-embedding-004)",
]

DICT_WELCOME_MESSAGE = {
    "English": "Hello! I am your RAG Assistant. Upload your documents or select an existing vector store to start asking questions.",
    "French": "Bonjour ! Je suis votre assistant RAG. Téléchargez vos documents ou sélectionnez une base vectorielle existante pour poser vos questions.",
    "Spanish": "¡Hola! Soy tu asistente RAG. Sube tus documentos o selecciona un almacén de vectores existente para comenzar.",
    "German": "Hallo! Ich bin Ihr RAG-Assistent. Laden Sie Ihre Dokumente hoch oder wählen Sie einen bestehenden Vektorspeicher aus.",
    "Arabic": "مرحبا! أنا مساعد RAG الخاص بك. قم بتحميل مستنداتك أو حدد متجر متجهات موجود للبدء.",
    "Chinese": "你好！我是你的 RAG 助手。上传你的文档或选择已有的向量库开始提问。",
    "Japanese": "こんにちは！RAGアシスタントです。ドキュメントをアップロードするか、既存のベクター保存を選択してください。",
}

LIST_RETRIEVER_TYPES = [
    "Vectorstore backed retriever",
    "Contextual compression pipeline",
    "Cohere reranker",
]


####################################################################
#                 Streamlit Session State Setup
####################################################################
def init_session_state():
    """Safely initialize all persistent session state keys."""
    if "openai_api_key" not in st.session_state:
        st.session_state.openai_api_key = os.environ.get("OPENAI_API_KEY", "")
    if "google_api_key" not in st.session_state:
        st.session_state.google_api_key = os.environ.get("GOOGLE_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
    if "hf_api_key" not in st.session_state:
        st.session_state.hf_api_key = os.environ.get("HUGGINGFACEHUB_API_TOKEN", os.environ.get("HF_TOKEN", ""))
    if "cohere_api_key" not in st.session_state:
        st.session_state.cohere_api_key = os.environ.get("COHERE_API_KEY", "")

    if "LLM_provider" not in st.session_state:
        st.session_state.LLM_provider = "OpenAI"
    if "selected_model" not in st.session_state:
        st.session_state.selected_model = "gpt-4o-mini"
    if "temperature" not in st.session_state:
        st.session_state.temperature = 0.3
    if "top_p" not in st.session_state:
        st.session_state.top_p = 0.95
    if "assistant_language" not in st.session_state:
        st.session_state.assistant_language = "English"
    if "retriever_type" not in st.session_state:
        st.session_state.retriever_type = "Vectorstore backed retriever"
    if "embedding_choice" not in st.session_state:
        st.session_state.embedding_choice = EMBEDDING_OPTIONS[0]

    if "chain" not in st.session_state:
        st.session_state.chain = None
    if "memory" not in st.session_state:
        st.session_state.memory = None
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "active_vectorstore_name" not in st.session_state:
        st.session_state.active_vectorstore_name = ""
    if "error_message" not in st.session_state:
        st.session_state.error_message = ""
    if "messages" not in st.session_state:
        st.session_state.messages = []


####################################################################
#                    Helper Functions
####################################################################
def delete_temp_files():
    """Safely clear temp upload folder."""
    files = glob.glob(TMP_DIR.as_posix() + "/*")
    for f in files:
        try:
            if os.path.isfile(f):
                os.remove(f)
            elif os.path.isdir(f):
                shutil.rmtree(f)
        except Exception:
            pass


def get_available_vectorstores():
    """List all stored Chroma databases in data/vector_stores."""
    stores = []
    if LOCAL_VECTOR_STORE_DIR.exists():
        for item in LOCAL_VECTOR_STORE_DIR.iterdir():
            if item.is_dir() and not item.name.startswith("."):
                stores.append(item.name)
    return sorted(stores)


def langchain_document_loader():
    """Load documents from TMP_DIR using LangChain loaders."""
    documents = []

    txt_loader = DirectoryLoader(
        TMP_DIR.as_posix(), glob="**/*.txt", loader_cls=TextLoader, show_progress=False
    )
    documents.extend(txt_loader.load())

    pdf_loader = DirectoryLoader(
        TMP_DIR.as_posix(), glob="**/*.pdf", loader_cls=PyPDFLoader, show_progress=False
    )
    documents.extend(pdf_loader.load())

    csv_loader = DirectoryLoader(
        TMP_DIR.as_posix(),
        glob="**/*.csv",
        loader_cls=CSVLoader,
        show_progress=False,
        loader_kwargs={"encoding": "utf-8", "autodetect_encoding": True},
    )
    documents.extend(csv_loader.load())

    doc_loader = DirectoryLoader(
        TMP_DIR.as_posix(),
        glob="**/*.docx",
        loader_cls=Docx2txtLoader,
        show_progress=False,
    )
    documents.extend(doc_loader.load())

    return documents


def split_documents_to_chunks(documents):
    """Split documents into chunks using RecursiveCharacterTextSplitter."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150, add_start_index=True
    )
    chunks = text_splitter.split_documents(documents)
    return chunks


def select_embeddings_model():
    """Dynamically select embeddings based on user choice & credentials."""
    choice = st.session_state.embedding_choice

    if "Local Sentence-Transformers" in choice:
        return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    if choice == "OpenAI Embeddings" or (choice == EMBEDDING_OPTIONS[0] and st.session_state.LLM_provider == "OpenAI"):
        api_key = st.session_state.openai_api_key
        if not api_key:
            raise ValueError("OpenAI API key is missing. Please enter it in the sidebar.")
        return OpenAIEmbeddings(api_key=api_key)

    if choice == "Google Embeddings (text-embedding-004)" or (choice == EMBEDDING_OPTIONS[0] and st.session_state.LLM_provider == "Google Generative AI"):
        api_key = st.session_state.google_api_key
        if not api_key:
            raise ValueError("Google API key is missing. Please enter it in the sidebar.")
        return GoogleGenerativeAIEmbeddings(
            model="models/text-embedding-004", google_api_key=api_key
        )

    # Hugging Face default or fallback
    if st.session_state.hf_api_key:
        return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Final fallback: Local free embeddings
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def Vectorstore_backed_retriever(vectorstore, search_type="similarity", k=6):
    """Create base vectorstore retriever."""
    return vectorstore.as_retriever(
        search_type=search_type, search_kwargs={"k": k}
    )


def create_compression_retriever(embeddings, base_retriever, chunk_size=500, k=8):
    """Build a ContextualCompressionRetriever pipeline."""
    splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=50, separator=". ")
    redundant_filter = EmbeddingsRedundantFilter(embeddings=embeddings)
    relevant_filter = EmbeddingsFilter(embeddings=embeddings, k=k)
    reordering = LongContextReorder()

    pipeline_compressor = DocumentCompressorPipeline(
        transformers=[splitter, redundant_filter, relevant_filter, reordering]
    )
    return ContextualCompressionRetriever(
        base_compressor=pipeline_compressor, base_retriever=base_retriever
    )


def CohereRerank_retriever(base_retriever, cohere_api_key, top_n=6):
    """Build Cohere Reranker retriever."""
    if not cohere_api_key:
        raise ValueError("Cohere API Key is required for Cohere Reranker.")
    if CohereRerank is None:
        raise ValueError("CohereRerank is not installed.")
    compressor = CohereRerank(
        cohere_api_key=cohere_api_key, model="rerank-v3.5", top_n=top_n
    )
    return ContextualCompressionRetriever(
        base_compressor=compressor, base_retriever=base_retriever
    )


def create_retriever(vector_store, embeddings, retriever_type="Vectorstore backed retriever"):
    """Instantiate requested retriever type."""
    base_retriever = Vectorstore_backed_retriever(
        vectorstore=vector_store, search_type="similarity", k=8
    )

    if retriever_type == "Vectorstore backed retriever":
        return base_retriever
    elif retriever_type == "Contextual compression pipeline":
        return create_compression_retriever(
            embeddings=embeddings, base_retriever=base_retriever, k=8
        )
    elif retriever_type == "Cohere reranker":
        return CohereRerank_retriever(
            base_retriever=base_retriever,
            cohere_api_key=st.session_state.cohere_api_key,
            top_n=6,
        )
    return base_retriever


def create_memory(model_name="gpt-4o-mini"):
    """Create conversation memory."""
    if "gpt" in model_name.lower():
        return ConversationSummaryBufferMemory(
            max_token_limit=1500,
            llm=ChatOpenAI(
                model_name=model_name,
                openai_api_key=st.session_state.openai_api_key,
                temperature=0.1,
            ),
            return_messages=True,
            memory_key="chat_history",
            output_key="answer",
            input_key="question",
        )
    return ConversationBufferMemory(
        return_messages=True,
        memory_key="chat_history",
        output_key="answer",
        input_key="question",
    )


def answer_template(language="English"):
    """Construct multi-lingual RAG prompt template."""
    return f"""You are a helpful, professional AI assistant answering questions based strictly on the retrieved context below.
If the context does not contain enough information to answer the question accurately, explain what is missing rather than hallucinating.

<context>
{{chat_history}}

{{context}}
</context>

Question: {{question}}

Respond in: {language}.
Answer:"""


def create_ConversationalRetrievalChain(retriever, language="English"):
    """Build ConversationalRetrievalChain."""
    condense_question_prompt = PromptTemplate(
        input_variables=["chat_history", "question"],
        template="""Given the conversation history and a follow up question, rephrase the follow up question to be a standalone question in its original language.

Chat History:
{chat_history}

Follow Up Input: {question}
Standalone Question:""",
    )

    answer_prompt = ChatPromptTemplate.from_template(answer_template(language=language))
    memory = create_memory(st.session_state.selected_model)

    provider = st.session_state.LLM_provider
    model = st.session_state.selected_model
    temp = st.session_state.temperature
    top_p = st.session_state.top_p

    if provider == "OpenAI":
        if not st.session_state.openai_api_key:
            raise ValueError("OpenAI API Key is missing. Please provide it in the sidebar.")
        standalone_llm = ChatOpenAI(
            api_key=st.session_state.openai_api_key, model=model, temperature=0.1
        )
        response_llm = ChatOpenAI(
            api_key=st.session_state.openai_api_key,
            model=model,
            temperature=temp,
            model_kwargs={"top_p": top_p},
        )
    elif provider == "Google Generative AI":
        if not st.session_state.google_api_key:
            raise ValueError("Google Gemini API Key is missing. Please provide it in the sidebar.")
        standalone_llm = ChatGoogleGenerativeAI(
            google_api_key=st.session_state.google_api_key,
            model=model,
            temperature=0.1,
        )
        response_llm = ChatGoogleGenerativeAI(
            google_api_key=st.session_state.google_api_key,
            model=model,
            temperature=temp,
            top_p=top_p,
        )
    elif provider == "HuggingFace":
        if not st.session_state.hf_api_key:
            raise ValueError("HuggingFace API Key is missing. Please provide it in the sidebar.")
        standalone_llm = HuggingFaceEndpoint(
            repo_id=model,
            huggingfacehub_api_token=st.session_state.hf_api_key,
            temperature=0.1,
            max_new_tokens=512,
        )
        response_llm = HuggingFaceEndpoint(
            repo_id=model,
            huggingfacehub_api_token=st.session_state.hf_api_key,
            temperature=temp,
            max_new_tokens=1024,
        )
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    chain = ConversationalRetrievalChain.from_llm(
        condense_question_prompt=condense_question_prompt,
        combine_docs_chain_kwargs={"prompt": answer_prompt},
        condense_question_llm=standalone_llm,
        llm=response_llm,
        memory=memory,
        retriever=retriever,
        chain_type="stuff",
        verbose=False,
        return_source_documents=True,
    )

    return chain, memory


def clear_chat_history():
    """Clear chat UI history and internal memory."""
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": DICT_WELCOME_MESSAGE.get(
                st.session_state.assistant_language, DICT_WELCOME_MESSAGE["English"]
            ),
        }
    ]
    if st.session_state.memory is not None:
        try:
            st.session_state.memory.clear()
        except Exception:
            pass


def load_vectorstore_by_name(store_name):
    """Load an existing vectorstore from local directory."""
    store_path = LOCAL_VECTOR_STORE_DIR.joinpath(store_name)
    if not store_path.exists():
        raise FileNotFoundError(f"Vectorstore '{store_name}' does not exist at {store_path}")

    embeddings = select_embeddings_model()
    vector_store = Chroma(
        embedding_function=embeddings, persist_directory=store_path.as_posix()
    )
    retriever = create_retriever(
        vector_store=vector_store,
        embeddings=embeddings,
        retriever_type=st.session_state.retriever_type,
    )
    chain, memory = create_ConversationalRetrievalChain(
        retriever=retriever, language=st.session_state.assistant_language
    )

    st.session_state.vector_store = vector_store
    st.session_state.chain = chain
    st.session_state.memory = memory
    st.session_state.active_vectorstore_name = store_name
    clear_chat_history()


def process_and_create_vectorstore(files, store_name):
    """Ingest uploaded files and save Chroma vectorstore."""
    delete_temp_files()

    for uploaded_file in files:
        file_path = TMP_DIR.joinpath(uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

    documents = langchain_document_loader()
    if not documents:
        raise ValueError("No readable content could be extracted from uploaded files.")

    chunks = split_documents_to_chunks(documents)
    embeddings = select_embeddings_model()

    persist_directory = LOCAL_VECTOR_STORE_DIR.joinpath(store_name).as_posix()

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
    )

    retriever = create_retriever(
        vector_store=vector_store,
        embeddings=embeddings,
        retriever_type=st.session_state.retriever_type,
    )
    chain, memory = create_ConversationalRetrievalChain(
        retriever=retriever, language=st.session_state.assistant_language
    )

    st.session_state.vector_store = vector_store
    st.session_state.chain = chain
    st.session_state.memory = memory
    st.session_state.active_vectorstore_name = store_name
    clear_chat_history()

    return len(documents), len(chunks)


####################################################################
#                        UI Components
####################################################################
def apply_custom_css():
    """Inject custom responsive CSS styling."""
    st.markdown(
        """
        <style>
        .main .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1100px;
        }
        .stBadge {
            background-color: #e0f2fe;
            color: #0369a1;
            padding: 4px 10px;
            border-radius: 6px;
            font-weight: 600;
        }
        .source-card {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 12px;
            margin-bottom: 8px;
            font-size: 0.9em;
        }
        div[data-testid="stSidebarNav"] {
            display: none;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar():
    """Render the configuration sidebar."""
    with st.sidebar:
        st.header("⚙️ Configuration")
        st.caption("Retrieve and Chat with your custom documents")
        st.divider()

        # LLM Provider Selection
        provider = st.radio(
            "Select LLM Provider",
            LIST_LLM_PROVIDERS,
            index=LIST_LLM_PROVIDERS.index(st.session_state.LLM_provider),
        )
        st.session_state.LLM_provider = provider

        # Credentials & Model selection per provider
        if provider == "OpenAI":
            st.session_state.openai_api_key = st.text_input(
                "OpenAI API Key",
                value=st.session_state.openai_api_key,
                type="password",
                placeholder="sk-...",
            )
            models = ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"]
            st.session_state.selected_model = st.selectbox(
                "Select Model", models, index=0
            )

        elif provider == "Google Generative AI":
            st.session_state.google_api_key = st.text_input(
                "Google Gemini API Key",
                value=st.session_state.google_api_key,
                type="password",
                placeholder="AIzaSy...",
            )
            models = ["gemini-1.5-flash", "gemini-1.5-pro", "gemini-2.0-flash"]
            st.session_state.selected_model = st.selectbox(
                "Select Model", models, index=0
            )

        elif provider == "HuggingFace":
            st.session_state.hf_api_key = st.text_input(
                "HuggingFace Token",
                value=st.session_state.hf_api_key,
                type="password",
                placeholder="hf_...",
            )
            models = [
                "mistralai/Mistral-7B-Instruct-v0.2",
                "meta-llama/Meta-Llama-3-8B-Instruct",
                "HuggingFaceH4/zephyr-7b-beta",
            ]
            st.session_state.selected_model = st.selectbox(
                "Select Model", models, index=0
            )

        with st.expander("🛠️ Advanced Settings & Hyperparameters"):
            st.session_state.temperature = st.slider(
                "Temperature", 0.0, 1.0, st.session_state.temperature, 0.05
            )
            st.session_state.top_p = st.slider(
                "Top-P", 0.0, 1.0, st.session_state.top_p, 0.05
            )
            st.session_state.embedding_choice = st.selectbox(
                "Embeddings Model", EMBEDDING_OPTIONS
            )
            st.session_state.assistant_language = st.selectbox(
                "Assistant Response Language",
                list(DICT_WELCOME_MESSAGE.keys()),
                index=list(DICT_WELCOME_MESSAGE.keys()).index(
                    st.session_state.assistant_language
                ),
            )

        st.divider()
        st.subheader("🔍 Retriever Options")
        st.session_state.retriever_type = st.selectbox(
            "Retriever Type",
            LIST_RETRIEVER_TYPES,
            index=LIST_RETRIEVER_TYPES.index(st.session_state.retriever_type),
        )

        if st.session_state.retriever_type == "Cohere reranker":
            st.session_state.cohere_api_key = st.text_input(
                "Cohere API Key",
                value=st.session_state.cohere_api_key,
                type="password",
                placeholder="Insert Cohere key...",
            )

        st.write("")
        if st.session_state.active_vectorstore_name:
            st.success(f"🟢 Active DB: **{st.session_state.active_vectorstore_name}**")
        else:
            st.info("🔴 No Vectorstore active")


def render_main_content():
    """Render main body tabbed interface for ingestion and chat."""
    st.title("🤖 Production RAG Chatbot")
    st.caption("Powered by LangChain, Chroma Vector Store, OpenAI, Gemini & HuggingFace")

    tab_chat, tab_new_store, tab_manage_stores = st.tabs(
        ["💬 Chat Assistant", "➕ Create Vectorstore", "📂 Manage Vectorstores"]
    )

    # TAB 1: Chat Assistant
    with tab_chat:
        col_title, col_clear = st.columns([8, 2])
        with col_title:
            if st.session_state.active_vectorstore_name:
                st.subheader(f"Chatting with: `{st.session_state.active_vectorstore_name}`")
            else:
                st.subheader("Chatting (No Vectorstore Loaded)")
        with col_clear:
            if st.button("🧹 Clear Chat", use_container_width=True):
                clear_chat_history()
                st.rerun()

        if not st.session_state.messages:
            clear_chat_history()

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if prompt := st.chat_input("Ask a question about your documents..."):
            if st.session_state.chain is None:
                st.warning(
                    "⚠️ No active Vectorstore loaded. Please create a new Vectorstore or load an existing one in the tabs above."
                )
            else:
                st.session_state.messages.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)

                with st.chat_message("assistant"):
                    with st.spinner("Searching context & generating response..."):
                        try:
                            res = st.session_state.chain.invoke({"question": prompt})
                            answer = res.get("answer", "")
                            source_docs = res.get("source_documents", [])

                            st.markdown(answer)
                            st.session_state.messages.append(
                                {"role": "assistant", "content": answer}
                            )

                            if source_docs:
                                with st.expander(f"📑 View {len(source_docs)} Source Documents"):
                                    for idx, doc in enumerate(source_docs, 1):
                                        source_name = doc.metadata.get("source", "Unknown Source")
                                        page_num = doc.metadata.get("page", None)
                                        page_str = f" (Page {page_num + 1})" if page_num is not None else ""
                                        
                                        st.markdown(
                                            f"**[{idx}] Source: {os.path.basename(source_name)}{page_str}**"
                                        )
                                        st.caption(doc.page_content[:400] + ("..." if len(doc.page_content) > 400 else ""))
                                        st.divider()

                        except Exception as e:
                            st.error(f"Error generating answer: {str(e)}")

    # TAB 2: Create Vectorstore
    with tab_new_store:
        st.subheader("Upload Documents & Build Chroma Vectorstore")

        uploaded_files = st.file_uploader(
            "Select Documents (PDF, TXT, DOCX, CSV)",
            type=["pdf", "txt", "docx", "csv"],
            accept_multiple_files=True,
        )

        store_name_input = st.text_input(
            "Vectorstore Name",
            placeholder="e.g., company_handbook_v1",
            help="Give a unique identifier for this vector store collection.",
        )

        if st.button("🚀 Process & Ingest Vectorstore", type="primary", use_container_width=True):
            if not uploaded_files:
                st.error("Please upload at least one document.")
            elif not store_name_input.strip():
                st.error("Please enter a valid Vectorstore name.")
            else:
                with st.spinner("Extracting text, splitting chunks, generating embeddings..."):
                    try:
                        clean_name = store_name_input.strip().replace(" ", "_")
                        doc_count, chunk_count = process_and_create_vectorstore(
                            uploaded_files, clean_name
                        )
                        st.success(
                            f"✅ Created Vectorstore **{clean_name}** successfully! ({doc_count} documents, {chunk_count} text chunks)"
                        )
                        st.info("Head over to the **💬 Chat Assistant** tab to start querying your data.")
                    except Exception as err:
                        st.error(f"Failed to create Vectorstore: {str(err)}")

    # TAB 3: Manage Vectorstores
    with tab_manage_stores:
        st.subheader("Existing Vectorstores")
        existing_stores = get_available_vectorstores()

        if not existing_stores:
            st.info("No saved Vectorstores found in `data/vector_stores/`.")
        else:
            selected_store = st.selectbox("Select a Vectorstore to Load", existing_stores)

            col_load, col_del = st.columns([1, 1])

            with col_load:
                if st.button("📥 Load Vectorstore", type="primary", use_container_width=True):
                    with st.spinner(f"Loading '{selected_store}'..."):
                        try:
                            load_vectorstore_by_name(selected_store)
                            st.success(f"Loaded **{selected_store}** successfully!")
                        except Exception as e:
                            st.error(f"Error loading vectorstore: {str(e)}")

            with col_del:
                if st.button("🗑️ Delete Vectorstore", use_container_width=True):
                    target_dir = LOCAL_VECTOR_STORE_DIR.joinpath(selected_store)
                    try:
                        shutil.rmtree(target_dir)
                        if st.session_state.active_vectorstore_name == selected_store:
                            st.session_state.active_vectorstore_name = ""
                            st.session_state.chain = None
                            st.session_state.vector_store = None
                        st.success(f"Deleted **{selected_store}**.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to delete: {str(e)}")


####################################################################
#                            Main App
####################################################################
def main():
    st.set_page_config(
        page_title="RAG Chatbot with LangChain",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_session_state()
    apply_custom_css()
    render_sidebar()
    render_main_content()


# Vercel serverless entrypoint exports
def handler(req=None, res=None):
    return "RAG Chatbot Application"

app = handler
application = handler

if __name__ == "__main__":
    main()

