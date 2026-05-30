"""
Financial RAG Platform — Streamlit Frontend

Interactive UI for the Financial RAG Platform with:
- PDF document upload and management
- Chat-based question answering
- Source citations and confidence scores
- Retrieved chunks viewer
"""

import io
import json
import time
from datetime import datetime

import requests
import streamlit as st

# ── Configuration ─────────────────────────────────────────────

API_BASE_URL = "http://localhost:8000"

# ── Page Configuration ────────────────────────────────────────

st.set_page_config(
    page_title="Financial RAG Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────

st.markdown("""
<style>
    /* Global font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main header */
    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #334155 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        border: 1px solid rgba(99, 102, 241, 0.2);
        box-shadow: 0 4px 24px rgba(0, 0, 0, 0.3);
    }
    .main-header h1 {
        color: #e2e8f0;
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .main-header p {
        color: #94a3b8;
        font-size: 1rem;
        margin-top: 0.5rem;
    }

    /* Confidence badge */
    .confidence-high {
        background: linear-gradient(135deg, #059669, #10b981);
        color: white;
        padding: 4px 14px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
    }
    .confidence-medium {
        background: linear-gradient(135deg, #d97706, #f59e0b);
        color: white;
        padding: 4px 14px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
    }
    .confidence-low {
        background: linear-gradient(135deg, #dc2626, #ef4444);
        color: white;
        padding: 4px 14px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
    }

    /* Source card */
    .source-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 12px 16px;
        margin: 6px 0;
        font-size: 0.9rem;
        color: #cbd5e1;
    }
    .source-card strong {
        color: #818cf8;
    }

    /* Chat messages */
    .user-msg {
        background: linear-gradient(135deg, #312e81, #4338ca);
        color: #e0e7ff;
        padding: 1rem 1.25rem;
        border-radius: 14px 14px 4px 14px;
        margin: 0.5rem 0;
        max-width: 85%;
        margin-left: auto;
        box-shadow: 0 2px 8px rgba(67, 56, 202, 0.3);
    }
    .bot-msg {
        background: #1e293b;
        border: 1px solid #334155;
        color: #e2e8f0;
        padding: 1rem 1.25rem;
        border-radius: 14px 14px 14px 4px;
        margin: 0.5rem 0;
        max-width: 85%;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2);
    }

    /* Stats card */
    .stats-card {
        background: linear-gradient(135deg, #1e293b, #0f172a);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.25rem;
        text-align: center;
    }
    .stats-card h3 {
        color: #818cf8;
        font-size: 1.8rem;
        margin: 0;
        font-weight: 700;
    }
    .stats-card p {
        color: #94a3b8;
        font-size: 0.85rem;
        margin: 0.25rem 0 0 0;
    }

    /* Sidebar styling */
    .sidebar-section {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 1rem;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Divider */
    .custom-divider {
        border: 0;
        height: 1px;
        background: linear-gradient(to right, transparent, #334155, transparent);
        margin: 1.5rem 0;
    }

    /* Document tag */
    .doc-tag {
        background: #312e81;
        color: #c7d2fe;
        padding: 3px 10px;
        border-radius: 6px;
        font-size: 0.8rem;
        display: inline-block;
        margin: 2px;
    }
</style>
""", unsafe_allow_html=True)


# ── Helper Functions ──────────────────────────────────────────


def get_api_url(endpoint: str) -> str:
    """Build full API URL."""
    return f"{API_BASE_URL}{endpoint}"


def check_api_health() -> dict | None:
    """Check if the backend API is healthy."""
    try:
        response = requests.get(get_api_url("/health"), timeout=5)
        if response.status_code == 200:
            return response.json()
    except requests.exceptions.ConnectionError:
        return None
    except Exception:
        return None
    return None


def upload_pdf(file) -> dict | None:
    """Upload a PDF file to the backend."""
    try:
        files = {"file": (file.name, file.getvalue(), "application/pdf")}
        response = requests.post(get_api_url("/upload"), files=files, timeout=120)
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Upload failed: {response.json().get('detail', 'Unknown error')}")
            return None
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to the backend API. Is it running?")
        return None
    except Exception as e:
        st.error(f"Upload error: {str(e)}")
        return None


def query_knowledge_base(question: str, top_k: int = 25) -> dict | None:
    """Query the knowledge base."""
    try:
        payload = {"question": question, "top_k": top_k}
        response = requests.post(
            get_api_url("/query"),
            json=payload,
            timeout=120,
        )
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Query failed: {response.json().get('detail', 'Unknown error')}")
            return None
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to the backend API. Is it running?")
        return None
    except Exception as e:
        st.error(f"Query error: {str(e)}")
        return None


def get_documents() -> list:
    """Get list of indexed documents."""
    try:
        response = requests.get(get_api_url("/documents"), timeout=10)
        if response.status_code == 200:
            return response.json()
    except Exception:
        pass
    return []


def delete_document(doc_id: str) -> bool:
    """Delete a document from the knowledge base."""
    try:
        response = requests.delete(
            get_api_url(f"/documents/{doc_id}"), timeout=30
        )
        return response.status_code == 200
    except Exception:
        return False


def get_confidence_badge(confidence: float) -> str:
    """Get HTML badge for confidence score."""
    pct = confidence * 100
    if confidence >= 0.7:
        return f'<span class="confidence-high">✓ Confidence: {pct:.0f}%</span>'
    elif confidence >= 0.4:
        return f'<span class="confidence-medium">⚠ Confidence: {pct:.0f}%</span>'
    else:
        return f'<span class="confidence-low">✗ Confidence: {pct:.0f}%</span>'


# ── Session State Initialization ──────────────────────────────

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "documents" not in st.session_state:
    st.session_state.documents = []


# ── Sidebar ───────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 📊 Financial RAG")
    st.markdown("---")

    # API Health Status
    health = check_api_health()
    if health:
        status = health.get("status", "unknown")
        if status == "healthy":
            st.success("🟢 API Connected")
        else:
            st.warning(f"🟡 API: {status}")
    else:
        st.error("🔴 API Disconnected")
        st.caption("Start the backend: `uvicorn backend.main:app --reload`")

    st.markdown("---")

    # ── Upload Section ────────────────────────────────────────
    st.markdown("### 📁 Upload Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload financial documents (PDF only, max 50MB each)",
        key="pdf_uploader",
    )

    if uploaded_files:
        if st.button("📤 Upload & Index", type="primary", use_container_width=True):
            for file in uploaded_files:
                with st.spinner(f"Processing {file.name}..."):
                    result = upload_pdf(file)
                    if result:
                        st.success(
                            f"✅ **{result['filename']}**\n"
                            f"📄 {result['num_pages']} pages → "
                            f"🧩 {result['num_chunks']} chunks"
                        )
                    else:
                        st.error(f"❌ Failed to upload {file.name}")

            # Refresh document list
            st.session_state.documents = get_documents()
            st.rerun()

    st.markdown("---")

    # ── Indexed Documents ─────────────────────────────────────
    st.markdown("### 📚 Indexed Documents")

    if st.button("🔄 Refresh", use_container_width=True):
        st.session_state.documents = get_documents()

    docs = st.session_state.documents or get_documents()
    st.session_state.documents = docs

    if docs:
        for doc in docs:
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(
                    f"**{doc['filename']}**  \n"
                    f"🧩 {doc['num_chunks']} chunks"
                )
            with col2:
                if st.button("🗑️", key=f"del_{doc['document_id']}", help="Delete"):
                    with st.spinner("Deleting..."):
                        if delete_document(doc["document_id"]):
                            st.success("Deleted!")
                            st.session_state.documents = get_documents()
                            st.rerun()
                        else:
                            st.error("Failed to delete")
            st.markdown("---")
    else:
        st.caption("No documents indexed yet. Upload PDFs above.")

    st.markdown("---")

    # ── Settings ──────────────────────────────────────────────
    st.markdown("### ⚙️ Settings")
    top_k = st.slider(
        "Results per query",
        min_value=5,
        max_value=50,
        value=25,
        step=5,
        help="Number of chunks to retrieve and rerank",
    )

    # Clear chat
    if st.button("🧹 Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()


# ── Main Content ──────────────────────────────────────────────

# Header
st.markdown("""
<div class="main-header">
    <h1>📊 Financial RAG Platform</h1>
    <p>AI-powered financial document analysis with hybrid search, cross-encoder reranking, and source citations</p>
</div>
""", unsafe_allow_html=True)

# Stats row
col1, col2, col3, col4 = st.columns(4)

total_docs = len(st.session_state.documents)
total_chunks = sum(d.get("num_chunks", 0) for d in st.session_state.documents)
total_queries = len([m for m in st.session_state.chat_history if m["role"] == "user"])

with col1:
    st.markdown(f"""
    <div class="stats-card">
        <h3>{total_docs}</h3>
        <p>Documents</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="stats-card">
        <h3>{total_chunks}</h3>
        <p>Chunks</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="stats-card">
        <h3>{total_queries}</h3>
        <p>Queries</p>
    </div>
    """, unsafe_allow_html=True)

with col4:
    api_status = "🟢" if health else "🔴"
    st.markdown(f"""
    <div class="stats-card">
        <h3>{api_status}</h3>
        <p>API Status</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)

# ── Chat Interface ────────────────────────────────────────────

st.markdown("### 💬 Ask Questions About Your Documents")

# Display chat history
for msg in st.session_state.chat_history:
    if msg["role"] == "user":
        with st.chat_message("user", avatar="👤"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(msg["content"])

            # Show metadata if available
            if "metadata" in msg:
                meta = msg["metadata"]

                # Confidence badge
                if "confidence" in meta:
                    st.markdown(
                        get_confidence_badge(meta["confidence"]),
                        unsafe_allow_html=True,
                    )

                # Processing time
                if "processing_time" in meta:
                    st.caption(f"⏱️ {meta['processing_time']:.1f}s")

                # Sources
                if "sources" in meta and meta["sources"]:
                    with st.expander("📎 Source Citations", expanded=False):
                        for src in meta["sources"]:
                            st.markdown(
                                f'<div class="source-card">'
                                f'<strong>📄 {src["filename"]}</strong> — '
                                f'Page {src["page_number"]} '
                                f'<span style="color:#818cf8;">'
                                f'(relevance: {src["relevance_score"]:.2f})</span>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )

                # Retrieved chunks
                if "chunks" in meta and meta["chunks"]:
                    with st.expander("🔍 Retrieved Chunks", expanded=False):
                        for i, chunk in enumerate(meta["chunks"]):
                            st.markdown(
                                f"**Chunk {i+1}** — "
                                f"`{chunk['source_file']}` Page {chunk['page']} "
                                f"(score: {chunk['score']:.3f})"
                            )
                            st.text(chunk["text"][:300] + "..." if len(chunk["text"]) > 300 else chunk["text"])
                            st.markdown("---")

                # Download answer
                if "answer" in meta:
                    answer_text = (
                        f"Question: {meta.get('query', 'N/A')}\n\n"
                        f"Answer: {meta['answer']}\n\n"
                        f"Confidence: {meta.get('confidence', 0):.0%}\n\n"
                        f"Sources:\n"
                    )
                    for src in meta.get("sources", []):
                        answer_text += f"  - {src['filename']} (Page {src['page_number']})\n"

                    st.download_button(
                        "💾 Download Answer",
                        data=answer_text,
                        file_name=f"answer_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                        mime="text/plain",
                        key=f"dl_{len(st.session_state.chat_history)}_{id(msg)}",
                    )

# ── Chat Input ────────────────────────────────────────────────

if question := st.chat_input(
    "Ask a question about your financial documents...",
    key="chat_input",
):
    # Add user message to history
    st.session_state.chat_history.append({
        "role": "user",
        "content": question,
    })

    # Display user message
    with st.chat_message("user", avatar="👤"):
        st.markdown(question)

    # Query the knowledge base
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("🔍 Searching documents & generating answer..."):
            result = query_knowledge_base(question, top_k=top_k)

        if result:
            # Display answer
            st.markdown(result["answer"])

            # Confidence badge
            confidence = result.get("confidence", 0)
            st.markdown(
                get_confidence_badge(confidence),
                unsafe_allow_html=True,
            )

            # Processing time
            proc_time = result.get("processing_time_seconds", 0)
            st.caption(f"⏱️ {proc_time:.1f}s")

            # Sources
            sources = result.get("sources", [])
            if sources:
                with st.expander("📎 Source Citations", expanded=True):
                    for src in sources:
                        st.markdown(
                            f'<div class="source-card">'
                            f'<strong>📄 {src["filename"]}</strong> — '
                            f'Page {src["page_number"]} '
                            f'<span style="color:#818cf8;">'
                            f'(relevance: {src["relevance_score"]:.2f})</span>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

            # Retrieved chunks
            chunks = result.get("retrieved_chunks", [])
            if chunks:
                with st.expander("🔍 Retrieved Chunks", expanded=False):
                    for i, chunk in enumerate(chunks):
                        st.markdown(
                            f"**Chunk {i+1}** — "
                            f"`{chunk['source_file']}` Page {chunk['page']} "
                            f"(score: {chunk['score']:.3f})"
                        )
                        st.text(
                            chunk["text"][:300] + "..."
                            if len(chunk["text"]) > 300
                            else chunk["text"]
                        )
                        st.markdown("---")

            # Download answer
            answer_text = (
                f"Question: {question}\n\n"
                f"Answer: {result['answer']}\n\n"
                f"Confidence: {confidence:.0%}\n\n"
                f"Sources:\n"
            )
            for src in sources:
                answer_text += f"  - {src['filename']} (Page {src['page_number']})\n"

            st.download_button(
                "💾 Download Answer",
                data=answer_text,
                file_name=f"answer_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
                key=f"dl_latest_{len(st.session_state.chat_history)}",
            )

            # Save to chat history
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": result["answer"],
                "metadata": {
                    "answer": result["answer"],
                    "sources": sources,
                    "confidence": confidence,
                    "processing_time": proc_time,
                    "chunks": chunks,
                    "query": question,
                },
            })
        else:
            error_msg = "Failed to get a response. Please check the backend API."
            st.error(error_msg)
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": error_msg,
            })

# ── Footer ────────────────────────────────────────────────────

st.markdown("---")
st.markdown(
    '<p style="text-align: center; color: #64748b; font-size: 0.8rem;">'
    "Financial RAG Platform v1.0.0 — "
    "Built with LangChain, ChromaDB, LlamaParse & Open-Source LLMs"
    "</p>",
    unsafe_allow_html=True,
)
