# Financial Retrieval-Augmented Generation (RAG) Platform

A production-grade, high-performance Financial Retrieval-Augmented Generation (RAG) platform designed for analyzing complex financial documents (e.g., annual reports, SEC filings, financial statements). The platform utilizes advanced parsing, hybrid retrieval, cross-encoder reranking, and large language models (LLMs) to provide precise answers with page-level citations and confidence scores.

---

## Key Features

- **Advanced Document Parsing:** Integrated with LlamaParse for high-fidelity markdown parsing of complex PDFs (tables, columns, and charts) with fallback to PyPDF.
- **Hybrid Retrieval Pipeline:** Combines dense vector search (semantic) with BM25 keyword search (lexical) using a custom normalization and fusion mechanism.
- **Cross-Encoder Reranking:** Reranks retrieved document chunks using `cross-encoder/ms-marco-MiniLM-L-6-v2` to select the most relevant context for generation.
- **Multi-LLM Support:** Out-of-the-box integration with Ollama (local), Hugging Face Inference API, and Google Gemini (cloud).
- **Traceable Citations:** Generates answers containing page-level citations, visual confidence ratings, and an interactive retrieved chunk explorer.
- **Dual RAG Service Modes:**
  - **Knowledge Base Mode:** Upload files once, index permanently, and query anytime.
  - **Runtime Mode:** Perform instant upload-and-query QA in a single runtime step.

---

## System Architecture

```mermaid
graph TD
    %% Ingestion Pipeline
    subgraph Ingestion Pipeline
        PDF[Upload PDF Document] --> Parser[Document Parser]
        Parser -->|LlamaParse / Fallback| Markdown[Markdown Content]
        Markdown --> Cleaner[Text Cleaner]
        Cleaner --> Chunker[Document Chunker]
        Chunker -->|Recursive Splitter| Chunks[Text Chunks]
        Chunks --> Embedding[Embedding Service]
        Embedding -->|BAAI/bge-small-en-v1.5| ChromaDB[(Persistent ChromaDB)]
    end

    %% Query Pipeline
    subgraph Retrieval & Generation
        Query[User Query] --> VectorSearch[Vector Search]
        Query --> BM25Search[BM25 Search]
        ChromaDB --> VectorSearch
        ChromaDB --> BM25Search
        VectorSearch -->|Dense Scores| Hybrid[Hybrid Searcher]
        BM25Search -->|Lexical Scores| Hybrid
        Hybrid -->|Fused & Normalized Scores| Reranker[Cross-Encoder Reranker]
        Reranker -->|Top-K Selected Context| Prompt[Prompt Builder]
        Query --> Prompt
        Prompt --> Generator[LLM Generator]
        Generator -->|Ollama / HuggingFace| LLM[Large Language Model]
        LLM --> Response[Response with Citations & Confidence]
    end
```

---

## Tech Stack

- **Backend:** FastAPI, Uvicorn, Pydantic, Python-multipart
- **Frontend:** Streamlit, Requests
- **RAG & Orchestration:** LangChain, LangChain Community, LangChain Core
- **Vector Database:** ChromaDB
- **Document Parsing:** LlamaParse, LlamaIndex Core, PyPDF fallback
- **Embeddings:** HuggingFace Sentence Transformers (`BAAI/bge-small-en-v1.5`)
- **Reranker:** MS-MARCO MiniLM Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
- **LLM Engine:** Ollama (local), Hugging Face Hub (cloud), or Google Gemini (cloud)

---

## Configuration Guide

The application is configured using environment variables. Create a `.env` file in the root directory by copying the provided `.env.example`:

```bash
cp .env.example .env
```

### Supported Settings

| Variable | Description | Default Value |
|---|---|---|
| `LLM_PROVIDER` | LLM service provider (`ollama`, `huggingface`, or `gemini`) | `ollama` |
| `GEMINI_API_KEY` | Google AI Studio API Key | *(empty)* |
| `OLLAMA_BASE_URL` | Base URL of local Ollama instance | `http://localhost:11434` |
| `OLLAMA_MODEL` | Local LLM model name | `deepseek-coder:latest` |
| `HF_API_TOKEN` | Hugging Face Hub token (required if HF provider chosen) | *(empty)* |
| `HF_MODEL` | Hugging Face model identifier | `meta-llama/Meta-Llama-3-8B-Instruct` |
| `LLAMA_CLOUD_API_KEY` | LlamaParse API Key (for high-fidelity parsing) | *(empty, uses fallback parser)* |
| `EMBEDDING_MODEL` | Hugging Face embedding model path/name | `BAAI/bge-small-en-v1.5` |
| `CHROMA_DB_PATH` | Path where ChromaDB persistent files are stored | `./chroma_db` |
| `CHROMA_COLLECTION` | Persistent collection name | `financial_docs` |
| `CHUNK_SIZE` | Target text length for document splitting | `1000` |
| `CHUNK_OVERLAP` | Character overlap between consecutive chunks | `200` |
| `VECTOR_WEIGHT` | Weights assigned to dense vector search in hybrid fusion | `0.7` |
| `BM25_WEIGHT` | Weights assigned to BM25 search in hybrid fusion | `0.3` |
| `TOP_K_RETRIEVAL` | Chunks retrieved before reranking | `50` |
| `TOP_K_RERANK` | Chunks retained after reranking (passed to LLM) | `5` |
| `MAX_FILE_SIZE_MB` | Maximum allowed file size for upload | `50` |
| `API_KEY` | Basic API authorization key for endpoints (optional) | *(empty)* |

---

## Getting Started

### Option A: Local Installation (Recommended for GPU support)

#### 1. Prerequisites
- Python 3.10 or 3.11 installed.
- Ollama installed and running on the host system:
  ```bash
  # Download Ollama: https://ollama.com
  # Pull the DeepSeek Coder model
  ollama pull deepseek-coder:latest
  ```

#### 2. Install Dependencies
Create a virtual environment and install the required Python libraries:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate
pip install -r requirements.txt
```

#### 3. Start the Platform
Run the platform using the helper startup script:
```bash
# On Unix-based systems:
chmod +x start.sh
./start.sh

# On Windows:
python -m uvicorn backend.main:app --port 8000 --reload
# (In another terminal)
python -m streamlit run frontend/streamlit_app.py
```
- API will be accessible at: `http://localhost:8000`
- API documentation will be available at: `http://localhost:8000/docs`
- Streamlit Frontend will be accessible at: `http://localhost:8501`

---

### Option B: Running with Docker Compose

To spin up the entire system (including the FastAPI backend and Streamlit frontend) inside Docker:

```bash
docker compose up --build
```

*Note: By default, the Docker network is configured to connect to your host machine's Ollama instance via `host.docker.internal`. Make sure Ollama is running on your host machine.*

---

## API Reference

The FastAPI backend exposes the following REST endpoints:

### 1. Health Check
- **Endpoint:** `GET /health`
- **Description:** Verifies service health and indicates the statuses of ChromaDB, embeddings, and the LLM provider.
- **Response:**
  ```json
  {
    "status": "healthy",
    "components": {
      "chroma_db": "connected",
      "embedding_model": "loaded",
      "llm_provider": "available"
    }
  }
  ```

### 2. Upload Document
- **Endpoint:** `POST /upload`
- **Description:** Uploads a PDF to parse, chunk, embed, and insert into the persistent collection.
- **Request (multipart/form-data):**
  - `file`: The PDF file binary
- **Response:**
  ```json
  {
    "document_id": "8a7c20ea9b4a...",
    "filename": "annual_report_2025.pdf",
    "num_chunks": 142,
    "status": "success"
  }
  ```

### 3. Query Knowledge Base
- **Endpoint:** `POST /query`
- **Description:** Performs hybrid retrieval, reranking, and runs LLM question answering over all indexed documents.
- **Request Body:**
  ```json
  {
    "question": "What was the year-over-year revenue growth in 2025?",
    "top_k": 5
  }
  ```
- **Response:**
  ```json
  {
    "answer": "According to the financial statements on page 14...",
    "sources": [
      {
        "filename": "annual_report_2025.pdf",
        "page_number": 14
      }
    ],
    "confidence": 0.89,
    "retrieved_chunks": [
      {
        "content": "Revenue grew by 12% YoY...",
        "source": "annual_report_2025.pdf",
        "page": 14,
        "score": 0.92
      }
    ]
  }
  ```

### 4. List Documents
- **Endpoint:** `GET /documents`
- **Description:** Lists all unique document filenames and IDs currently indexed in ChromaDB.
- **Response:**
  ```json
  [
    {
      "document_id": "8a7c20ea9b4a...",
      "filename": "annual_report_2025.pdf",
      "num_chunks": 142,
      "upload_date": "2026-05-29"
    }
  ]
  ```

### 5. Delete Document
- **Endpoint:** `DELETE /documents/{doc_id}`
- **Description:** Removes a document and all associated text chunks/embeddings from ChromaDB.
- **Response:**
  ```json
  {
    "status": "deleted",
    "document_id": "8a7c20ea9b4a..."
  }
  ```

---

## Running Unit Tests

Unit tests are written with `pytest` and mock external services (LlamaParse, LLMs, SentenceTransformers).

Run unit tests locally:
```bash
pytest tests/ -v
```
