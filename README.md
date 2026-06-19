# 📚 MultiDoc AI Chat

A Retrieval-Augmented Generation (RAG) chatbot that enables users to upload and query multiple documents using local or cloud-hosted Large Language Models (LLMs). The application combines vector search, Max Marginal Relevance (MMR) retrieval, cross-encoder reranking, and source-grounded response generation to deliver answers with citations.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green)

---

## Key Highlights

- Multi-document Retrieval-Augmented Generation (RAG) chatbot
- Supports PDF, DOCX, PPTX, TXT, and CSV documents
- Uses ChromaDB for vector storage and semantic retrieval
- Combines MMR retrieval with cross-encoder reranking
- Provides source-grounded answers with citations
- Supports both local and cloud-hosted LLMs

---

## Features

- **Multi-chat workspace** — create isolated chat sessions, each with its own document set and conversation history
- **Multi-format ingestion** — PDF, DOCX, PPTX, TXT, CSV
- **Retrieval pipeline** — MMR retrieval + cross-encoder reranking for high-quality, diverse context
- **Inline citations** — every answer references the source file, page, or slide
- **Transparent context** — collapsible "Retrieved Context" panel shows exactly what the model read
- **Multiple model providers** — Ollama (local), Groq, Google Gemini
- **Hot temperature control** — adjust creativity without re-ingesting documents

---

## Architecture

```
Documents
    │
    ▼
Document Loaders
    │
    ▼
Text Splitter
    │
    ▼
Embeddings (BGE Large)
    │
    ▼
Chroma Vector Store
    │
    ▼
MMR Retrieval
    │
    ▼
Cross Encoder Reranking
    │
    ▼
LLM
    │
    ▼
Answer + Citations
```

---

## Retrieval Pipeline

1. Extract text from uploaded documents
2. Split content into overlapping chunks
3. Generate embeddings using BAAI BGE Large
4. Store vectors in ChromaDB
5. Retrieve candidate chunks using MMR
6. Rerank results using a cross-encoder model
7. Generate grounded responses using the selected LLM
8. Return answers with citations and source references

---

## Supported Models

### Local

- Llama 3.2
- Llama 3.2:1B
- Mistral 7B
- Gemma 2

### Cloud

- Groq Llama 3.3 70B
- Groq Qwen 3 32B
- Gemini 2.5 Flash
- Gemini 2.5 Pro

---

## Quickstart

### 1. Clone the repository

```bash
git clone https://github.com/your-username/multidoc-ai-chat.git
cd multidoc-ai-chat
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** On first run, `sentence-transformers` will download the embedding model (~1.3 GB) and the cross-encoder (~80 MB) from HuggingFace Hub.

### 4. Configure API keys (optional)

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_key_here
GEMINI_API_KEY=your_gemini_key_here
```

API keys can also be entered directly in the sidebar at runtime.

### 5. (Optional) Set up Ollama for local models

```bash
# Install Ollama: https://ollama.ai
ollama pull llama3.2
```

### 6. Run the app

```bash
streamlit run app.py
```

---

## Project Structure

```
multidoc-ai-chat/
├── app.py              # Streamlit UI — page config, sidebar, chat rendering
├── rag.py              # RAG pipeline — loaders, embeddings, retrieval, LLM
├── requirements.txt    # Python dependencies
├── .env.example        # Example environment variables
└── README.md
```

---

## Tech Stack

- Streamlit
- LangChain
- ChromaDB
- HuggingFace Embeddings
- Sentence Transformers
- Ollama
- Groq
- Gemini

---

## License

This project is licensed under the MIT License. See the LICENSE file for details.