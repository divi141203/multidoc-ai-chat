from __future__ import annotations

import os
import shutil
import tempfile
import uuid
from typing import Any, Dict, List, Optional

import streamlit as st
from dotenv import load_dotenv

from rag import RAGEngine

load_dotenv()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SUPPORTED_TYPES = ["pdf", "docx", "pptx", "txt", "csv"]

FREE_MODELS: Dict[str, Dict[str, str]] = {
    "🦙 Llama 3.2 (Ollama - Local)": {"provider": "ollama", "model": "llama3.2"},
    "🦙 Llama 3.2:1b (Ollama - Lightweight)": {"provider": "ollama", "model": "llama3.2:1b"},
    "🐬 Mistral 7B (Ollama - Local)": {"provider": "ollama", "model": "mistral"},
    "🔮 Gemma 2 (Ollama - Local)": {"provider": "ollama", "model": "gemma2"},
    "⚡ Groq - Llama 3.3 70B": {"provider": "groq", "model": "llama-3.3-70b-versatile"},
    "⚡ Qwen 3 32B": {"provider": "groq", "model": "qwen/qwen3-32b"},
    "✨ Gemini 2.5 Flash": {"provider": "gemini", "model": "gemini-2.5-flash"},
    "✨ Gemini 2.5 Pro": {"provider": "gemini", "model": "gemini-2.5-pro"},
}

MODEL_KEYS = list(FREE_MODELS.keys())


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------


def configure_page() -> None:
    st.set_page_config(
        page_title="MultiDoc AI Chat",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        div[data-testid="stButton"] > button.chat-active {
            background-color: #1f6feb22;
            border-left: 3px solid #1f6feb;
        }
        section[data-testid="stSidebar"] > div:first-child {
            padding-top: 1rem;
        }
        .source-chip {
            display: inline-block;
            background: #1e3a5f22;
            border: 1px solid #1e3a5f44;
            border-radius: 12px;
            padding: 2px 10px;
            font-size: 0.78em;
            margin: 2px 2px 2px 0;
            color: inherit;
        }
        .chunk-header {
            font-weight: 600;
            color: #888;
            font-size: 0.82em;
            margin-bottom: 2px;
        }
        section[data-testid="stSidebar"] > div:first-child { padding-top: 0.3rem; }
        section[data-testid="stSidebar"] .block-container { padding-top: 0rem; padding-bottom: 0rem; }
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 { margin-bottom: 0.2rem !important; }
        hr { margin-top: 0.4rem !important; margin-bottom: 0.4rem !important; }
        section[data-testid="stSidebar"] button { color: white !important; }
        section[data-testid="stSidebar"] button[kind="secondary"] {
            min-height: 42px !important;
            height: 42px !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            padding: 0.3rem !important;
        }
        button[kind="secondary"]:hover { background: rgba(255,255,255,0.08) !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------


def _new_chat_record(name: str = "New Chat") -> Dict[str, Any]:
    """Return an empty chat record with default settings."""
    return {
        "name": name,
        "messages": [],
        "processed_files": [],
        "model_key": MODEL_KEYS[0],
        "temperature": 0.1,
        "rag_engine": None,
    }


def initialize_session_state() -> None:
    """Bootstrap session state on first load and guard against stale references."""
    if "chats" not in st.session_state:
        first_id = str(uuid.uuid4())
        st.session_state.chats = {first_id: _new_chat_record("Chat 1")}
        st.session_state.active_chat_id = first_id

    if "active_chat_id" not in st.session_state:
        st.session_state.active_chat_id = next(iter(st.session_state.chats))

    if "rename_target" not in st.session_state:
        st.session_state.rename_target = None

    # Ensure active_chat_id always points to an existing chat
    if st.session_state.active_chat_id not in st.session_state.chats:
        st.session_state.active_chat_id = next(iter(st.session_state.chats))


def active_chat() -> Dict[str, Any]:
    return st.session_state.chats[st.session_state.active_chat_id]


def _switch_chat(chat_id: str) -> None:
    st.session_state.active_chat_id = chat_id
    st.session_state.rename_target = None


def _create_chat() -> None:
    new_id = str(uuid.uuid4())
    n = len(st.session_state.chats) + 1
    st.session_state.chats[new_id] = _new_chat_record(f"Chat {n}")
    st.session_state.active_chat_id = new_id
    st.session_state.rename_target = None


def _delete_chat(chat_id: str) -> None:
    """Delete a chat and clean up its vector store collection."""
    record = st.session_state.chats.get(chat_id)
    if record and record["rag_engine"] is not None:
        try:
            record["rag_engine"].delete_collection()
        except Exception:
            pass

    del st.session_state.chats[chat_id]

    if not st.session_state.chats:
        _create_chat()
        return

    if st.session_state.active_chat_id == chat_id:
        st.session_state.active_chat_id = next(iter(st.session_state.chats))

    st.session_state.rename_target = None


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def render_sidebar() -> Dict[str, str]:
    """Render the full sidebar and return the active chat's model info."""
    with st.sidebar:
        st.markdown(
            "<h1 style='font-size:30px; margin-bottom:5px;'>📚 MultiDoc AI Chat</h1>",
            unsafe_allow_html=True,
        )
        st.markdown("---")

        # Chat list header with "new chat" button
        col_title, col_new = st.columns([3, 1])
        col_title.markdown("### 💬 Chats")
        if col_new.button("＋", help="New chat", use_container_width=True):
            _create_chat()
            st.rerun()

        for chat_id, record in list(st.session_state.chats.items()):
            is_active = chat_id == st.session_state.active_chat_id

            # Inline rename form
            if st.session_state.rename_target == chat_id:
                new_name = st.text_input(
                    "Rename",
                    value=record["name"],
                    key=f"rename_input_{chat_id}",
                    label_visibility="collapsed",
                )
                rc1, rc2 = st.columns(2)
                if rc1.button("✅ Save", key=f"rename_save_{chat_id}", use_container_width=True):
                    record["name"] = new_name.strip() or record["name"]
                    st.session_state.rename_target = None
                    st.rerun()
                if rc2.button("✖ Cancel", key=f"rename_cancel_{chat_id}", use_container_width=True):
                    st.session_state.rename_target = None
                    st.rerun()
                continue

            btn_label = ("▶ " if is_active else "   ") + record["name"]
            doc_count = len(record["processed_files"])
            if doc_count:
                btn_label += f"  ({doc_count} 📄)"

            cols = st.columns([5, 1, 1])

            if cols[0].button(
                btn_label,
                key=f"switch_{chat_id}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                _switch_chat(chat_id)
                st.rerun()

            if cols[1].button("", icon=":material/edit:", key=f"rename_{chat_id}", help="Rename"):
                st.session_state.rename_target = chat_id
                st.rerun()

            if cols[2].button("", icon=":material/delete:", key=f"delete_{chat_id}", help="Delete"):
                _delete_chat(chat_id)
                st.rerun()

        st.markdown("---")

        # Per-chat model and temperature configuration
        chat = active_chat()
        st.markdown("### ⚙️ Configuration")

        selected_model_key = st.selectbox(
            "Model",
            options=MODEL_KEYS,
            index=MODEL_KEYS.index(chat["model_key"]),
            key=f"model_select_{st.session_state.active_chat_id}",
            help="Local (Ollama) models need Ollama installed. Groq/Gemini need API keys.",
        )
        chat["model_key"] = selected_model_key
        model_info = FREE_MODELS[selected_model_key]

        if model_info["provider"] == "groq":
            groq_key = st.text_input(
                "Groq API Key",
                type="password",
                value=os.getenv("GROQ_API_KEY", ""),
                help="Get a free key at https://console.groq.com",
            )
            if groq_key:
                os.environ["GROQ_API_KEY"] = groq_key

        elif model_info["provider"] == "openai":
            openai_key = st.text_input(
                "OpenAI API Key",
                type="password",
                value=os.getenv("OPENAI_API_KEY", ""),
                help="Get your key at https://platform.openai.com/api-keys",
            )
            if openai_key:
                os.environ["OPENAI_API_KEY"] = openai_key

        elif model_info["provider"] == "gemini":
            gemini_key = st.text_input(
                "Gemini API Key",
                type="password",
                value=os.getenv("GEMINI_API_KEY", ""),
                help="Get a free key from Google AI Studio",
            )
            if gemini_key:
                os.environ["GEMINI_API_KEY"] = gemini_key

        elif model_info["provider"] == "ollama":
            st.info("💡 Needs Ollama installed locally. [Get Ollama](https://ollama.ai)")

        new_temp = st.slider(
            "🌡️ Temperature",
            min_value=0.0,
            max_value=1.0,
            value=float(chat["temperature"]),
            step=0.05,
            key=f"temp_slider_{st.session_state.active_chat_id}",
            help="Lower = more factual, Higher = more creative",
        )
        if new_temp != chat["temperature"]:
            chat["temperature"] = new_temp
            # Hot-apply temperature without re-ingesting documents
            if chat["rag_engine"] is not None:
                chat["rag_engine"].update_settings(temperature=new_temp)

        st.markdown("---")

        # Document upload scoped to the active chat
        st.markdown("### 📂 Upload Documents")
        st.caption("Files are private to this chat session.")

        uploaded_files = st.file_uploader(
            "Upload one or more files",
            type=SUPPORTED_TYPES,
            accept_multiple_files=True,
            key=f"uploader_{st.session_state.active_chat_id}",
            help=f"Supported: {', '.join(SUPPORTED_TYPES).upper()}",
        )

        if uploaded_files:
            new_names = sorted(f.name for f in uploaded_files)
            if new_names != sorted(chat["processed_files"]):
                if st.button(
                    "🚀 Process Documents",
                    type="primary",
                    use_container_width=True,
                    key=f"process_{st.session_state.active_chat_id}",
                ):
                    _process_documents(uploaded_files, model_info, chat)

        if chat["processed_files"]:
            st.success(f"✅ {len(chat['processed_files'])} file(s) ready")
            for name in chat["processed_files"]:
                st.caption(f"📄 {name}")

        st.markdown("---")

        c1, c2 = st.columns(2)
        if c1.button("🗑️ Clear Chat", use_container_width=True):
            chat["messages"] = []
            st.rerun()

        if c2.button("🔄 Reset Chat", use_container_width=True):
            if chat["rag_engine"] is not None:
                try:
                    chat["rag_engine"].delete_collection()
                except Exception:
                    pass
            chat["messages"] = []
            chat["rag_engine"] = None
            chat["processed_files"] = []
            st.rerun()

    return model_info


# ---------------------------------------------------------------------------
# Document processing
# ---------------------------------------------------------------------------


def _process_documents(uploaded_files, model_info: Dict[str, str], chat: Dict[str, Any]) -> None:
    """Save uploaded files to a temp directory and ingest them into a RAGEngine."""
    tmp_dir = tempfile.mkdtemp()
    try:
        with st.sidebar:
            progress = st.progress(0, text="Saving files…")
            file_paths: List[str] = []

            for i, file in enumerate(uploaded_files):
                path = os.path.join(tmp_dir, file.name)
                with open(path, "wb") as f:
                    f.write(file.getvalue())
                file_paths.append(path)
                progress.progress(
                    (i + 1) / (len(uploaded_files) * 2),
                    text=f"Saving {file.name}…",
                )

            progress.progress(0.6, text="Building vector store…")

            engine = RAGEngine(
                chat_id=st.session_state.active_chat_id,
                model_info=model_info,
                temperature=chat["temperature"],
            )
            engine.ingest(file_paths)

            progress.progress(1.0, text="Done!")
            chat["rag_engine"] = engine
            chat["processed_files"] = [f.name for f in uploaded_files]
            chat["messages"] = []  # Reset history after new ingestion
            st.success("Documents processed!")
            for line in engine.ingest_report:
                st.caption(line)

    except Exception as e:
        st.error(f"Error processing documents: {e}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------


def render_chat(model_info: Dict[str, str]) -> None:
    chat = active_chat()

    st.markdown(f"# 📚 {chat['name']}")
    if chat["processed_files"]:
        doc_list = "  •  ".join(f"📄 {n}" for n in chat["processed_files"])
        st.caption(f"Active documents: {doc_list}")
    else:
        st.caption("No documents loaded — upload files in the sidebar to get started.")

    if not chat["processed_files"]:
        st.info("👈 Upload documents in the sidebar to get started.")
        with st.expander("📖 How to use"):
            st.markdown(
                """
1. **Create chats** using the **＋** button in the sidebar — each chat is fully isolated.
2. **Choose a model** and upload documents in the sidebar.
3. Click **Process Documents**.
4. **Ask questions** — every answer cites the exact source chunk.

**Model options:**
- **Ollama (Local):** Install [Ollama](https://ollama.ai), run `ollama pull llama3.2` — free & private.
- **Groq (Free API):** Sign up at [console.groq.com](https://console.groq.com) — fast & generous free tier.
- **Gemini:** Add your key from Google AI Studio — generous free tier.
"""
            )
        return

    # Render conversation history
    for msg in chat["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                _render_sources(msg["sources"])
            if msg.get("retrieved_chunks"):
                _render_retrieved_chunks(msg["retrieved_chunks"])

    if prompt := st.chat_input("Ask a question about your documents…"):
        chat["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving and reasoning…"):
                try:
                    result = chat["rag_engine"].ask(prompt)
                    answer: str = result["answer"]
                    sources: List[str] = result.get("sources", [])
                    chunks: List[Dict] = result.get("retrieved_chunks", [])

                    # Show retrieved context before the answer for transparency
                    if chunks:
                        _render_retrieved_chunks(chunks)

                    st.markdown(answer)

                    if sources:
                        _render_sources(sources)

                    chat["messages"].append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                            "retrieved_chunks": chunks,
                        }
                    )

                except Exception as e:
                    err = f"⚠️ Error: {e}"
                    st.error(err)
                    chat["messages"].append({"role": "assistant", "content": err})


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------


def _render_sources(sources: List[str]) -> None:
    with st.expander(f"📎 Sources ({len(sources)})", expanded=False):
        for src in sources:
            st.markdown(f'<span class="source-chip">{src}</span>', unsafe_allow_html=True)


def _render_retrieved_chunks(chunks: List[Dict]) -> None:
    with st.expander(f"🔍 Retrieved Context ({len(chunks)} chunks)", expanded=False):
        for i, chunk in enumerate(chunks, 1):
            src = chunk.get("source", "Unknown")
            page = chunk.get("page")
            slide = chunk.get("slide")
            chunk_idx = chunk.get("chunk_index", "")

            if slide is not None:
                loc = f"Slide {slide}"
            elif page is not None:
                loc = f"Page {page + 1}"
            else:
                loc = f"Chunk {chunk_idx}" if chunk_idx else ""

            header = f"**[{i}] {src}**" + (f" — {loc}" if loc else "")
            st.markdown(header)
            st.code(chunk.get("content", ""), language=None)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    configure_page()
    initialize_session_state()
    model_info = render_sidebar()
    render_chat(model_info)


if __name__ == "__main__":
    main()