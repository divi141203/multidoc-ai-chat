from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ---------------------------------------------------------------------------
# RAG prompt
# ---------------------------------------------------------------------------

RAG_PROMPT = PromptTemplate.from_template(
    """You are a precise document-question-answering assistant.

RULES (follow exactly):
1. Answer using the CONTEXT below. Read ALL excerpts carefully before deciding
   whether the answer is present — relevant facts are sometimes split across
   more than one excerpt, so combine them if needed.
2. Every factual claim MUST be followed by an inline citation in the format
   [Doc: <filename>, Page <n>] or [Doc: <filename>, Slide <n>] or
   [Doc: <filename>] when no page/slide is available.
3. Only say "I could not find that information in the uploaded documents."
   if you have checked every excerpt below and truly find nothing relevant —
   partial or indirect information should still be reported, with a note
   on what is missing, rather than dismissed outright.
4. Be concise and structured. Use bullet points for lists.
5. Do NOT speculate or add information beyond the context.

CONTEXT:
{context}

QUESTION: {question}

ANSWER (with inline citations):"""
)

# ---------------------------------------------------------------------------
# Document loaders
# ---------------------------------------------------------------------------


def load_pdf(file_path: str) -> List[Document]:
    docs = PyPDFLoader(file_path).load()
    non_empty = [d for d in docs if d.page_content.strip()]
    if not non_empty:
        raise ValueError(
            "PDF appears to be scanned/image-based — no text could be extracted. "
            "Please use a text-based PDF."
        )
    return non_empty


def load_docx(file_path: str) -> List[Document]:
    """
    Extract text from a DOCX file, including tables and drawing text.
    Falls back to docx2txt if python-docx returns empty content.
    """
    try:
        from docx import Document as DocxDoc
        from docx.oxml.ns import qn

        doc = DocxDoc(file_path)

        def extract_table(table) -> List[str]:
            rows_text = []
            for row in table.rows:
                cell_texts = []
                for cell in row.cells:
                    cell_content = []
                    for para in cell.paragraphs:
                        t = para.text.strip()
                        if t:
                            cell_content.append(t)
                    for nested_table in cell.tables:
                        cell_content.extend(extract_table(nested_table))
                    if cell_content:
                        cell_texts.append(" ".join(cell_content))
                if cell_texts:
                    rows_text.append(" | ".join(cell_texts))
            return rows_text

        parts = []
        body = doc.element.body
        for child in body.iterchildren():
            tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag
            if tag == "p":
                text = "".join(
                    node.text or ""
                    for node in child.iter()
                    if node.tag.endswith("}t") or node.tag == "t"
                ).strip()
                if text:
                    parts.append(text)
            elif tag == "tbl":
                from docx.table import Table as DocxTable

                try:
                    tbl = DocxTable(child, doc)
                    parts.extend(extract_table(tbl))
                except Exception:
                    pass

        DRAWINGML_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
        for drawing in doc.element.body.iter(qn("w:drawing")):
            for t_elem in drawing.iter(f"{{{DRAWINGML_NS}}}t"):
                t = (t_elem.text or "").strip()
                if t:
                    parts.append(t)

        full_text = "\n".join(parts)
        if not full_text.strip():
            raise ValueError("python-docx returned empty content — trying fallback")
        return [Document(page_content=full_text, metadata={"source_type": "docx"})]

    except ImportError:
        pass
    except ValueError as ve:
        if "trying fallback" not in str(ve):
            raise

    try:
        import docx2txt

        text = docx2txt.process(file_path)
        if text and text.strip():
            return [Document(page_content=text.strip(), metadata={"source_type": "docx"})]
    except Exception:
        pass

    raise ValueError(
        "Could not extract text from DOCX. Ensure python-docx and lxml are installed."
    )


# Boilerplate placeholder text present in most PPTX master slides — excluded from extraction.
_PPTX_BOILERPLATE = frozenset(
    {
        "click to edit master title style",
        "click to edit master text styles",
        "click to edit master subtitle style",
        "click to add title",
        "click to add text",
        "click to add subtitle",
        "second level",
        "third level",
        "fourth level",
        "fifth level",
        "‹#›",
        "‹footer›",
    }
)
_SKIP_PH_IDX = frozenset({10, 11, 12})  # Footer, page-number, date placeholders
_DRAWINGML_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"


def _xml_all_text(element) -> str:
    """Collect all DrawingML text runs from an XML element."""
    parts = []
    for t_elem in element.iter(f"{{{_DRAWINGML_NS}}}t"):
        t = t_elem.text or ""
        if t:
            parts.append(t)
    return "".join(parts).strip()


def _clean_pptx_text(text: str) -> str:
    """Strip known PPTX boilerplate lines."""
    lines = [ln for ln in text.splitlines() if ln.strip().lower() not in _PPTX_BOILERPLATE]
    return "\n".join(lines).strip()


def _placeholder_text(slide_shape, slide) -> str:
    """
    Resolve placeholder text with a layout → master fallback chain,
    skipping footer/date/page-number placeholders.
    """
    try:
        ph_idx = slide_shape.placeholder_format.idx
    except Exception:
        ph_idx = None
    if ph_idx in _SKIP_PH_IDX:
        return ""
    text = _clean_pptx_text(slide_shape.text)
    if text:
        return text
    if ph_idx is None:
        return ""
    try:
        for layout_ph in slide.slide_layout.placeholders:
            if layout_ph.placeholder_format.idx == ph_idx:
                text = _clean_pptx_text(layout_ph.text)
                if text:
                    return text
                break
    except Exception:
        pass
    try:
        for master_ph in slide.slide_layout.slide_master.placeholders:
            if master_ph.placeholder_format.idx == ph_idx:
                text = _clean_pptx_text(master_ph.text)
                if text:
                    return text
                break
    except Exception:
        pass
    return ""


def _shape_texts(shape, slide) -> List[str]:
    """Recursively extract text from a shape, handling groups and tables."""
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    texts: List[str] = []
    try:
        shape_type = shape.shape_type
    except Exception:
        shape_type = None

    if shape_type == MSO_SHAPE_TYPE.GROUP:
        try:
            for child in shape.shapes:
                texts.extend(_shape_texts(child, slide))
        except Exception:
            fallback = _xml_all_text(shape._element)
            if fallback:
                texts.append(fallback)
        return texts

    is_placeholder = False
    try:
        is_placeholder = shape.is_placeholder
    except Exception:
        pass

    if is_placeholder:
        text = _placeholder_text(shape, slide)
        if text:
            texts.append(text)
        return texts

    try:
        if shape.has_table:
            for row in shape.table.rows:
                row_texts = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_texts:
                    texts.append(" | ".join(row_texts))
            if not texts:
                fallback = _xml_all_text(shape._element)
                if fallback:
                    texts.append(fallback)
            return texts
    except Exception:
        pass

    try:
        if shape.has_text_frame:
            frame_parts = []
            for para in shape.text_frame.paragraphs:
                line = para.text.strip()
                if line:
                    frame_parts.append(line)
            if frame_parts:
                texts.append("\n".join(frame_parts))
                return texts
            fallback = _xml_all_text(shape._element)
            if fallback:
                texts.append(fallback)
            return texts
    except Exception:
        pass

    fallback = _xml_all_text(shape._element)
    if fallback:
        texts.append(fallback)
    return texts


def load_pptx(file_path: str) -> List[Document]:
    """
    Load a PPTX file and return one Document per slide.
    Placeholders are sorted before free-form shapes to preserve reading order.
    Speaker notes are appended when present.
    """
    from pptx import Presentation

    prs = Presentation(file_path)
    docs = []
    for slide_num, slide in enumerate(prs.slides, start=1):
        all_texts: List[str] = []
        shapes = sorted(
            slide.shapes,
            key=lambda s: (
                0 if (hasattr(s, "is_placeholder") and s.is_placeholder) else 1,
                getattr(s, "shape_id", 999),
            ),
        )
        for shape in shapes:
            all_texts.extend(_shape_texts(shape, slide))
        try:
            if slide.has_notes_slide:
                notes_text = _clean_pptx_text(slide.notes_slide.notes_text_frame.text)
                if notes_text:
                    all_texts.append(f"[Notes]: {notes_text}")
        except Exception:
            pass
        if all_texts:
            # Deduplicate consecutive identical strings
            deduped, prev = [], None
            for t in all_texts:
                if t != prev:
                    deduped.append(t)
                prev = t
            docs.append(
                Document(page_content="\n".join(deduped), metadata={"slide": slide_num})
            )
    if not docs:
        raise ValueError("No text could be extracted from the PPTX file.")
    return docs


def load_txt(file_path: str) -> List[Document]:
    """Try common encodings in order; raise if none succeed."""
    for encoding in ("utf-8", "utf-8-sig", "latin-1", "windows-1252"):
        try:
            return TextLoader(file_path, encoding=encoding).load()
        except Exception:
            continue
    raise ValueError("Could not decode TXT file — unknown encoding.")


def load_csv(file_path: str) -> List[Document]:
    """Convert CSV rows to 'key: value' pairs joined into a single Document."""
    import csv

    rows = []
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            with open(file_path, newline="", encoding=enc) as f:
                rows = list(csv.reader(f))
            break
        except UnicodeDecodeError:
            continue
    if not rows:
        raise ValueError("CSV file is empty or unreadable.")
    header = rows[0]
    formatted = []
    for row in rows[1:]:
        if any(cell.strip() for cell in row):
            pairs = [f"{h}: {v}" for h, v in zip(header, row) if v.strip()]
            formatted.append(", ".join(pairs))
    return [Document(page_content="\n".join(formatted), metadata={})]


def get_docs(file_path: str) -> Tuple[List[Document], str]:
    """Dispatch to the correct loader based on file extension."""
    ext = os.path.splitext(file_path)[1].lower()
    dispatch = {
        ".pdf": (load_pdf, "PDF"),
        ".docx": (load_docx, "DOCX"),
        ".doc": (load_docx, "DOC"),
        ".pptx": (load_pptx, "PPTX"),
        ".ppt": (load_pptx, "PPT"),
        ".txt": (load_txt, "TXT"),
        ".csv": (load_csv, "CSV"),
    }
    if ext not in dispatch:
        raise ValueError(f"Unsupported file type: {ext}")
    loader_fn, label = dispatch[ext]
    return loader_fn(file_path), label


def safe_metadata(metadata: dict) -> dict:
    """
    Coerce metadata values to types accepted by ChromaDB
    (bool, int, float, str only).
    """
    cleaned = {}
    for k, v in metadata.items():
        if isinstance(v, (bool, int, float, str)):
            cleaned[k] = v
        else:
            try:
                cleaned[k] = int(v)
            except (TypeError, ValueError):
                cleaned[k] = str(v)
    return cleaned


# ---------------------------------------------------------------------------
# LLM factory
# ---------------------------------------------------------------------------


def build_llm(model_info: dict, temperature: float = 0.1):
    """Instantiate the appropriate LangChain chat model from model_info."""
    provider = model_info["provider"]
    model_name = model_info["model"]

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=model_name, temperature=temperature)

    elif provider == "groq":
        from langchain_groq import ChatGroq

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not set. Enter it in the sidebar.")
        return ChatGroq(model=model_name, temperature=temperature, groq_api_key=api_key)

    elif provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not set. Enter it in the sidebar.")
        return ChatGoogleGenerativeAI(
            model=model_name, temperature=temperature, google_api_key=api_key
        )

    raise ValueError(f"Unknown provider: {provider}")


# ---------------------------------------------------------------------------
# Cross-encoder reranker (module-level singleton)
# ---------------------------------------------------------------------------

_CROSS_ENCODER = None
_CROSS_ENCODER_FAILED = False


def _get_cross_encoder():
    """
    Load the cross-encoder once per process.
    Permanently marks failure so retries don't stall on every query.
    """
    global _CROSS_ENCODER, _CROSS_ENCODER_FAILED
    if _CROSS_ENCODER_FAILED:
        return None
    if _CROSS_ENCODER is None:
        try:
            from sentence_transformers import CrossEncoder

            _CROSS_ENCODER = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        except Exception:
            _CROSS_ENCODER_FAILED = True
            return None
    return _CROSS_ENCODER


def _rerank(query: str, docs: List[Document], top_k: int) -> List[Document]:
    """
    Re-rank documents with a cross-encoder when available.
    Falls back to returning the top-k MMR-ordered results unchanged.
    """
    if not docs:
        return docs

    model = _get_cross_encoder()
    if model is None:
        return docs[:top_k]

    try:
        pairs = [(query, doc.page_content) for doc in docs]
        scores = model.predict(pairs)
        ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
        return [doc for _, doc in ranked[:top_k]]
    except Exception:
        return docs[:top_k]


# ---------------------------------------------------------------------------
# RAGEngine
# ---------------------------------------------------------------------------


class RAGEngine:
    """
    Encapsulates the full RAG pipeline for a single chat session.

    Each instance owns its own Chroma collection (namespaced by chat_id),
    embedding model, MMR retriever, cross-encoder reranker, and LLM chain.
    Isolation ensures documents from different chats never bleed into each other.
    """

    def __init__(self, chat_id: str, model_info: dict, temperature: float = 0.1):
        self.chat_id = chat_id
        self.model_info = model_info
        self.temperature = temperature

        self.vectorstore: Optional[Chroma] = None
        self._retriever = None
        self.chain = None
        self.doc_names: List[str] = []
        self.ingest_report: List[str] = []

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1200,
            chunk_overlap=250,
            length_function=len,
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
        )

        self.embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-large-en-v1.5",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        # Retrieval tuning
        self.fetch_k = 40   # MMR candidate pool
        self.mmr_k = 16     # Documents returned by MMR before reranking
        self.final_k = 8    # Documents kept after reranking, passed to the LLM

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest(self, file_paths: List[str]) -> None:
        """
        Load, chunk, embed, and index all provided files into this chat's
        Chroma collection. Populates ``ingest_report`` with per-file status lines.
        """
        all_chunks: List[Document] = []
        self.doc_names = []
        self.ingest_report = []

        for path in file_paths:
            fname = os.path.basename(path)
            try:
                docs, ftype = get_docs(path)

                if not docs:
                    self.ingest_report.append(f"⚠️ {fname} ({ftype}): no content extracted")
                    continue

                total_chars = sum(len(d.page_content) for d in docs)
                if total_chars < 10:
                    self.ingest_report.append(f"⚠️ {fname} ({ftype}): file appears empty")
                    continue

                self.doc_names.append(fname)
                self.ingest_report.append(
                    f"✅ {fname} ({ftype}): {len(docs)} section(s), {total_chars:,} chars"
                )

                for doc in docs:
                    doc.metadata = safe_metadata(doc.metadata)
                    doc.metadata["chat_id"] = self.chat_id
                    doc.metadata["source_file"] = fname
                    doc.metadata["file_type"] = ftype

                chunks = self.text_splitter.split_documents(docs)

                # Tag each chunk with its position within its source file
                chunk_counter: Dict[str, int] = {}
                for chunk in chunks:
                    src = chunk.metadata.get("source_file", "")
                    chunk_counter[src] = chunk_counter.get(src, 0) + 1
                    chunk.metadata["chunk_index"] = chunk_counter[src]

                all_chunks.extend(chunks)

            except Exception as e:
                self.ingest_report.append(f"❌ {fname}: {e}")

        if not all_chunks:
            raise ValueError(
                "No content could be extracted from any file.\n"
                + "\n".join(self.ingest_report)
            )

        self.vectorstore = Chroma.from_documents(
            documents=all_chunks,
            embedding=self.embeddings,
            collection_name=f"chat_{self.chat_id}",
            collection_metadata={"chat_id": self.chat_id},
        )

        self._retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": self.mmr_k,
                "fetch_k": self.fetch_k,
                "lambda_mult": 0.75,  # Weight relevance over diversity
                "filter": {"chat_id": self.chat_id},
            },
        )

        self._build_chain()

    def _build_chain(self) -> None:
        """(Re)build the LangChain pipeline with the current LLM and settings."""
        llm = build_llm(self.model_info, self.temperature)

        def retrieve_and_rerank(query: str) -> str:
            docs = self._retrieve_and_rerank(query)
            return self._format_docs(docs)

        self.chain = (
            {
                "context": RunnableLambda(retrieve_and_rerank),
                "question": RunnableLambda(lambda x: x),
            }
            | RAG_PROMPT
            | llm
            | StrOutputParser()
        )

    def _retrieve_and_rerank(self, query: str) -> List[Document]:
        """
        Single retrieval entry point used by both the chain and ``ask()``,
        ensuring the context given to the LLM always matches the citations shown.
        """
        raw_docs = self._retriever.invoke(query)
        return _rerank(query, raw_docs, top_k=self.final_k)

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------

    def update_settings(self, temperature: Optional[float] = None) -> None:
        """Apply new settings (e.g. temperature) without re-ingesting documents."""
        changed = False
        if temperature is not None and temperature != self.temperature:
            self.temperature = temperature
            changed = True
        if changed and self.vectorstore is not None:
            self._build_chain()

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def ask(self, query: str) -> Dict[str, Any]:
        """
        Retrieve relevant chunks, generate an answer, and return a dict with
        ``answer``, ``sources`` (deduplicated labels), and ``retrieved_chunks``.
        """
        if not self.chain or not self._retriever:
            return {
                "answer": "Please upload and process documents first.",
                "sources": [],
                "retrieved_chunks": [],
            }

        source_docs = self._retrieve_and_rerank(query)
        context = self._format_docs(source_docs)

        llm = build_llm(self.model_info, self.temperature)
        chain = RAG_PROMPT | llm | StrOutputParser()
        answer = chain.invoke({"context": context, "question": query})

        seen: set = set()
        sources: List[str] = []
        retrieved_chunks: List[Dict[str, Any]] = []

        for doc in source_docs:
            src = doc.metadata.get("source_file", "Unknown")
            page = doc.metadata.get("page")
            slide = doc.metadata.get("slide")
            chunk_idx = doc.metadata.get("chunk_index", "")

            if slide is not None:
                loc = f"Slide {slide}"
            elif page is not None:
                loc = f"Page {page + 1}"
            else:
                loc = f"Chunk {chunk_idx}" if chunk_idx else ""

            label = f"📄 {src}" + (f" — {loc}" if loc else "")
            if label not in seen:
                seen.add(label)
                sources.append(label)

            retrieved_chunks.append(
                {
                    "source": src,
                    "page": page,
                    "slide": slide,
                    "chunk_index": chunk_idx,
                    "content": doc.page_content,
                }
            )

        return {
            "answer": answer,
            "sources": sources,
            "retrieved_chunks": retrieved_chunks,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_docs(docs: List[Document]) -> str:
        """
        Format retrieved documents into the context block injected into the prompt.
        Each chunk carries a [Source …] header to enable inline citations.
        """
        parts = []
        for doc in docs:
            src = doc.metadata.get("source_file", "")
            page = doc.metadata.get("page")
            slide = doc.metadata.get("slide")
            chunk_idx = doc.metadata.get("chunk_index", "")

            if slide is not None:
                loc = f"Slide {slide}"
            elif page is not None:
                loc = f"Page {page + 1}"
            else:
                loc = f"Chunk {chunk_idx}" if chunk_idx else ""

            header = f"[Source: {src}{', ' + loc if loc else ''}]"
            parts.append(f"{header}\n{doc.page_content}")

        return "\n\n---\n\n".join(parts)

    def delete_collection(self) -> None:
        """Delete the Chroma collection and release all associated resources."""
        if self.vectorstore is not None:
            try:
                self.vectorstore.delete_collection()
            except Exception:
                pass
            self.vectorstore = None
            self._retriever = None
            self.chain = None
