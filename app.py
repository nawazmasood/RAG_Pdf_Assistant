"""
PDF Question-Answering App (RAG) built with Streamlit + FAISS + Groq.

How it works (the RAG pipeline):
1. READ      -> Extract text from each PDF page with pypdf.
2. CHUNK     -> Split the text into small overlapping pieces (800 chars, 100 overlap).
3. EMBED     -> Turn each chunk into a vector using sentence-transformers.
4. INDEX     -> Store the vectors in a FAISS index for fast similarity search.
5. RETRIEVE  -> For each question, find the 4 most similar chunks.
6. GENERATE  -> Send those chunks + the question to a Groq LLM, which answers
                using ONLY that context and cites [Page X].
"""

import io

import faiss
import numpy as np
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# -----------------------------------------------------------------------------
# Constants (change these to experiment in class)
# -----------------------------------------------------------------------------
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"   # small, fast, ~90 MB
GROQ_MODEL_NAME = "llama-3.1-8b-instant"
CHUNK_SIZE = 800        # characters per chunk
CHUNK_OVERLAP = 100     # characters shared between neighbouring chunks
TOP_K = 4               # number of chunks retrieved for each question

SYSTEM_PROMPT = (
    "You are a careful assistant that answers questions about an uploaded PDF document.\n"
    "Rules you must follow:\n"
    "1. Answer ONLY using the context provided by the user message. "
    "Do not use outside knowledge.\n"
    "2. Cite the page number(s) you used in the format [Page X] "
    "(for example: [Page 3]).\n"
    "3. If the answer is not in the context, reply exactly: "
    "\"I could not find this information in the uploaded document.\"\n"
    "4. Keep answers clear and concise."
)


# -----------------------------------------------------------------------------
# Page configuration
# -----------------------------------------------------------------------------
st.set_page_config(page_title="Chat with your PDF", page_icon="📄", layout="wide")
st.title("📄 Chat with your PDF (RAG)")


# -----------------------------------------------------------------------------
# Cached helpers
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model() -> SentenceTransformer:
    """Load the embedding model once and reuse it for every run and every PDF."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def split_into_chunks(text: str, page_number: int) -> list[str]:
    """Split one page of text into overlapping chunks, each prefixed with [Page X]."""
    text = " ".join(text.split())  # collapse newlines / repeated spaces
    chunks = []
    step = CHUNK_SIZE - CHUNK_OVERLAP
    for start in range(0, len(text), step):
        piece = text[start:start + CHUNK_SIZE].strip()
        if piece:
            chunks.append(f"[Page {page_number}] {piece}")
        if start + CHUNK_SIZE >= len(text):  # reached the end of the page
            break
    return chunks


# max_entries keeps memory low: only the 2 most recent PDFs stay cached
# (important for the 1 GB limit on Streamlit Community Cloud).
# Because file_bytes and file_name are the function arguments, Streamlit uses
# them as the cache key: a new PDF rebuilds the index, the same PDF reuses it.
@st.cache_resource(show_spinner="Reading PDF and building the search index...", max_entries=2)
def build_index(file_bytes: bytes, file_name: str):
    """
    Read the PDF, chunk it, embed the chunks and build a FAISS index.

    Returns (chunks, index, pages_skipped, total_pages).
    """
    reader = PdfReader(io.BytesIO(file_bytes))
    all_chunks: list[str] = []
    pages_skipped = 0

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text() or ""   # may be None for scanned pages
        except Exception:
            page_text = ""                           # never crash on a bad page

        if not page_text.strip():
            pages_skipped += 1                       # empty or scanned (image-only) page
            continue

        all_chunks.extend(split_into_chunks(page_text, page_number))

    total_pages = len(reader.pages)

    # No readable text at all (e.g. a fully scanned PDF)
    if not all_chunks:
        return [], None, pages_skipped, total_pages

    # Convert chunks to vectors. Normalised vectors let us use inner product
    # (dot product) as cosine similarity.
    model = load_embedding_model()
    embeddings = model.encode(
        all_chunks,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])   # exact similarity search
    index.add(embeddings)

    return all_chunks, index, pages_skipped, total_pages


def retrieve_chunks(question: str, chunks: list[str], index, k: int = TOP_K) -> list[str]:
    """Find the k chunks most similar to the question."""
    model = load_embedding_model()
    query_vector = model.encode(
        [question], convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")

    k = min(k, index.ntotal)                  # PDF may have fewer than k chunks
    _, indices = index.search(query_vector, k)
    return [chunks[i] for i in indices[0] if i != -1]


def ask_groq(api_key: str, question: str, retrieved: list[str]) -> str:
    """Send the retrieved context and the question to Groq and return the answer."""
    context = "\n\n".join(retrieved)
    user_message = f"Context:\n{context}\n\nQuestion: {question}"

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=GROQ_MODEL_NAME,
        temperature=0.1,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )
    return response.choices[0].message.content


def show_chunks_expander(chunks: list[str]) -> None:
    """Teaching feature: show exactly which chunks the model was given."""
    with st.expander("🔍 View Retrieved RAG Chunks"):
        for number, chunk in enumerate(chunks, start=1):
            st.markdown(f"**Chunk {number}**")
            st.text(chunk)


# -----------------------------------------------------------------------------
# Sidebar: PDF upload and API key
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")

    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    # Look for the key in Streamlit secrets first (used on Streamlit Cloud).
    # If it is not there, fall back to a password box.
    groq_api_key = None
    try:
        groq_api_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        pass  # no secrets file or no such key: that is fine

    if groq_api_key:
        st.success("GROQ_API_KEY loaded from secrets ✅")
    else:
        groq_api_key = st.text_input(
            "GROQ_API_KEY",
            type="password",
            help="Get a free key at console.groq.com",
        )

    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []


# -----------------------------------------------------------------------------
# Session state: chat history
# -----------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []       # each item: {"role", "content", "chunks"}
if "current_file" not in st.session_state:
    st.session_state.current_file = None

# -----------------------------------------------------------------------------
# Guard clauses: stop early if something is missing
# -----------------------------------------------------------------------------
if uploaded_file is None:
    st.info("👈 Upload a PDF in the sidebar to get started.")
    st.stop()

if not groq_api_key:
    st.warning("👈 Enter your GROQ_API_KEY in the sidebar to continue.")
    st.stop()

# Build (or fetch from cache) the index for this PDF
file_bytes = uploaded_file.getvalue()
chunks, index, pages_skipped, total_pages = build_index(file_bytes, uploaded_file.name)

# A different PDF was uploaded: start a fresh conversation
if st.session_state.current_file != (uploaded_file.name, len(file_bytes)):
    st.session_state.current_file = (uploaded_file.name, len(file_bytes))
    st.session_state.messages = []

if index is None:
    st.error(
        "No readable text was found in this PDF. It may be scanned (image-only). "
        "Please upload a PDF with selectable text."
    )
    st.stop()

with st.sidebar:
    st.caption(
        f"📘 **{uploaded_file.name}**\n\n"
        f"{total_pages} pages, {len(chunks)} chunks indexed"
    )
    if pages_skipped:
        st.caption(f"⚠️ Skipped {pages_skipped} empty/scanned page(s).")

# -----------------------------------------------------------------------------
# Show the existing chat history
# -----------------------------------------------------------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            show_chunks_expander(message["chunks"])

# -----------------------------------------------------------------------------
# Handle a new question
# -----------------------------------------------------------------------------
question = st.chat_input("Ask a question about your PDF...")

if question:
    # 1. Show and store the user's question
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # 2. Retrieve context, ask the LLM, show and store the answer
    with st.chat_message("assistant"):
        with st.spinner("Searching the document and thinking..."):
            try:
                retrieved = retrieve_chunks(question, chunks, index, k=TOP_K)
                answer = ask_groq(groq_api_key, question, retrieved)
            except Exception as error:
                retrieved = []
                answer = f"⚠️ Something went wrong while contacting Groq: {error}"

        st.markdown(answer)
        if retrieved:
            show_chunks_expander(retrieved)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "chunks": retrieved}
    )
