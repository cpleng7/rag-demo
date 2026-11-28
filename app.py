"""
AI Document Assistant (RAG) - lightweight server version (AWS Lightsail)
Embeddings are computed on the server (needs ~2 GB RAM); Gemini writes the answers.
API key: put it in the environment variable GEMINI_API_KEY
"""
import os
import sys
import time
import shutil
import threading

# Print messages immediately (services otherwise hold them back in a buffer)
sys.stdout.reconfigure(line_buffering=True)

STATUS = {"text": "Starting..."}      # shown on the web page
INDEX_LOCK = threading.Lock()          # only one indexing job at a time


def log(msg):
    """Print with a timestamp and remember it as the latest status."""
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    STATUS["text"] = line

import chromadb
import gradio as gr
from google import genai
from google.genai import errors
from pypdf import PdfReader

# ========= 设置（以后只改这里） =========
TITLE = "📚 AI Document Assistant"      # 网页标题，可换成你的品牌名
MODEL = os.environ.get("MODEL", "gemini-3.8-flash")  # Google 换模型时改这里
CHUNK_SIZE = 500
OVERLAP = 100
MAX_DISTANCE = 0.75                    # 越小越严格
PDF_DIR = "pdfs"                       # 放在 Space 这个文件夹的 PDF 会在启动时自动索引
# =====================================

os.makedirs(PDF_DIR, exist_ok=True)

# ---------- Gemini client ----------
llm = genai.Client(api_key=os.environ.get("GEMINI_API_KEY", ""))

try:
    _models = list(llm.models.list())
except Exception as e:
    print("Could not list models:", e)
    _models = []


def _supports(m, action):
    return action in (getattr(m, "supported_actions", None) or [])


# ---------- Embeddings: computed on this server (no API limits, no cost) ----------
from sentence_transformers import SentenceTransformer

EMBED_MODEL = os.environ.get("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
print("Loading embedding model:", EMBED_MODEL)
_embedder = SentenceTransformer(EMBED_MODEL, device="cpu")


def embed(texts):
    """Turn a list of texts into vectors on the local CPU (supports Chinese, English, Malay, Indonesian...)."""
    return _embedder.encode(texts, batch_size=32, show_progress_bar=False).tolist()


# ---------- Vector database (saved on disk, survives restarts) ----------
db = chromadb.PersistentClient(path="chroma_db")
col = db.get_or_create_collection("docs_local", metadata={"hnsw:space": "cosine"})


def split_text(text, size=CHUNK_SIZE, overlap=OVERLAP):
    pieces, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind(p, start + size // 2, end) for p in ["。", "\n", ". ", "！", "？", "; "])
            if cut != -1:
                end = cut + 1
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [p for p in pieces if p]


def is_indexed(name):
    return len(col.get(where={"file": name}, limit=1)["ids"]) > 0


def index_pdf(path, progress=None):
    """Read a PDF, split it into chunks, embed them and store them. Reports progress at every step."""
    name = os.path.basename(path)
    if is_indexed(name):
        return f"⏭️ {name}: already indexed"

    t0 = time.time()
    reader = PdfReader(path)
    n_pages = len(reader.pages)
    log(f"📖 {name}: reading {n_pages} pages")
    texts, metas, ids = [], [], []
    for page_no, page in enumerate(reader.pages, start=1):
        for j, piece in enumerate(split_text((page.extract_text() or "").strip())):
            texts.append(piece)
            metas.append({"file": name, "page": page_no})
            ids.append(f"{name}|p{page_no}|{j}")
        if page_no % 20 == 0 or page_no == n_pages:
            log(f"📖 {name}: read page {page_no}/{n_pages} ({len(texts)} chunks so far)")
            if progress:
                progress(0.3 * page_no / n_pages, desc=f"Reading {name}: page {page_no}/{n_pages}")

    if not texts:
        return f"⚠️ {name}: no text found (scanned PDF needs OCR)"

    total = len(texts)
    log(f"🧮 {name}: embedding {total} chunks")
    vectors, t1, BATCH = [], time.time(), 64
    for i in range(0, total, BATCH):
        vectors.extend(embed(texts[i:i + BATCH]))
        done = len(vectors)
        speed = done / max(time.time() - t1, 0.001)
        eta = (total - done) / max(speed, 0.001)
        log(f"🧮 {name}: embedded {done}/{total} ({done * 100 // total}%), "
            f"{speed:.0f} chunks/s, about {eta / 60:.1f} min left")
        if progress:
            progress(0.3 + 0.7 * done / total, desc=f"Embedding {name}: {done}/{total} chunks")

    for i in range(0, total, 1000):
        col.add(ids=ids[i:i + 1000], documents=texts[i:i + 1000],
                embeddings=vectors[i:i + 1000], metadatas=metas[i:i + 1000])
    msg = f"✅ {name}: {total} chunks in {(time.time() - t0) / 60:.1f} min"
    log(msg)
    return msg


def index_existing_pdfs():
    """Index PDFs already in the folder (e.g. after a restart) without blocking the web page."""
    with INDEX_LOCK:
        files = sorted(f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf"))
        log(f"Startup: {len(files)} PDF(s) in '{PDF_DIR}'")
        for f in files:
            try:
                index_pdf(os.path.join(PDF_DIR, f))
            except Exception as e:
                log(f"❌ {f}: {type(e).__name__}: {str(e)[:200]}")
        log(f"Ready. Database has {col.count()} chunks.")


threading.Thread(target=index_existing_pdfs, daemon=True).start()

# ---------- Answer model (auto retry + backup models) ----------
all_flash = [m.name.replace("models/", "") for m in _models
             if _supports(m, "generateContent") and "flash" in m.name
             and not any(x in m.name for x in ["image", "tts", "live", "audio", "embed"])]
CANDIDATES = [MODEL] + [m for m in sorted(all_flash, reverse=True) if m != MODEL]


def generate(prompt):
    for model in CANDIDATES:
        for attempt in range(3):
            try:
                return llm.models.generate_content(model=model, contents=prompt).text
            except errors.ServerError:       # 503 忙碌：等一下再试
                time.sleep(2 ** attempt * 2)
            except errors.ClientError:       # 404/429：换下一个模型
                break
    return "⚠️ The AI service is busy right now. Please try again in a few minutes."


# ---------- 检索 + 回答 ----------
def search(question, k=5):
    if col.count() == 0:
        return []
    res = col.query(query_embeddings=embed([question]),
                    n_results=min(k, col.count()))
    return [{"text": t, "file": m["file"], "page": m["page"]}
            for t, m, d in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
            if d <= MAX_DISTANCE]


def answer(question):
    if col.count() == 0:
        return "📂 No documents yet. Please upload a PDF above."
    hits = search(question)
    if not hits:
        return "I couldn't find this in the documents. Try asking in a different way."
    context = "\n\n".join(f"[{i+1}] (Source: {h['file']} p.{h['page']})\n{h['text']}"
                          for i, h in enumerate(hits))
    prompt = f"""You are an assistant that answers ONLY from the documents below.
Rules:
1. Use only the information in [Documents]. Do not use outside knowledge.
2. If the answer is not in the documents, say it is not mentioned in the documents.
3. Put the source number after each key point, e.g. [1].
4. Reply in the same language as the question.

[Documents]
{context}

[Question]
{question}"""
    sources = "\n".join(f"[{i+1}] {h['file']} — page {h['page']}" for i, h in enumerate(hits))
    return f"{generate(prompt)}\n\n---\n**📄 Sources**\n{sources}"


# ---------- 网页界面 ----------
def handle_upload(files, progress=gr.Progress()):
    if not files:
        return "No file selected"
    logs = []
    if INDEX_LOCK.locked():
        progress(0, desc="Waiting for background indexing to finish...")
    with INDEX_LOCK:
        for f in files:
            src = f if isinstance(f, str) else f.name
            name = os.path.basename(src)
            dst = os.path.join(PDF_DIR, name)
            try:
                shutil.copy(src, dst)
                logs.append(index_pdf(dst, progress))
            except Exception as e:
                logs.append(f"❌ {name}: {type(e).__name__}: {str(e)[:200]}")
                log(logs[-1])
    logs.append(f"\nTotal chunks: {col.count()}")
    return "\n".join(logs)


def list_files():
    names = sorted(f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf"))
    return "Indexed: " + (", ".join(names) if names else "(none yet)")


def chat(message, history):
    return answer(message)


with gr.Blocks(title=TITLE) as demo:
    gr.Markdown(f"# {TITLE}\nUpload your PDFs and ask questions. Every answer shows the page it came from.")
    with gr.Accordion("📤 Upload PDF", open=True):
        uploader = gr.File(file_count="multiple", file_types=[".pdf"], label="Choose PDF files")
        status = gr.Textbox(label="Status", value=list_files(), lines=3)
        uploader.upload(handle_upload, inputs=uploader, outputs=status)
    with gr.Row():
        live = gr.Textbox(label="Server status (latest step)", value=lambda: STATUS["text"], lines=1, scale=4)
        gr.Button("🔄 Refresh status", scale=1).click(lambda: STATUS["text"], outputs=live)
    gr.ChatInterface(fn=chat, examples=["What is this document about?",
                                        "List the key points.",
                                        "这份文件的重点是什么？"])

demo.launch(server_name="0.0.0.0", server_port=7860)
