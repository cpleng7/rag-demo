"""
AI Document Assistant (RAG) - lightweight server version (AWS Lightsail)
Embeddings come from the Gemini API, so the server needs very little memory.
API key: put it in the environment variable GEMINI_API_KEY
"""
import os
import time
import shutil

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


# Embedding model: picked automatically, override with EMBED_MODEL
EMBED_MODEL = os.environ.get("EMBED_MODEL") or next(
    (m.name.replace("models/", "") for m in _models
     if _supports(m, "embedContent") and "embedding" in m.name), "gemini-embedding-001")
print("Embedding model:", EMBED_MODEL)


def embed(texts):
    """Turn a list of texts into vectors using the Gemini API (batches of 50, with retry)."""
    vectors = []
    for i in range(0, len(texts), 50):
        batch = texts[i:i + 50]
        for attempt in range(4):
            try:
                res = llm.models.embed_content(model=EMBED_MODEL, contents=batch)
                vectors.extend([e.values for e in res.embeddings])
                break
            except errors.APIError:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt * 2)
    return vectors


# ---------- Vector database (saved on disk, survives restarts) ----------
db = chromadb.PersistentClient(path="chroma_db")
col = db.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})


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


def index_pdf(path):
    name = os.path.basename(path)
    if is_indexed(name):
        return f"⏭️ {name}: already indexed"
    texts, metas, ids = [], [], []
    for page_no, page in enumerate(PdfReader(path).pages, start=1):
        for j, piece in enumerate(split_text((page.extract_text() or "").strip())):
            texts.append(piece)
            metas.append({"file": name, "page": page_no})
            ids.append(f"{name}|p{page_no}|{j}")
    if not texts:
        return f"⚠️ {name}: no text found (scanned PDF needs OCR)"
    vectors = embed(texts)
    for i in range(0, len(texts), 1000):
        col.add(ids=ids[i:i + 1000], documents=texts[i:i + 1000],
                embeddings=vectors[i:i + 1000], metadatas=metas[i:i + 1000])
    return f"✅ {name}: {len(texts)} chunks"


for f in sorted(os.listdir(PDF_DIR)):
    if f.lower().endswith(".pdf"):
        print(index_pdf(os.path.join(PDF_DIR, f)))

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
def handle_upload(files):
    if not files:
        return "No file selected"
    logs = []
    for f in files:
        src = f if isinstance(f, str) else f.name
        dst = os.path.join(PDF_DIR, os.path.basename(src))
        shutil.copy(src, dst)
        logs.append(index_pdf(dst))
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
    gr.ChatInterface(fn=chat, examples=["What is this document about?",
                                        "List the key points.",
                                        "这份文件的重点是什么？"])

demo.launch(server_name="0.0.0.0", server_port=7860)
