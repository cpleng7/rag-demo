"""
AI Document Assistant (RAG) - lightweight server version (AWS Lightsail)
Embeddings are computed on the server (needs ~2 GB RAM); Gemini writes the answers.
Choose the AI with LLM_PROVIDER=claude or gemini (in /etc/rag-demo.env).
Keys: ANTHROPIC_API_KEY for Claude, GEMINI_API_KEY for Gemini.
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
PROVIDER = os.environ.get("LLM_PROVIDER", "gemini").lower()   # "claude" or "gemini"
MODEL = os.environ.get("MODEL", "gemini-3.8-flash")            # Gemini model
CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5")  # Claude model
CHUNK_SIZE = 500
OVERLAP = 100
MAX_DISTANCE = 0.75                    # 越小越严格
PDF_DIR = "pdfs"                       # 放在 Space 这个文件夹的 PDF 会在启动时自动索引
# =====================================

os.makedirs(PDF_DIR, exist_ok=True)

# ---------- Gemini client ----------
from google.genai import types

GEN_TIMEOUT_S = 60        # max seconds to wait for one Gemini reply
ANSWER_BUDGET_S = 90      # max seconds for the whole answer, including retries
llm = genai.Client(api_key=os.environ.get("GEMINI_API_KEY", ""),
                   http_options=types.HttpOptions(timeout=GEN_TIMEOUT_S * 1000))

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
        msg = f"⏭️ {name}: already indexed"
        log(msg)
        return msg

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
        try:
            keyword_index()          # build the keyword index now, not on the first question
        except NameError:
            pass                     # app still loading; it will be built on the first question
        log(f"Ready. Database has {col.count()} chunks.")


threading.Thread(target=index_existing_pdfs, daemon=True).start()

# ---------- Answer model (auto retry + backup models) ----------
all_flash = [m.name.replace("models/", "") for m in _models
             if _supports(m, "generateContent") and "flash" in m.name
             and not any(x in m.name for x in ["image", "tts", "live", "audio", "embed"])]
CANDIDATES = ([MODEL] + [m for m in sorted(all_flash, reverse=True) if m != MODEL])[:3]
print("Answer models:", CANDIDATES, flush=True)


FAST = {"cfg": types.GenerateContentConfig(
    thinking_config=types.ThinkingConfig(thinking_level="low"))}

def generate_gemini(prompt):
    """Ask Gemini for an answer. Gives up after ANSWER_BUDGET_S seconds instead of waiting forever."""
    start = time.time()
    for model in CANDIDATES:
        for attempt in (1, 2):
            if time.time() - start > ANSWER_BUDGET_S:
                log(f"⏱️ gave up after {time.time() - start:.0f}s")
                return "⚠️ The AI service is slow right now. Please try again in a minute."
            t = time.time()
            try:
                text = llm.models.generate_content(model=model, contents=prompt, config=FAST['cfg']).text
                log(f"🤖 {model}: answered in {time.time() - t:.1f}s (attempt {attempt})")
                return text
            except errors.ServerError as e:      # 503 busy: wait a little, try once more
                log(f"⚠️ {model}: busy ({e.code}) after {time.time() - t:.1f}s, attempt {attempt}")
                time.sleep(3)
            except errors.ClientError as e:      # 404 / 429 quota: move to the next model
                if e.code == 400 and FAST["cfg"] is not None:   # model doesn't accept "think less"
                    log(f"ℹ️ {model}: thinking setting not supported, using default")
                    FAST["cfg"] = None
                    continue
                log(f"⚠️ {model}: {e.code} {str(e)[:120]}")
                break
            except Exception as e:               # timeout or network problem
                log(f"⚠️ {model}: {type(e).__name__} after {time.time() - t:.1f}s")
                break
    return "⚠️ The AI service is busy right now. Please try again in a few minutes."


# ---------- Claude ----------
claude = None
if PROVIDER == "claude":
    import anthropic
    claude = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
                                 timeout=GEN_TIMEOUT_S, max_retries=2)
    print("Answer model: Claude", CLAUDE_MODEL, flush=True)


def generate_claude(prompt):
    """Ask Claude for an answer (the SDK retries busy errors twice by itself)."""
    t = time.time()
    try:
        msg = claude.messages.create(model=CLAUDE_MODEL, max_tokens=1500,
                                     messages=[{"role": "user", "content": prompt}])
        text = "".join(b.text for b in msg.content if b.type == "text")
        log(f"🤖 {CLAUDE_MODEL}: answered in {time.time() - t:.1f}s "
            f"({msg.usage.input_tokens} in / {msg.usage.output_tokens} out tokens)")
        return text
    except anthropic.AuthenticationError:
        log("⚠️ Claude: API key rejected (check ANTHROPIC_API_KEY)")
        return "⚠️ The AI key is not set up correctly. Please contact the admin."
    except anthropic.APIStatusError as e:
        log(f"⚠️ Claude: {e.status_code} {str(e)[:150]}")
    except Exception as e:
        log(f"⚠️ Claude: {type(e).__name__} after {time.time() - t:.1f}s")
    return "⚠️ The AI service is busy right now. Please try again in a few minutes."


def generate(prompt):
    return generate_claude(prompt) if PROVIDER == "claude" else generate_gemini(prompt)


# ---------- 检索 + 回答 ----------
# ---------- Hybrid search: meaning (vectors) + exact words (BM25) ----------
import re
from rank_bm25 import BM25Okapi

def tokenize(text):
    return re.findall(r"\w+", text.lower())

BM25 = {"index": None, "ids": [], "count": -1}

def keyword_index():
    """Build the keyword index once (and again after new PDFs are added)."""
    n = col.count()
    if BM25["count"] != n:
        t = time.time()
        data = col.get(include=["documents"])
        BM25["ids"] = data["ids"]
        BM25["index"] = BM25Okapi([tokenize(d) for d in data["documents"]])
        BM25["count"] = n
        log(f"🔤 keyword index built: {n} chunks in {time.time() - t:.1f}s")
    return BM25

def search(question, k=10, pool=30):
    if col.count() == 0:
        return []
    # 1) meaning search
    res = col.query(query_embeddings=embed([question]), n_results=min(pool, col.count()))
    vec_ids = [i for i, d in zip(res["ids"][0], res["distances"][0]) if d <= MAX_DISTANCE]
    # 2) keyword search
    kw = keyword_index()
    scores = kw["index"].get_scores(tokenize(question))
    top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:pool]
    kw_ids = [kw["ids"][i] for i in top if scores[i] > 0]
    # 3) merge both lists (Reciprocal Rank Fusion): chunks high in either list win
    rrf = {}
    for ranked in (vec_ids, kw_ids):
        for rank, cid in enumerate(ranked):
            rrf[cid] = rrf.get(cid, 0) + 1 / (60 + rank)
    best = sorted(rrf, key=rrf.get, reverse=True)[:k]
    if not best:
        return []
    got = col.get(ids=best, include=["documents", "metadatas"])
    by_id = {i: (d, m) for i, d, m in zip(got["ids"], got["documents"], got["metadatas"])}
    log(f"   meaning={len(vec_ids)} keyword={len(kw_ids)} → using top {len(best)}")
    return [{"text": by_id[c][0], "file": by_id[c][1]["file"], "page": by_id[c][1]["page"]} for c in best]


MAX_PAGES = 6            # how many whole pages to give the AI
PAGE_CHARS = 4000        # cap per page (keeps cost low)

def expand_to_pages(hits, max_pages=MAX_PAGES):
    """A hit is a small piece of a page. Give the AI the WHOLE page instead,
    so a name and its title are never cut apart."""
    pages = []
    for h in hits:                                   # keep the search ranking order
        key = (h["file"], h["page"])
        if key not in pages:
            pages.append(key)
    out = []
    for f, p in pages[:max_pages]:
        got = col.get(where={"$and": [{"file": f}, {"page": p}]}, include=["documents"])
        parts = sorted(zip(got["ids"], got["documents"]), key=lambda x: int(x[0].rsplit("|", 1)[1]))
        text = " ".join(d for _, d in parts)[:PAGE_CHARS]
        out.append({"text": text, "file": f, "page": p})
    return out


def plan_queries(question):
    """Ask the AI to split a big question into small searches.
    e.g. 'revenue 2021 to 2025' -> one search per year. Simple questions stay as one search."""
    if PROVIDER != "claude":
        return [question]
    t = time.time()
    try:
        msg = claude.messages.create(model=CLAUDE_MODEL, max_tokens=300, messages=[{"role": "user", "content":
            "You write search queries for a document search engine. The documents are company annual "
            "reports, mostly in Indonesian, some in English.\n"
            "Split the question below into at most 6 short search queries, one per line, nothing else. "
            "Make one query per year, company, or topic the question covers, and use the words the "
            "report itself would use, in Indonesian AND English (e.g. 'pendapatan usaha 2022 revenue'). "
            "If the question is simple, return just one query.\n\nQuestion: " + question}])
        text = "".join(b.text for b in msg.content if b.type == "text")
        queries = [q.strip(" -•*0123456789.").strip() for q in text.splitlines() if q.strip()][:6]
        log(f"🧭 planned {len(queries)} searches in {time.time() - t:.1f}s: {queries}")
        return queries or [question]
    except Exception as e:
        log(f"⚠️ planning failed ({type(e).__name__}), using the question as is")
        return [question]


def multi_search(question):
    """Run every planned search and mix the results so each part of the question gets pages."""
    queries = plan_queries(question)
    if len(queries) == 1:
        return search(queries[0]), 1
    results = [search(q, k=4) for q in queries]
    mixed = []
    for i in range(max(len(r) for r in results)):    # take the 1st of each, then the 2nd of each...
        for r in results:
            if i < len(r):
                mixed.append(r[i])
    return mixed, len(queries)


def answer(question):
    if col.count() == 0:
        return "📂 No documents yet. Please upload a PDF above."
    t = time.time()
    hits, n_queries = multi_search(question)
    log(f"🔎 question: {question[:60]!r} → {len(hits)} matching chunks in {time.time() - t:.2f}s")
    if not hits:
        return "I couldn't find this in the documents. Try asking in a different way."
    hits = expand_to_pages(hits, max_pages=min(12, max(MAX_PAGES, 2 * n_queries)))
    log(f"📄 sending {len(hits)} full pages: " + ", ".join(f"p{h['page']}" for h in hits))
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
    reply = generate(prompt)
    if reply.startswith("⚠️"):          # AI failed: don't show sources
        return reply
    sources = "\n".join(f"[{i+1}] {h['file']} — page {h['page']}" for i, h in enumerate(hits))
    return f"{reply}\n\n---\n**📄 Sources**\n{sources}"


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
