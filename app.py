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
TITLE = os.environ.get("APP_TITLE", "📚 AI Document Assistant")   # brand name per client
SUBTITLE = os.environ.get("APP_SUBTITLE", "Upload your documents (PDF, Word, Excel, PowerPoint, text) and ask questions. Every answer shows where it came from.")
APP_USERS = os.environ.get("APP_USERS", "")          # "alice:pass1,bob:pass2" -> login required
KPI_MODEL = os.environ.get("KPI_MODEL", "claude-sonnet-5-5")   # more careful model for dashboard numbers
PROVIDER = os.environ.get("LLM_PROVIDER", "gemini").lower()   # "claude" or "gemini"
MODEL = os.environ.get("MODEL", "gemini-3.8-flash")            # Gemini model
CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5")  # Claude model
CHUNK_SIZE = 1200                      # bigger chunks: fewer to embed, more context each
OVERLAP = 150
MAX_DISTANCE = 0.75                    # 越小越严格
PDF_DIR = "pdfs"                       # all uploaded documents live here (PDF, Word, Excel, PowerPoint, text)
SUPPORTED = (".pdf", ".docx", ".xlsx", ".xlsm", ".csv", ".pptx", ".txt", ".md")
OLD_FORMATS = {".doc": ".docx", ".xls": ".xlsx", ".ppt": ".pptx"}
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
if os.environ.get("EMBED_MAX_TOKENS"):                # read more of each chunk (needs a re-index to take effect)
    _embedder.max_seq_length = int(os.environ["EMBED_MAX_TOKENS"])
print("Embedding reads up to", getattr(_embedder, "max_seq_length", "?"), "tokens per chunk", flush=True)


def embed(texts):
    """Turn a list of texts into vectors on the local CPU (supports Chinese, English, Malay, Indonesian...)."""
    return _embedder.encode(texts, batch_size=32, show_progress_bar=False).tolist()


# ---------- Vector database (saved on disk, survives restarts) ----------
db = chromadb.PersistentClient(path="chroma_db")
col = db.get_or_create_collection("docs_v13", metadata={"hnsw:space": "cosine"})   # new format: markdown chunks
DONE_FILE = os.path.join("chroma_db", "indexed_files.json")   # files that finished indexing completely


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


import json as _json


def _done():
    try:
        with open(DONE_FILE) as fh:
            return _json.load(fh)
    except Exception:
        return {}


def _mark_done(name, n):
    d = _done()
    d[name] = n
    with open(DONE_FILE, "w") as fh:
        _json.dump(d, fh)


def _unmark(name):
    d = _done()
    d.pop(name, None)
    with open(DONE_FILE, "w") as fh:
        _json.dump(d, fh)


def is_indexed(name):
    """Only counts as indexed if the job FINISHED. Half-finished files are cleaned up and redone."""
    if name in _done():
        return True
    if col.get(where={"file": name}, limit=1)["ids"]:
        log(f"🔧 {name}: indexing was not finished last time, starting again")
        col.delete(where={"file": name})
    return False


# ---------- Readers: every format becomes markdown "pages" ----------
def _md_table(rows):
    rows = [["" if c is None else str(c).replace("\n", " ").replace("|", "/") for c in r] for r in rows]
    rows = [r for r in rows if any(c.strip() for c in r)]
    if not rows:
        return ""
    w = max(len(r) for r in rows)
    rows = [r + [""] * (w - len(r)) for r in rows]
    out = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * w]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def read_pdf(path, progress=None):
    """PDF -> markdown per page (keeps tables and headings). Falls back to plain text if needed."""
    try:
        import pymupdf, pymupdf4llm
        n = pymupdf.open(path).page_count
        name = os.path.basename(path)
        for start in range(0, n, 20):                       # 20 pages at a time keeps memory low
            batch = list(range(start, min(start + 20, n)))
            for k, page in enumerate(pymupdf4llm.to_markdown(path, pages=batch, page_chunks=True,
                                                             use_ocr=False, show_progress=False)):
                yield batch[k] + 1, f"page {batch[k] + 1}", page["text"]
            log(f"📖 {name}: converted page {batch[-1] + 1}/{n} to markdown")
            if progress:
                progress(0.4 * (batch[-1] + 1) / n, desc=f"Reading {name}: page {batch[-1] + 1}/{n}")
    except ImportError:
        for i, page in enumerate(PdfReader(path).pages, start=1):
            yield i, f"page {i}", page.extract_text() or ""


def read_docx(path, progress=None):
    """Word -> markdown (headings, paragraphs, tables in order). Split into ~3000-char 'sections'."""
    import docx
    d = docx.Document(path)
    blocks = []
    for el in d.element.body.iterchildren():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = docx.text.paragraph.Paragraph(el, d)
            t = p.text.strip()
            if not t:
                continue
            style = (p.style.name or "").lower() if p.style is not None else ""
            if style.startswith("heading"):
                level = "".join(ch for ch in style if ch.isdigit()) or "1"
                t = "#" * min(int(level), 6) + " " + t
            blocks.append(t)
        elif tag == "tbl":
            tb = docx.table.Table(el, d)
            blocks.append(_md_table([[c.text for c in r.cells] for r in tb.rows]))
    yield from _group(blocks, "section")


def read_pptx(path, progress=None):
    """PowerPoint -> one markdown 'page' per slide."""
    import pptx
    for i, slide in enumerate(pptx.Presentation(path).slides, start=1):
        parts = []
        for sh in slide.shapes:
            if sh.has_text_frame and sh.text_frame.text.strip():
                parts.append(sh.text_frame.text.strip())
            if getattr(sh, "has_table", False) and sh.has_table:
                parts.append(_md_table([[c.text for c in r.cells] for r in sh.table.rows]))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame.text.strip():
            parts.append("Notes: " + slide.notes_slide.notes_text_frame.text.strip())
        yield i, f"slide {i}", "\n\n".join(parts)


def read_table_file(path, progress=None):
    """Excel / CSV -> markdown tables, 40 rows per 'page', header repeated so every chunk makes sense."""
    import pandas as pd
    if path.lower().endswith(".csv"):
        sheets = {"CSV": pd.read_csv(path, dtype=str, keep_default_na=False)}
    else:
        sheets = pd.read_excel(path, sheet_name=None, dtype=str, header=None)
    n = 0
    for sheet, df in sheets.items():
        df = df.fillna("")
        rows = df.values.tolist()
        header = list(df.columns) if path.lower().endswith(".csv") else (rows.pop(0) if rows else [])
        for start in range(0, max(len(rows), 1), 40):
            n += 1
            part = rows[start:start + 40]
            label = f"sheet '{sheet}' rows {start + 1}-{start + len(part)}"
            yield n, label, f"## {sheet}\n\n" + _md_table([header] + part)


def read_text(path, progress=None):
    with open(path, encoding="utf-8", errors="ignore") as fh:
        yield from _group(fh.read().split("\n\n"), "section")


def _group(blocks, word, size=3000):
    """Join small blocks into 'pages' of about `size` characters."""
    page, buf, n = 1, [], 0
    for b in blocks:
        buf.append(b)
        n += len(b)
        if n >= size:
            yield page, f"{word} {page}", "\n\n".join(buf)
            page, buf, n = page + 1, [], 0
    if buf:
        yield page, f"{word} {page}", "\n\n".join(buf)


READERS = {".pdf": read_pdf, ".docx": read_docx, ".pptx": read_pptx, ".xlsx": read_table_file,
           ".xlsm": read_table_file, ".csv": read_table_file, ".txt": read_text, ".md": read_text}


def index_pdf(path, progress=None):
    """Read any supported document, split it into chunks, embed them and store them."""
    name = os.path.basename(path)
    ext = os.path.splitext(name)[1].lower()
    if ext in OLD_FORMATS:
        return f"⚠️ {name}: old {ext} format. Please save it as {OLD_FORMATS[ext]} and upload again."
    if ext not in READERS:
        return f"⚠️ {name}: file type {ext} is not supported"
    if is_indexed(name):
        msg = f"⏭️ {name}: already indexed"
        log(msg)
        return msg

    t0 = time.time()
    log(f"📖 {name}: reading")
    texts, metas, ids = [], [], []
    for page_no, label, text in READERS[ext](path, progress):
        for j, piece in enumerate(split_text((text or "").strip())):
            texts.append(piece)
            metas.append({"file": name, "page": page_no, "loc": label})
            ids.append(f"{name}|p{page_no}|{j}")

    if not texts:
        return f"⚠️ {name}: no text found (a scanned PDF needs OCR)"

    total = len(texts)
    log(f"🧮 {name}: embedding {total} chunks")
    vectors, t1, BATCH = [], time.time(), 64
    for i in range(0, total, BATCH):
        vectors.extend(embed(texts[i:i + BATCH]))
        done = len(vectors)
        speed = done / max(time.time() - t1, 0.001)
        eta = (total - done) / max(speed, 0.001)
        if (i // BATCH) % 5 == 0 or done == total:
            log(f"🧮 {name}: embedded {done}/{total} ({done * 100 // total}%), "
                f"{speed:.1f} chunks/s, about {eta / 60:.1f} min left")
        if progress:
            progress(0.4 + 0.6 * done / total, desc=f"Embedding {name}: {done}/{total} chunks")

    for i in range(0, total, 1000):
        col.add(ids=ids[i:i + 1000], documents=texts[i:i + 1000],
                embeddings=vectors[i:i + 1000], metadatas=metas[i:i + 1000])
    _mark_done(name, total)                       # only now does it count as "indexed"
    msg = f"✅ {name}: {total} chunks in {(time.time() - t0) / 60:.1f} min"
    log(msg)
    return msg


def index_existing_pdfs():
    """Index PDFs already in the folder (e.g. after a restart) without blocking the web page."""
    with INDEX_LOCK:
        files = sorted(f for f in os.listdir(PDF_DIR) if f.lower().endswith(SUPPORTED))
        log(f"Startup: {len(files)} document(s) in '{PDF_DIR}'")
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
if PROVIDER == "claude" or os.environ.get("ANTHROPIC_API_KEY"):
    import anthropic
    claude = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
                                 timeout=GEN_TIMEOUT_S, max_retries=2)
    print("Answer model: Claude", CLAUDE_MODEL, flush=True)


import re
RUNAWAY = re.compile(r"(.{1,30}?)\1{15,}", re.S)     # the same few characters repeated 15+ times


def clean_runaway(text):
    """Small models sometimes get stuck repeating '|---|---|...' forever. Cut the loop short."""
    fixed = RUNAWAY.sub(lambda m: m.group(1) * 3, text)
    lines = []
    for line in fixed.splitlines():
        if len(line) > 300 and set(line.strip()) <= set("|-: "):
            line = "|---" * 6 + "|"                       # a broken table divider: make it sane
        lines.append(line)
    return "\n".join(lines), fixed != text


def _ask_claude(prompt, max_tokens):
    t = time.time()
    msg = claude.messages.create(model=CLAUDE_MODEL, max_tokens=max_tokens,
                                 messages=[{"role": "user", "content": prompt}])
    text = "".join(b.text for b in msg.content if b.type == "text").strip()
    text, looped = clean_runaway(text)
    log(f"🤖 {CLAUDE_MODEL}: answered in {time.time() - t:.1f}s "
        f"({msg.usage.input_tokens} in / {msg.usage.output_tokens} out tokens, "
        f"stop={msg.stop_reason}, {len(text)} chars, blocks={[b.type for b in msg.content]}"
        + (", ⚠️ repetition loop removed" if looped else "") + ")")
    return text, msg.stop_reason, looped


def generate_claude(prompt):
    """Ask Claude for an answer. If it gets stuck in a loop or runs out of room, try once more, shorter."""
    try:
        text, stop, looped = _ask_claude(prompt, 8000)
        if looped or stop == "max_tokens":
            log("🔁 answer was too long or looped: asking again for a shorter answer")
            text2, stop2, looped2 = _ask_claude(
                prompt + "\n\nIMPORTANT: Keep the answer short (under 600 words). Tables: at most 6 columns "
                         "and 12 rows. Write each table divider row exactly once.", 4000)
            if text2 and not looped2:
                text, stop = text2, stop2
        if not text:
            return "⚠️ The AI returned an empty answer. Please try asking again."
        if stop == "max_tokens":
            text += "\n\n*(Answer was cut off because it was too long. Try asking for one part at a time.)*"
        return text
    except anthropic.AuthenticationError:
        log("⚠️ Claude: API key rejected (check ANTHROPIC_API_KEY)")
        return "⚠️ The AI key is not set up correctly. Please contact the admin."
    except anthropic.APIStatusError as e:
        log(f"⚠️ Claude: {e.status_code} {str(e)[:150]}")
    except Exception as e:
        log(f"⚠️ Claude: {type(e).__name__}: {str(e)[:150]}")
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
        ids, docs = [], []
        for off in range(0, n, 5000):                # read in batches (big databases hit a limit otherwise)
            data = col.get(include=["documents"], limit=5000, offset=off)
            ids += data["ids"]
            docs += data["documents"]
        BM25["ids"] = ids
        BM25["index"] = BM25Okapi([tokenize(d) for d in docs])
        BM25["count"] = n
        log(f"🔤 keyword index built: {n} chunks in {time.time() - t:.1f}s")
    return BM25

def file_for_year(query):
    """'pendapatan usaha 2023' -> the 2023 annual report, if we have one."""
    years = re.findall(r"\b(20\d\d)\b", query)
    if len(years) != 1:
        return None
    files = sorted(f for f in os.listdir(PDF_DIR) if years[0] in f)
    return files[0] if len(files) == 1 else None


def search(question, k=10, pool=30, file=None):
    """Hybrid search. If file is given, only search inside that one PDF."""
    if col.count() == 0:
        return []
    # 1) meaning search
    res = col.query(query_embeddings=embed([question]), n_results=min(pool, col.count()),
                    where={"file": file} if file else None)
    vec_ids = [i for i, d in zip(res["ids"][0], res["distances"][0]) if d <= MAX_DISTANCE]
    # 2) keyword search
    kw = keyword_index()
    scores = kw["index"].get_scores(tokenize(question))
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    kw_ids = []
    for i in order:
        if scores[i] <= 0 or len(kw_ids) >= pool:
            break
        if file is None or kw["ids"][i].startswith(file + "|"):
            kw_ids.append(kw["ids"][i])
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
    log(f"   meaning={len(vec_ids)} keyword={len(kw_ids)} → using top {len(best)}"
        + (f" (only in {file})" if file else ""))
    return [{"text": by_id[c][0], "file": by_id[c][1]["file"], "page": by_id[c][1]["page"]} for c in best]


MAX_PAGES = 6            # how many whole pages to give the AI
PAGE_CHARS = 6000        # cap per page (keeps cost low)

def expand_to_pages(hits, max_pages=MAX_PAGES, big=()):
    """A hit is a small piece of a page. Give the AI the WHOLE page instead,
    so a name and its title are never cut apart."""
    pages = []
    for h in hits:                                   # keep the search ranking order
        key = (h["file"], h["page"])
        if key not in pages:
            pages.append(key)
    out = []
    for f, p in pages[:max_pages]:
        got = col.get(where={"$and": [{"file": f}, {"page": p}]}, include=["documents", "metadatas"])
        parts = sorted(zip(got["ids"], got["documents"]), key=lambda x: int(x[0].rsplit("|", 1)[1]))
        text = "\n".join(d for _, d in parts)[:PAGE_CHARS * (2 if (f, p) in big else 1)]
        loc = (got["metadatas"][0] or {}).get("loc", f"page {p}") if got["metadatas"] else f"page {p}"
        out.append({"text": text, "file": f, "page": p, "loc": loc})
    return out


def plan_queries(question, history=""):
    """Ask the AI to turn the question (and the chat so far) into small searches.
    e.g. 'revenue 2021 to 2025' -> one search per year; 'and 2024?' -> uses the previous question."""
    if claude is None:
        return [question]
    t = time.time()
    try:
        msg = claude.messages.create(model=CLAUDE_MODEL, max_tokens=300, messages=[{"role": "user", "content":
            "You write search queries for a search engine over a company's own documents (reports, manuals, "
            "policies, spreadsheets). The documents may be in a different language from the question.\n"
            "Write at most 6 short search queries, one per line, nothing else. Make one query per year, "
            "company, product or topic the question covers. Use the words the documents themselves would use, "
            "and if the documents may be in another language, put the key words in both languages "
            "(e.g. 'pendapatan usaha revenue 2022'). Put exactly one year in a query that is about one year. "
            "For financial numbers, aim for consolidated summary figures (financial highlights, income statement). "
            "If the question is a follow-up (e.g. 'and 2024?', 'why?'), use the conversation to make it complete. "
            "If the question is simple, return just one query.\n\n"
            + (f"Conversation so far:\n{history}\n\n" if history else "") + "Question: " + question}])
        text = "".join(b.text for b in msg.content if b.type == "text")
        # remove list markers like "1." or "-" at the START only (keep years at the end!)
        queries = [re.sub(r"^\s*(?:\d+[.)]|[-•*])\s*", "", q).strip() for q in text.splitlines() if q.strip()][:6]
        log(f"🧭 planned {len(queries)} searches in {time.time() - t:.1f}s: {queries}")
        return queries or [question]
    except Exception as e:
        log(f"⚠️ planning failed ({type(e).__name__}), using the question as is")
        return [question]


def multi_search(question, history=""):
    """Run every planned search and mix the results so each part of the question gets pages."""
    queries = plan_queries(question, history)
    if len(queries) == 1:
        return search(queries[0], file=file_for_year(queries[0])), queries
    results = [search(q, k=4, file=file_for_year(q)) for q in queries]   # a year → search that year's report
    mixed = []
    for i in range(max(len(r) for r in results)):    # take the 1st of each, then the 2nd of each...
        for r in results:
            if i < len(r):
                mixed.append(r[i])
    return mixed, queries


# ---------- Financial highlights: always give the AI each report's summary table ----------
FIN_WORDS = re.compile(r"revenue|pendapatan|profit|laba|asset|aset|ebitda|equity|ekuitas|liabilit|"
                       r"cash|arus kas|dividen|financial|keuangan|income|margin|debt|utang|beban|expense", re.I)
HL_MARKERS = ["Ikhtisar Keuangan", "IKHTISAR KEUANGAN", "Ikhtisar Data Keuangan", "IKHTISAR DATA KEUANGAN",
              "Financial Highlights", "FINANCIAL HIGHLIGHTS", "Financial Highlight", "FINANCIAL HIGHLIGHT"]
BIG_NUM = re.compile(r"\d{1,3}(?:[.,]\d{3})+")      # 1.234.567 or 1,234,567
HL_CACHE = {}


def highlight_pages(file, n=2):
    """Find a report's 'Ikhtisar Keuangan / Financial Highlights' pages: the summary tables with
    several years of revenue, profit, assets... Picked by heading + how many big numbers the page has."""
    if file in HL_CACHE:
        return HL_CACHE[file]
    pages = set()
    for mk in HL_MARKERS:
        r = col.get(where={"file": file}, where_document={"$contains": mk}, include=["metadatas"], limit=300)
        pages.update(m["page"] for m in r["metadatas"])
    scored = []
    for p in sorted(pages)[:80]:
        g = col.get(where={"$and": [{"file": file}, {"page": p}]}, include=["documents"])
        text = "\n".join(g["documents"])
        low = text.lower()
        if "pendapatan" not in low and "revenue" not in low:
            continue
        score = len(BIG_NUM.findall(text)) + 5 * text.count("|")  // 20
        if any(w in low for w in ("rkap", "proyeksi", "projection", "target")):
            score //= 3                                      # budgets and forecasts are not actual results
        scored.append((score, -p, p))
    best = [p for s, _, p in sorted(scored, reverse=True)[:n] if s > 0]
    HL_CACHE[file] = best
    log(f"📊 highlights in {file}: pages {best}")
    return best


# ---------- Charts: the AI gives the numbers, the server draws the picture ----------
import re, json, uuid, tempfile
import matplotlib
matplotlib.use("Agg")                     # draw without a screen
import matplotlib.pyplot as plt

CHART_WORDS = re.compile(r"plot|graph|chart|grafik|diagram|visuali[sz]|trend|图|趋势", re.I)
CHART_DIR = os.path.join(tempfile.gettempdir(), "rag_charts")
os.makedirs(CHART_DIR, exist_ok=True)
CHART_RULE = """
7. The user wants a chart. First give the answer with a markdown table. Then, at the very end, add ONE block
   exactly like this (numbers only, null if a value is not in the documents, all values in the same unit):
```chart
{"title": "Revenue 2021-2025", "type": "line", "unit": "Rp trillion",
 "x": ["2021", "2022"], "series": [{"name": "Revenue", "values": [10.5, 12.1]}]}
```
   Use "type": "bar" for comparing categories, "line" for values over time."""


def draw_chart(reply):
    """Find the ```chart block, draw it as a PNG, and return (text without the block, png path or None)."""
    m = re.search(r"```chart\s*(\{.*?\})\s*```", reply, re.S)
    if not m:
        return reply, None
    text = (reply[:m.start()] + reply[m.end():]).strip()
    try:
        spec = json.loads(m.group(1))
        x = [str(v) for v in spec["x"]]
        fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
        series = spec["series"]
        for i, s in enumerate(series):
            vals = [float("nan") if v is None else float(v) for v in s["values"]]
            if spec.get("type") == "bar":
                w = 0.8 / len(series)
                pos = [j + (i - (len(series) - 1) / 2) * w for j in range(len(x))]
                bars = ax.bar(pos, vals, w, label=s.get("name"))
                ax.bar_label(bars, fmt="%.2f", fontsize=8)
            else:
                ax.plot(range(len(x)), vals, marker="o", linewidth=2, label=s.get("name"))
                for j, v in enumerate(vals):
                    if v == v:  # skip missing
                        ax.annotate(f"{v:,.2f}", (j, v), textcoords="offset points", xytext=(0, 7),
                                    ha="center", fontsize=8)
        ax.set_xticks(range(len(x)), x)
        ax.set_title(spec.get("title", ""))
        ax.set_ylabel(spec.get("unit", ""))
        ax.grid(alpha=0.3)
        if len(series) > 1:
            ax.legend()
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        path = os.path.join(CHART_DIR, f"{uuid.uuid4().hex}.png")
        fig.savefig(path)
        plt.close(fig)
        log(f"📊 chart drawn: {spec.get('title', '')} ({len(x)} points)")
        return text, path
    except Exception as e:
        log(f"⚠️ chart failed: {type(e).__name__}: {e}")
        return text + "\n\n*(Could not draw the chart for this answer.)*", None


def answer(question, history=""):
    if col.count() == 0:
        return "📂 No documents yet. Please upload a PDF above.", None
    t = time.time()
    hits, queries = multi_search(question, history)
    n_queries = len(queries)
    big = set()
    if FIN_WORDS.search(question + " " + " ".join(queries)):                     # a money question: add each report's summary pages first
        files = []
        for q in queries + [question]:
            f = file_for_year(q)
            if f and f not in files:
                files.append(f)
        if not files:
            all_docs = sorted(f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf"))
            files = all_docs if len(all_docs) <= 6 else []
        hl = [{"file": f, "page": p, "text": ""} for f in files for p in highlight_pages(f)]
        big = {(h["file"], h["page"]) for h in hl}
        hits = hl + hits
    log(f"🔎 question: {question[:60]!r} → {len(hits)} matching chunks in {time.time() - t:.2f}s")
    if not hits:
        return "I couldn't find this in the documents. Try asking in a different way.", None
    hits = expand_to_pages(hits, max_pages=min(16, max(MAX_PAGES, 2 * n_queries) + len(big)), big=big)
    log(f"📄 sending {len(hits)} full pages: " + ", ".join(f"{os.path.splitext(h['file'])[0][-4:]}:p{h['page']}" for h in hits))
    context = "\n\n".join(f"[{i+1}] (Source: {h['file']}, {h.get('loc', 'page ' + str(h['page']))})\n{h['text']}"
                          for i, h in enumerate(hits))
    chart_rule = CHART_RULE if CHART_WORDS.search(question) else ""
    prompt = f"""You are an assistant that answers ONLY from the documents below.
Rules:
1. Use only the information in [Documents]. Do not use outside knowledge.
2. If the answer is not in the documents, say it is not mentioned in the documents.
3. Put the source number after each key point, e.g. [1].
4. Reply in the same language as the question.
5. Numbers must belong to the company the question asks about. If no company is named, use the
   parent company / group CONSOLIDATED figures. Annual reports also contain subsidiaries' figures:
   never use a subsidiary's number for the parent. If only a subsidiary's figure is found, say so clearly.
   Always state the unit (e.g. Rp trillion) and convert all years to the same unit.
   Use ACTUAL results (Realisasi, audited figures). Never use targets or forecasts (RKAP, RJP, Target,
   Proyeksi, Projection) as results. A report often shows several years side by side: use those too.
   If two reports give different numbers for the same year, use the later report and say it was restated.
6. Format with plain text, bullet points and markdown tables only. Never output HTML or SVG.{chart_rule}

[Documents]
{context}

{"[Conversation so far]" + chr(10) + history + chr(10) + chr(10) if history else ""}[Question]
{question}"""
    reply = generate(prompt)
    if reply.startswith("⚠️"):          # AI failed: don't show sources
        return reply, None
    reply, chart = draw_chart(reply)
    sources = "\n".join(f"[{i+1}] {h['file']} — {h.get('loc', 'page ' + str(h['page']))}" for i, h in enumerate(hits))
    return f"{reply}\n\n---\n**📄 Sources**\n{sources}", chart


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


def doc_names():
    return sorted(f for f in os.listdir(PDF_DIR) if f.lower().endswith(SUPPORTED))


def list_files():
    names = doc_names()
    return "Indexed: " + (", ".join(names) if names else "(none yet)")


# ---------- File management: delete / re-index without the terminal ----------
def _forget(name):
    col.delete(where={"file": name})
    _unmark(name)
    HL_CACHE.pop(name, None)


def delete_file(name):
    if not name:
        return "Pick a file first", gr.Dropdown(choices=doc_names())
    with INDEX_LOCK:
        _forget(name)
        try:
            os.remove(os.path.join(PDF_DIR, name))
        except FileNotFoundError:
            pass
    log(f"🗑️ {name}: deleted (file and its chunks)")
    return f"🗑️ Deleted {name}. Total chunks: {col.count()}", gr.Dropdown(choices=doc_names(), value=None)


def reindex_file(name, progress=gr.Progress()):
    if not name:
        return "Pick a file first"
    with INDEX_LOCK:
        _forget(name)
        msg = index_pdf(os.path.join(PDF_DIR, name), progress)
    return msg + f"\nTotal chunks: {col.count()}"


# ---------- Chat: remembers the last few turns so follow-up questions work ----------
import inspect
# Gradio 5 needs type="messages"; Gradio 6 removed the option (messages is the only mode)
CHAT_KW = {"type": "messages"} if "type" in inspect.signature(gr.ChatInterface.__init__).parameters else {}


def _history_text(history, turns=4):
    """Turn the last few chat messages into plain text (skip pictures and the Sources lists)."""
    lines = []
    for m in (history or [])[-turns:]:
        if isinstance(m, dict):
            role, content = m.get("role"), m.get("content")
        elif isinstance(m, (list, tuple)) and len(m) == 2:          # old Gradio pair format
            lines += [f"User: {m[0]}", f"Assistant: {m[1]}"]
            continue
        else:
            continue
        if isinstance(content, list):
            content = " ".join(c.get("text", "") for c in content if isinstance(c, dict))
        if not isinstance(content, str) or not content.strip():
            continue
        content = content.split("\n---\n**📄 Sources**")[0][:800]
        lines.append(f"{'User' if role == 'user' else 'Assistant'}: {content}")
    return "\n".join(lines)


def chat(message, history):
    text, chart = answer(message, _history_text(history))
    if chart:
        return [text, gr.Image(value=chart, show_label=False)]   # answer + chart picture
    return text


# ---------- KPI dashboard: pull key figures once, with the page they came from ----------
KPI_FILE = os.path.join("chroma_db", "kpis.json")
KPI_LIST = ["Revenue", "Operating profit", "EBITDA", "Net profit", "Total assets", "Total liabilities",
            "Total equity", "Operating cash flow", "Capital expenditure", "Dividends"]


def _report_year(name):
    years = re.findall(r"(?:19|20)\d\d", name)
    return int(years[-1]) if years else 0


def _page_text(file, page, cap=12000):
    g = col.get(where={"$and": [{"file": file}, {"page": page}]}, include=["documents"])
    parts = sorted(zip(g["ids"], g["documents"]), key=lambda x: int(x[0].rsplit("|", 1)[1]))
    return "\n".join(d for _, d in parts)[:cap]


def _digits(s):
    return re.sub(r"\D", "", str(s))


def _verified(printed, value_bn, text):
    """Light check: does the number (as printed, or its first digits) appear on the source page?"""
    page = _digits(text)
    d = _digits(printed or "").lstrip("0")
    if len(d) >= 4 and d[:6] in page:
        return True
    d2 = _digits(f"{abs(float(value_bn)):.3f}").lstrip("0")[:4]
    return len(d2) >= 4 and d2 in page


def _json_from(text):
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0)) if m else {}


def extract_kpis(progress=gr.Progress()):
    """For every report: find its financial summary pages, ask the AI for the KPIs as JSON, check them."""
    if claude is None:
        return "⚠️ The dashboard needs a Claude key (ANTHROPIC_API_KEY)."
    files = [f for f in doc_names() if f.lower().endswith((".pdf", ".xlsx", ".xlsm", ".csv", ".docx"))]
    rows = []
    for i, f in enumerate(files):
        progress(i / max(len(files), 1), desc=f"Reading figures from {f}")
        pages = highlight_pages(f, n=3)
        if not pages:                                          # no "financial highlights" page: use search
            pages = list(dict.fromkeys(h["page"] for h in search(
                "financial highlights revenue net profit total assets pendapatan laba aset", k=6, file=f)))[:3]
        texts = {p: _page_text(f, p) for p in pages}
        if not texts:
            continue
        context = "\n\n".join(f"[page {p}]\n{t}" for p, t in texts.items())
        try:
            msg = claude.messages.create(model=KPI_MODEL, max_tokens=4000, messages=[{"role": "user", "content":
                "Extract key financial figures from these report pages. Return ONLY JSON like:\n"
                '{"company": "...", "currency": "IDR", "kpis": [{"name": "Revenue", "year": 2023, '
                '"value_bn": 32648.1, "page": 3, "as_printed": "32.648.112"}]}\n'
                f"Rules: use these names where they fit: {', '.join(KPI_LIST)}. Only ACTUAL results, never "
                "targets, budgets (RKAP/RJP) or projections. Consolidated group figures only, not subsidiaries. "
                "Include every year shown in the tables. value_bn = the value in BILLIONS of the currency "
                "(convert from thousands/millions as the page states); as_printed = the number exactly as "
                "printed. Skip anything you are unsure about.\n\n" + context}])
            data = _json_from("".join(b.text for b in msg.content if b.type == "text"))
        except Exception as e:
            log(f"⚠️ KPI extraction failed for {f}: {type(e).__name__}: {str(e)[:150]}")
            continue
        for k in data.get("kpis", []):
            try:
                page = int(k.get("page") or pages[0])
                ok = _verified(k.get("as_printed"), k["value_bn"], texts.get(page, ""))
                rows.append({"kpi": str(k["name"]), "year": int(k["year"]), "value_bn": float(k["value_bn"]),
                             "currency": data.get("currency", ""), "file": f, "page": page, "checked": ok,
                             "report_year": _report_year(f)})
            except Exception as e:
                log(f"⚠️ skipped a figure in {f}: {type(e).__name__} {str(k)[:80]}")
                continue
        log(f"📊 {f}: {len(data.get('kpis', []))} figures from pages {pages}")
    # one value per KPI and year: the most recent report wins (it may restate older years)
    best = {}
    for r in sorted(rows, key=lambda r: (r["report_year"], r["checked"])):
        best[(r["kpi"], r["year"])] = r
    final = sorted(best.values(), key=lambda r: (r["kpi"], r["year"]))
    with open(KPI_FILE, "w") as fh:
        json.dump(final, fh, indent=1)
    checked = sum(r["checked"] for r in final)
    return f"✅ {len(final)} figures saved ({checked} found word-for-word in the source page). Open the dashboard below."


def _load_kpis():
    try:
        with open(KPI_FILE) as fh:
            return json.load(fh)
    except Exception:
        return []


def _fmt(v):
    return f"{v:,.1f}"


def build_dashboard():
    rows = _load_kpis()
    if not rows:
        return "No figures yet. Click **Extract KPIs** first.", [], [], None
    cur = rows[0].get("currency", "")
    by = {}
    for r in rows:
        by.setdefault(r["kpi"], {})[r["year"]] = r
    order = [k for k in KPI_LIST if k in by] + sorted(k for k in by if k not in KPI_LIST)
    # KPI cards: latest year and change vs the year before
    cards = []
    for k in order:
        yrs = sorted(by[k])
        last = by[k][yrs[-1]]
        line = f"**{k} {yrs[-1]}:** {cur} {_fmt(last['value_bn'])} bn"
        if len(yrs) > 1 and by[k][yrs[-2]]["value_bn"]:
            prev = by[k][yrs[-2]]["value_bn"]
            ch = (last["value_bn"] - prev) / abs(prev) * 100
            line += f" ({'▲' if ch >= 0 else '▼'} {ch:+.1f}% vs {yrs[-2]})"
        cards.append("- " + line)
    md = f"### Key figures ({cur} billion)\n" + "\n".join(cards)
    # charts: one line per KPI with 2+ years
    charts = []
    for k in order:
        yrs = sorted(by[k])
        if len(yrs) < 2:
            continue
        vals = [by[k][y]["value_bn"] for y in yrs]
        fig, ax = plt.subplots(figsize=(6, 3.4), dpi=110)
        ax.plot([str(y) for y in yrs], vals, marker="o", linewidth=2)
        for x, v in zip([str(y) for y in yrs], vals):
            ax.annotate(_fmt(v), (x, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
        ax.set_title(f"{k} ({cur} bn)")
        ax.grid(alpha=0.3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        path = os.path.join(CHART_DIR, f"kpi_{uuid.uuid4().hex}.png")
        fig.savefig(path)
        plt.close(fig)
        charts.append((path, k))
        if len(charts) == 8:
            break
    table = [[r["kpi"], r["year"], _fmt(r["value_bn"]), r["currency"], f"{r['file']} p.{r['page']}",
              "✅" if r["checked"] else "⚠️ check"] for r in rows]
    csv_path = os.path.join(CHART_DIR, "kpis.csv")
    with open(csv_path, "w", encoding="utf-8") as fh:
        fh.write("kpi,year,value_bn,currency,source,checked\n")
        for r in rows:
            fh.write(f"{r['kpi']},{r['year']},{r['value_bn']},{r['currency']},\"{r['file']} p.{r['page']}\",{r['checked']}\n")
    return md, charts, table, csv_path


def write_insights(progress=gr.Progress()):
    """The monthly-report text: what changed, possible reasons, 3 actions, caveats."""
    rows = _load_kpis()
    if not rows:
        return "No figures yet. Click **Extract KPIs** first."
    if claude is None:
        return "⚠️ Insights need a Claude key (ANTHROPIC_API_KEY)."
    progress(0.2, desc="Looking for explanations in the documents")
    # give the AI the figures plus a few pages that explain performance
    hits = search("analisis kinerja keuangan penyebab kenaikan penurunan pendapatan laba "
                  "management discussion performance analysis reasons", k=6)
    pages = expand_to_pages(hits, max_pages=4)
    context = "\n\n".join(f"[{i+1}] ({h['file']}, {h.get('loc', 'page ' + str(h['page']))})\n{h['text']}"
                          for i, h in enumerate(pages))
    table = "\n".join(f"{r['kpi']} | {r['year']} | {r['value_bn']} bn {r['currency']} | {r['file']} p.{r['page']}"
                      for r in rows)
    progress(0.5, desc="Writing the report")
    try:
        msg = claude.messages.create(model=KPI_MODEL, max_tokens=2500, messages=[{"role": "user", "content":
            "You are a business analyst writing a one-page management report for the company's leadership.\n"
            "Use ONLY the figures and documents below. Sections (markdown):\n"
            "## What changed\n(the 3-5 biggest movements, with numbers and % change)\n"
            "## Likely reasons\n(only what the documents say, cite like [1]; if they do not explain it, say so)\n"
            "## 3 recommended actions\n(practical, tied to the numbers)\n"
            "## Data caveats\n(missing years, figures marked as needing a check)\n"
            "Keep it under 450 words. Tables at most 5 columns.\n\n"
            f"[Figures: KPI | year | value | source]\n{table}\n\n[Documents]\n{context}"}])
        text, _ = clean_runaway("".join(b.text for b in msg.content if b.type == "text").strip())
    except Exception as e:
        return f"⚠️ Could not write the report: {type(e).__name__}"
    sources = "\n".join(f"[{i+1}] {h['file']} — {h.get('loc', 'page ' + str(h['page']))}" for i, h in enumerate(pages))
    log("📝 insights written")
    return text + "\n\n---\n**📄 Sources**\n" + sources + \
        "\n\n*Business analysis from the documents provided; not accounting, tax or investment advice.*"


# ---------- Web page ----------
with gr.Blocks(title=TITLE) as demo:
    gr.Markdown(f"# {TITLE}\n{SUBTITLE}")
    with gr.Tab("💬 Ask"):
        gr.ChatInterface(fn=chat, **CHAT_KW, examples=["What is this document about?",
                                                        "List the key points.",
                                                        "这份文件的重点是什么？",
                                                        "Plot the revenue from 2021 to 2025"])
    with gr.Tab("📊 Dashboard"):
        gr.Markdown("Pull the key figures from your reports once (each with its source page), "
                    "then view them as cards, charts and a table. ✅ = number found word-for-word on the source page.")
        with gr.Row():
            kpi_btn = gr.Button("1️⃣ Extract KPIs", variant="primary")
            show_btn = gr.Button("2️⃣ Show dashboard")
            ins_btn = gr.Button("3️⃣ Write monthly report")
        kpi_status = gr.Textbox(label="Status", lines=2)
        cards = gr.Markdown()
        gallery = gr.Gallery(label="Trends", columns=2, height="auto")
        kpi_table = gr.Dataframe(headers=["KPI", "Year", "Value (bn)", "Currency", "Source", "Check"],
                                 label="All figures", wrap=True)
        csv_out = gr.File(label="Download figures (CSV)")
        insights = gr.Markdown()
        kpi_btn.click(extract_kpis, outputs=kpi_status).then(build_dashboard,
                                                             outputs=[cards, gallery, kpi_table, csv_out])
        show_btn.click(build_dashboard, outputs=[cards, gallery, kpi_table, csv_out])
        ins_btn.click(write_insights, outputs=insights)
    with gr.Tab("📁 Documents"):
        uploader = gr.File(file_count="multiple", file_types=list(SUPPORTED) + list(OLD_FORMATS),
                           label="Upload: PDF, Word (.docx), Excel (.xlsx/.csv), PowerPoint (.pptx), text")
        status = gr.Textbox(label="Status", value=list_files(), lines=3)
        with gr.Row():
            pick = gr.Dropdown(choices=doc_names(), label="Choose a document", scale=3)
            del_btn = gr.Button("🗑️ Delete", scale=1)
            re_btn = gr.Button("🔁 Re-index", scale=1)
        uploader.upload(handle_upload, inputs=uploader, outputs=status).then(
            lambda: gr.Dropdown(choices=doc_names()), outputs=pick)
        del_btn.click(delete_file, inputs=pick, outputs=[status, pick])
        re_btn.click(reindex_file, inputs=pick, outputs=status)
        with gr.Row():
            live = gr.Textbox(label="Server status (latest step)", value=lambda: STATUS["text"], lines=1, scale=4)
            gr.Button("🔄 Refresh status", scale=1).click(lambda: STATUS["text"], outputs=live)

users = [tuple(u.split(":", 1)) for u in APP_USERS.split(",") if ":" in u]
demo.launch(server_name="0.0.0.0", server_port=7860, auth=users or None,
            allowed_paths=[CHART_DIR])
