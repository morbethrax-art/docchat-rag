"""DocChat — chat with your documents (Retrieval-Augmented Generation).

Pipeline: load PDF/TXT/MD -> split into overlapping chunks -> index with TF-IDF
(word + character n-grams) -> retrieve top-k chunks per question -> Gemini answers
using only those chunks and cites them as [1], [2]...
"""
import os
import re

import gradio as gr
import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")


# ---------------------------------------------------------------- ingestion
def read_file(path: str) -> list[tuple[str, str]]:
    """Return [(source_label, text)] — one entry per PDF page or per text file."""
    name = os.path.basename(path)
    if path.lower().endswith(".pdf"):
        reader = PdfReader(path)
        return [(f"{name} p.{i + 1}", page.extract_text() or "") for i, page in enumerate(reader.pages)]
    with open(path, encoding="utf-8", errors="ignore") as f:
        return [(name, f.read())]


def chunk(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    out, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        # prefer to break at a sentence boundary
        cut = text.rfind(". ", start + size // 2, end)
        end = cut + 1 if cut != -1 and end < len(text) else end
        out.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in out if len(c) > 40]


class Index:
    def __init__(self, files: list[str]):
        self.chunks, self.sources = [], []
        for f in files:
            for label, text in read_file(f):
                for c in chunk(text):
                    self.chunks.append(c)
                    self.sources.append(label)
        if not self.chunks:
            raise ValueError("No readable text found in those files.")
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.m_word = self.vec.fit_transform(self.chunks)
        self.m_char = self.char.fit_transform(self.chunks)

    def search(self, query: str, k: int = 5):
        s = 0.7 * cosine_similarity(self.vec.transform([query]), self.m_word)[0] \
            + 0.3 * cosine_similarity(self.char.transform([query]), self.m_char)[0]
        top = np.argsort(-s)[:k]
        return [(self.chunks[i], self.sources[i], float(s[i])) for i in top if s[i] > 0.02]


# ---------------------------------------------------------------- generation
def build_prompt(question: str, hits) -> str:
    context = "\n\n".join(f"[{i + 1}] (source: {src})\n{text}" for i, (text, src, _) in enumerate(hits))
    return (
        "You answer questions using ONLY the numbered context passages below.\n"
        "Cite passages inline like [1] or [2][3]. If the answer is not in the context, say "
        "\"I couldn't find that in the documents.\" Be concise and clear.\n\n"
        f"CONTEXT:\n{context}\n\nQUESTION: {question}\nANSWER:"
    )


def generate(prompt: str) -> str:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return "⚠️ Set the GEMINI_API_KEY environment variable to enable answers (free key: https://aistudio.google.com/apikey)."
    from google import genai
    client = genai.Client(api_key=key)
    return client.models.generate_content(model=MODEL, contents=prompt).text


# ---------------------------------------------------------------- UI
def index_files(files):
    if not files:
        return None, "Upload at least one PDF, TXT or MD file."
    paths = [f if isinstance(f, str) else f.name for f in files]
    try:
        idx = Index(paths)
    except Exception as e:  # noqa: BLE001
        return None, f"❌ {e}"
    return idx, f"✅ Indexed **{len(paths)} file(s)** into **{len(idx.chunks)} chunks**. Ask away!"


def answer(question, history, idx):
    history = history or []
    if not question.strip():
        return history, "", ""
    if idx is None:
        history += [{"role": "user", "content": question},
                    {"role": "assistant", "content": "Please upload and index documents first."}]
        return history, "", ""
    hits = idx.search(question)
    reply = generate(build_prompt(question, hits)) if hits else "I couldn't find anything relevant in the documents."
    sources = "\n\n".join(f"**[{i + 1}] {src}** · score {score:.2f}\n> {text[:280]}…"
                          for i, (text, src, score) in enumerate(hits))
    history += [{"role": "user", "content": question}, {"role": "assistant", "content": reply}]
    return history, "", sources or "_No matching passages._"


with gr.Blocks(title="DocChat — chat with your documents") as demo:
    gr.Markdown("# 📄 DocChat\nUpload PDFs or text files, then ask questions. Answers cite the exact passages they came from.")
    idx_state = gr.State(None)
    with gr.Row():
        with gr.Column(scale=1):
            files = gr.File(file_count="multiple", file_types=[".pdf", ".txt", ".md"], label="Documents")
            btn = gr.Button("Index documents", variant="primary")
            status = gr.Markdown()
            gr.Markdown("### Retrieved passages")
            sources = gr.Markdown()
        with gr.Column(scale=2):
            chat = gr.Chatbot(height=520, label="Chat")
            q = gr.Textbox(placeholder="e.g. What is the refund policy?", label="Your question")
    btn.click(index_files, files, [idx_state, status])
    q.submit(answer, [q, chat, idx_state], [chat, q, sources])

if __name__ == "__main__":
    # 0.0.0.0 + $PORT so it also runs on hosts like Render; locally it opens on http://127.0.0.1:7860
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
