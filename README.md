---
title: DocChat
emoji: 📄
sdk: gradio
app_file: app.py
---
# DocChat — Chat With Your Documents (RAG)

Upload PDFs or text files and ask questions in plain English. DocChat retrieves the most relevant passages and has Google Gemini answer **only from those passages**, with inline citations like `[1]` so every answer can be checked.

## How it works
1. **Ingest:** PDFs are read page by page (`pypdf`); text is split into ~900-character chunks with 150-character overlap, breaking on sentence boundaries.
2. **Index:** hybrid TF-IDF retrieval: word 1–2-grams (70%) + character 3–5-grams (30%), so typos and partial words still match.
3. **Retrieve:** top-5 chunks by cosine similarity, shown in the sidebar with scores.
4. **Generate:** Gemini gets a grounded prompt (answer only from context, cite passages, admit when the answer isn't there).

## Run
```bash
pip install -r requirements.txt
export GEMINI_API_KEY=your_key      # free at https://aistudio.google.com/apikey  (Windows: set GEMINI_API_KEY=...)
python app.py                       # opens http://127.0.0.1:7860
python -m pytest                    # offline retrieval tests
```
Try it with `sample_docs/acme_handbook.md`: "How many days of paid leave do I get?"

## Deploy free
Create a Gradio Space on Hugging Face, upload these files, and add `GEMINI_API_KEY` under *Settings → Secrets*.

## Next steps
Swap TF-IDF for dense embeddings + a vector DB (FAISS/Chroma), add re-ranking, stream responses.
