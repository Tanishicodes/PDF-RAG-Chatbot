# 📄 PDF RAG Chatbot

Chat with your PDFs. Upload one or more PDFs, ask questions, and get answers **only from your documents**, with citations (file name + page number).

**Stack:** Python · Streamlit · LangChain · PyMuPDF · Sentence Transformers · FAISS · Groq API

## How it works

```
PDF upload → PyMuPDF text extraction (per page) → chunking → Sentence Transformers embeddings
→ FAISS index → semantic search → Groq LLM (answers only from retrieved text) → answer + citations
```

| File | Purpose |
|---|---|
| `app.py` | Streamlit dashboard (upload, chat, sources) |
| `pdf_processor.py` | PDF validation, text extraction, chunking with page metadata |
| `vector_store.py` | Embeddings + FAISS (add / remove / search) |
| `rag_chain.py` | Follow-up rewriting, grounded prompt, citations, Groq error handling |
| `config.py` | Settings (overridable via `.env`) |
| `test_pipeline.py` | Offline end-to-end test (no internet / API key needed) |

## Setup in VS Code (beginner friendly)

1. Install **Python 3.10, 3.11 or 3.12** from https://www.python.org/downloads/ (on Windows tick **"Add Python to PATH"**) and **VS Code** from https://code.visualstudio.com/. In VS Code, install the *Python* extension.
2. Get a free Groq API key: https://console.groq.com/keys
3. Open this folder in VS Code: **File → Open Folder…** → choose `pdf-rag-chatbot`.
4. Open the terminal: **Terminal → New Terminal**, then run the commands for your system.

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
```
If activation is blocked, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again.

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

5. Open the new `.env` file and paste your key: `GROQ_API_KEY=gsk_your_key_here` (no quotes), then save.
   (Alternatively, skip this and paste the key into the app's sidebar.)
6. If VS Code asks which interpreter to use, choose the one inside `.venv`.
7. Start the app:
```bash
streamlit run app.py
```
Your browser opens at http://localhost:8501. The **first** start downloads the embedding model (~90 MB) and the install pulls PyTorch (~1–2 GB), so be patient and stay online.

## How to test it

**A. Offline self-test (checks the whole pipeline without internet):**
```bash
python test_pipeline.py
```
You should see `All checks passed.`

**B. Real test in the app:**
1. Upload a text-based PDF (e.g. a paper, manual or article). Sidebar shows ✅ with pages/chunks.
2. Ask something the PDF answers. Expect an answer with `[1]`-style markers and a **📚 Sources** box listing file name and page. Open the PDF at that page to confirm.
3. Ask a follow-up using a pronoun ("What does it say about X?"). It is rewritten using chat history.
4. Ask something unrelated ("Who won the 2010 World Cup?"). Expect: *"I couldn't find the answer…"*.
5. Upload two PDFs and ask a question about each; sources show the right file.
6. Error checks: upload a renamed `.txt` file as `.pdf` (friendly error), clear the API key (warning), use a wrong key (key-rejected message).

## Anti-hallucination design
- Chunks below a similarity threshold (`MIN_RELEVANCE`) are discarded; if none remain, the LLM is **not called** and the app says it can't find the answer.
- The prompt forces answers only from numbered excerpts, with citations and a fixed "not found" reply; temperature is 0.
- Sources shown are the excerpts the model actually cited.

## Troubleshooting
- **`streamlit` not recognised:** activate the virtual environment first (step 4).
- **Embedding model fails to load:** first run needs internet; try again.
- **"No extractable text":** the PDF is scanned images; OCR isn't included.
- **Model not found / decommissioned:** pick another model in the sidebar or set `GROQ_MODEL` in `.env`.
- **Rate limit:** wait a minute or use `llama-3.1-8b-instant`.
- Never commit `.env`; it's already in `.gitignore`.
