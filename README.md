# SmartDoc AI

Ask questions about a PDF and get answers that come **only from the document**, with page numbers. If the
answer is not in the document, the app says so instead of guessing.

Built with Python, Streamlit, retrieval-augmented generation (RAG), a vector store and the Claude API.

## What it does

| Tab | What you get |
|---|---|
| Ask | Questions answered from the document, each with source pages and the passages used |
| Summary | A brief or detailed summary (long documents are summarised in parts, then combined) |
| Key information | Dates, money amounts, percentages and e-mail addresses with their pages (no API key needed); optionally people, organisations and places |
| Study notes | Headings, bullets, key terms and self-test questions, downloadable as Markdown |

Every uploaded document, its questions and its generated summaries and notes are kept in a local history
(SQLite), so you can reopen them later.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your-key      # or paste the key in the app's sidebar
streamlit run app.py
```

Run the tests with `python -m pytest -q -W error` (no API key or network needed).

Settings are in `config.py`. The model defaults to `claude-sonnet-5-5`; set `SMARTDOC_MODEL` to change it.

## How it works

```
PDF -> pypdf text per page -> chunks (about 1000 characters, 150 overlap, never across a page)
    -> TF-IDF vectors -> in-memory cosine-similarity store -> top 5 passages above a relevance threshold
    -> Claude, told to use only the numbered passages -> answer with [n] citations -> citations checked
```

How answers are kept grounded (enforced in code and covered by tests, not only requested in a prompt):

1. If no passage is relevant enough, the model is **not called** and the answer is "not found".
2. The model must reply `NOT_FOUND` when the passages lack the answer; that becomes "not found".
3. Citations `[n]` are checked against the passages actually sent. A missing or invalid citation shows a warning.
4. Names the model extracts are kept only if they appear word for word in the document.
5. The document text is treated as data: the prompt tells the model to ignore instructions inside it.

Code layout: `core/pdf_loader.py`, `chunking.py`, `embeddings.py`, `vector_store.py`, `rag.py`, `llm.py`,
`history.py`, `service.py`; the interface is `app.py`.

## Privacy

* The API key is used only for the current browser session and is never written to disk or logged.
* When you use AI features, the relevant document text is sent to Anthropic's API.
* **Login:** the first time the app opens it asks you to create a password and shows a one-time recovery code.
  After that it asks for the password at the start of every session. "Forgot password?" resets it with the
  recovery code (a new code is issued). Only salted scrypt hashes are stored (`data/auth.db`); five wrong
  guesses lock the app for a minute. There is no e-mail reset. Turn the login off with `SMARTDOC_LOGIN=0` or
  `REQUIRE_LOGIN = False` in `config.py`. If you lose both the password and the code, delete `data/auth.db`.
  **On a public host this is only a speed bump:** the first visitor after the app starts creates the password,
  and a restart wipes it. It therefore never unlocks the owner's API key; only the secret below does.
* Optional access password for deployments: set `SMARTDOC_PASSWORD` and the app shows only a password box until it is entered.
  On a public host, the host owner's `ANTHROPIC_API_KEY` is used only after that password is entered (so
  only people you give the password to spend your credits). Without the password setting, visitors paste
  their own key. On Streamlit Community Cloud set both in the app's **Settings > Secrets**:
  `ANTHROPIC_API_KEY = "sk-ant-..."` and `SMARTDOC_PASSWORD = "your-password"`.
  This is a single shared password with a one-second delay per wrong guess, not user accounts.
* Documents are stored in `data/smartdoc.db` on your machine (unencrypted, git-ignored). On a public
  `*.streamlit.app` host, each visitor's documents stay in memory for their session only, and the host
  owner's `ANTHROPIC_API_KEY` is **not** used for visitors unless an access password is set and entered; otherwise they paste their own.

## Status and limitations (read before you rely on it)

* **Tested:** PDF loading, chunking, retrieval, grounding rules, summaries, notes, key-information
  extraction, history storage and every page of the interface (109 automated tests), plus a real server start
  and browser screenshots of the no-key flow.
* **Not tested against the real Claude API.** The build environment had no API key or access to it. The model
  client is tested with stand-in objects, including every error type. Try one real question before demoing.
* **Retrieval matches words, not meaning.** The default TF-IDF search will miss a question that shares no words
  with the answer ("how much did it earn?" versus "net profit"). `SentenceTransformerEmbedder` in
  `core/embeddings.py` plugs in dense embeddings (`pip install sentence-transformers`), but it has **never been
  run with a real model** here (model downloads were blocked); only its wrapper logic is tested.
* The relevance threshold (`MIN_RELEVANCE = 0.08`) was set by inspection on a small test document, not tuned on
  a benchmark. Expect to adjust it for your documents.
* Scanned PDFs (images of text) are refused; there is no OCR. Tables and multi-column layouts may extract in a
  jumbled order.
* Questions are answered one at a time; the model does not see earlier questions.
* Date, amount and percentage patterns cover common English formats, not every format.
* An answer can still be wrong or incomplete even when it cites a passage. Check important answers.
