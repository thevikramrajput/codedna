# CodeDNA

AI-powered codebase genome analyzer: paste a public GitHub repo URL and get a health
score with graded findings, semantic code search, and a 2D map of the codebase.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app/main.py
```

## Deploy on a free host (Streamlit Community Cloud)

1. Push this repo to GitHub (public).
2. On [share.streamlit.io](https://share.streamlit.io) sign in with GitHub and authorize
   the Streamlit app for this repository.
3. **New app** → repository `thevikramrajput/codedna`, branch `main`,
   main file path `app/main.py` → **Deploy**.

No secrets, no database and no paid tier are needed.

## How it runs

| Stage | What happens |
| --- | --- |
| Fetch | The repo is downloaded as a tarball from codeload (no git binary needed) into a temp dir |
| Parse | Python (AST) and JS/Java (regex) parsers extract functions, classes and modules |
| Embed | `fastembed` ONNX model `BAAI/bge-small-en-v1.5` → 384-dimension vectors, no PyTorch |
| Index | In-process vector store (`core/local_backend.py`): dense cosine + TF-IDF hybrid, plus the curated anti-pattern library |
| Health | Anti-pattern similarity + complexity, documentation, length and parameter heuristics → score and grade |
| Genome | t-SNE projection of the code vectors |

Analysis is capped (`config.MAX_ANALYSIS_UNITS`, default 300 units) so a free 1–2 core
instance answers in about 20–40 seconds. Raise it with an environment variable if you
deploy on bigger hardware.

### Optional: Endee backend

The original Endee vector-database path is still here. Run `docker compose up -d` to
start Endee, install `requirements-full.txt`, and set `VECTOR_BACKEND=endee`
(plus `ENDEE_HOST` / `ENDEE_PORT`). Without those, everything runs in-process.

### Optional: sentence-transformers

`EMBEDDING_BACKEND=sentence-transformers` uses `config.EMBEDDING_MODEL` via PyTorch
(also in `requirements-full.txt`). The default `fastembed` backend is much lighter.

## Headless check

```bash
python scripts/smoke_test.py https://github.com/pallets/flask
```
