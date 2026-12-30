# ICMR Clinical Knowledge Graph

Turns Indian Council of Medical Research (ICMR) Standard Treatment Workflow PDFs into a Neo4j knowledge graph, and answers clinical questions from that graph with the guideline cited.

> **Not medical advice.** This is a software project, not a certified clinical tool. An LLM extracts the data and writes the answers, so check every dose and threshold against the original guideline.

## How it works

1. **Parse** (`src/parser.py`): each PDF becomes Markdown with Docling, or plain text with PyMuPDF if Docling fails.
2. **Extract**: an LLM fills a fixed schema (`src/schema.py`): condition, symptoms, tests, drug regimens, red flags, referral criteria and workflow steps.
3. **Build** (`src/graph_builder.py`): the result is written to Neo4j as linked nodes, with embeddings on conditions and text chunks.
4. **Answer** (`src/retriever.py`, `src/qa_engine.py`): a question is matched by vector search, the linked facts are collected, and the LLM answers from that context only. If nothing matches, it says so without calling the LLM.

## Requirements

- Python 3.10 or newer
- Docker, for Neo4j (its heap is set to 2 to 4 GB)
- An API key for OpenAI or an OpenAI-compatible service that supports structured outputs
- The ICMR guideline PDFs, which are not included here

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then set LLM_API_KEY
docker compose up -d
```

Put the PDFs in `data/icmr_pdfs/`, then run everything from the repository root:

```bash
python -m scripts.run_ingestion   # read the PDFs and build the graph
python -m scripts.verify_graph    # node counts and three sample questions
uvicorn src.api:app --reload      # API on http://localhost:8000
```

The Neo4j browser is at http://localhost:7474.

## Configuration

Set these in `.env`:

| Variable | Default | Purpose |
|---|---|---|
| `LLM_API_KEY` | none, required | Key for the LLM service |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | Any OpenAI-compatible endpoint |
| `LLM_MODEL` | `gpt-4o-mini` | Model for extraction and answers |
| `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` | local Docker values | Database connection |
| `EMBEDDING_MODEL`, `EMBEDDING_DIM` | `BAAI/bge-base-en-v1.5`, `768` | Must match each other |
| `PDF_DIR` | `./data/icmr_pdfs` | Where the PDFs are read from |

The Neo4j password is also set in `docker-compose.yml`. Change it in both places before using this anywhere but your own machine.

## API

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Health check |
| GET | `/stats` | Node and relationship counts |
| POST | `/ask` | Answers a question |

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the first-line treatment for type 2 diabetes?", "top_k": 3}'
```

## Known limits

- Only the first 28,000 characters of a document go to the structured extraction. Later pages are still searchable as text chunks.
- Dose regimens are linked to the drug, not to the drug and condition together. A drug used for several conditions can return doses that belong to another condition.
- Ingesting the same PDF twice duplicates its red flags, referral criteria, dose regimens and non-drug advice. Clear the database before a full re-run.
- The API has no authentication.

## License

Copyright (c) Swayam Gupta. Source-available and free to use for any purpose. You may change your own copy and send pull requests, but you may not copy the code into another project or use it to build a clone. See [LICENSE](LICENSE) for the full terms.
