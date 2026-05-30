# MBA Software Engineering with AI — Challenge 01

RAG pipeline that ingests a PDF into PostgreSQL with pgvector and exposes an interactive chat that answers questions strictly from the ingested document.

## How it works

1. **`src/ingest.py`** — loads a PDF, splits it into chunks, generates embeddings with OpenAI, and stores them in pgvector.
2. **`src/search.py`** — builds a LangChain RAG chain: retrieves the most relevant chunks, injects them into a prompt, and calls the chat model.
3. **`src/chat.py`** — runs an interactive CLI loop on top of that chain.

## Prerequisites

- [Docker](https://www.docker.com/) (PostgreSQL with pgvector)
- Python 3.12+
- OpenAI API key

## Getting started

### 1. Configure environment variables

Copy the example file and fill in the values:

```bash
cp .env.example .env
```

Required variables:

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | Your OpenAI API key |
| `PDF_PATH` | Absolute path to the PDF to ingest (e.g. `/path/to/document.pdf`) |
| `OPENAI_EMBEDDING_MODEL` | Embedding model (default: `text-embedding-3-small`) |
| `DATABASE_URL` | PostgreSQL connection string |
| `PG_VECTOR_COLLECTION_NAME` | pgvector collection name (default: `document_collection`) |

Optional variables:

| Variable | Description |
|----------|-------------|
| `OPENAI_CHAT_MODEL` | Chat model for answers (default: `gpt-4o-mini`) |
| `RETRIEVAL_K` | Number of chunks retrieved per question (default: `10`) |

Use `localhost` in `DATABASE_URL` when running scripts on the host machine. Use `host.docker.internal` only when running **inside** a Docker container.

### 2. Start the database

```bash
docker compose up -d
```

This starts PostgreSQL with the `vector` extension on port `5432`.

### 3. Install Python dependencies

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Ingest the PDF

With the virtual environment active (or using the venv interpreter directly):

```bash
.venv/bin/python src/ingest.py
```

Expected output on success:

```text
Ingested N chunks into collection 'document_collection'
```

### 5. Start the interactive chat

After ingestion completes, run:

```bash
.venv/bin/python src/chat.py
```

You will see:

```text
RAG chat started. Type 'exit' or 'quit' to stop.
```

Type your question and press Enter. The assistant retrieves relevant document chunks and answers based only on that context.

To exit, type `exit` or `quit`.

Example session:

```text
You: What is the revenue of Alfa Agronegócio Indústria?

Assistant: The revenue of Alfa Agronegócio Indústria is R$ 85.675.568,77.

You: What is the capital of France?

Assistant: I do not have the information needed to answer your question.

You: exit
Goodbye!
```

Questions outside the ingested document are answered with:

> I do not have the information needed to answer your question.

## Project structure

```text
src/
  ingest.py   # PDF ingestion and vector storage
  search.py   # RAG chain (retrieval + prompt + LLM)
  chat.py     # Interactive CLI
```

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: No module named 'dotenv'` | Use `.venv/bin/python` or activate the venv before running |
| Connection failure to `host.docker.internal` | Use `localhost` in `DATABASE_URL` when running scripts on the host |
| `PDF not found` | Ensure `PDF_PATH` in `.env` points to an existing file |
| PostgreSQL connection error | Confirm `docker compose up -d` is running and the `postgres_rag` container is healthy |
| Chat fails to start | Check that all required env vars are set and ingestion has been run at least once |
