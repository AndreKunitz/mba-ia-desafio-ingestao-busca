import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector

load_dotenv()

PDF_PATH = os.getenv("PDF_PATH")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_EMBEDDING_MODEL = (os.getenv("OPENAI_EMBEDDING_MODEL") or "").strip("'\"")
DATABASE_URL = os.getenv("DATABASE_URL")
PG_VECTOR_COLLECTION_NAME = os.getenv("PG_VECTOR_COLLECTION_NAME")


def _require_env() -> None:
    missing = [
        name
        for name, value in (
            ("PDF_PATH", PDF_PATH),
            ("OPENAI_API_KEY", OPENAI_API_KEY),
            ("OPENAI_EMBEDDING_MODEL", OPENAI_EMBEDDING_MODEL),
            ("DATABASE_URL", DATABASE_URL),
            ("PG_VECTOR_COLLECTION_NAME", PG_VECTOR_COLLECTION_NAME),
        )
        if not value
    ]
    if missing:
        sys.exit(f"Missing required environment variables: {', '.join(missing)}")

    pdf = Path(PDF_PATH)
    if not pdf.is_file():
        sys.exit(f"PDF not found: {pdf}")


def ingest_pdf():
    _require_env()

    docs = PyPDFLoader(str(PDF_PATH)).load()

    splits = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150, add_start_index=False).split_documents(docs)
    if not splits:
        sys.exit("No text chunks produced from PDF")

    enriched = [
        Document(
            page_content=d.page_content,
            metadata={k: v for k, v in d.metadata.items() if v not in ("", None)}
        )
        for d in splits
    ]

    ids = [f"doc-{i}" for i in range(len(enriched))]

    embeddings = OpenAIEmbeddings(model=OPENAI_EMBEDDING_MODEL)

    store = PGVector(
        embeddings=embeddings,
        collection_name=PG_VECTOR_COLLECTION_NAME,
        connection=DATABASE_URL,
        use_jsonb=True,
    )

    store.add_documents(documents=enriched, ids=ids)
    print(f"Ingested {len(enriched)} chunks into collection '{PG_VECTOR_COLLECTION_NAME}'")


if __name__ == "__main__":
    ingest_pdf()