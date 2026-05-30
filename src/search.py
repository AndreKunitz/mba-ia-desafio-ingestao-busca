import os
import sys

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_postgres import PGVector

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_EMBEDDING_MODEL = (os.getenv("OPENAI_EMBEDDING_MODEL") or "").strip("'\"")
OPENAI_CHAT_MODEL = (os.getenv("OPENAI_CHAT_MODEL") or "gpt-4o-mini").strip("'\"")
DATABASE_URL = os.getenv("DATABASE_URL")
PG_VECTOR_COLLECTION_NAME = os.getenv("PG_VECTOR_COLLECTION_NAME")
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "10"))

PROMPT_TEMPLATE = """
CONTEXT:
{context}

RULES:
- Answer only based on the CONTEXT.
- If the information is not explicitly in the CONTEXT, respond:
  "I do not have the information needed to answer your question."
- Never invent or use external knowledge.
- Never produce opinions or interpretations beyond what is written.

OUT-OF-CONTEXT QUESTION EXAMPLES:
Question: "What is the capital of France?"
Answer: "I do not have the information needed to answer your question."

Question: "How many customers do we have in 2024?"
Answer: "I do not have the information needed to answer your question."

Question: "Do you think this is good or bad?"
Answer: "I do not have the information needed to answer your question."

USER QUESTION:
{question}

ANSWER THE "USER QUESTION"
"""


def _require_env() -> bool:
    missing = [
        name
        for name, value in (
            ("OPENAI_API_KEY", OPENAI_API_KEY),
            ("OPENAI_EMBEDDING_MODEL", OPENAI_EMBEDDING_MODEL),
            ("DATABASE_URL", DATABASE_URL),
            ("PG_VECTOR_COLLECTION_NAME", PG_VECTOR_COLLECTION_NAME),
        )
        if not value
    ]
    if missing:
        print(f"Missing environment variables: {', '.join(missing)}", file=sys.stderr)
        return False
    return True


def _format_docs(docs):
    return "\n\n".join(doc.page_content.strip() for doc in docs)


def search_prompt():
    if not _require_env():
        return None

    store = PGVector(
        embeddings=OpenAIEmbeddings(model=OPENAI_EMBEDDING_MODEL),
        collection_name=PG_VECTOR_COLLECTION_NAME,
        connection=DATABASE_URL,
        use_jsonb=True,
    )

    retriever = store.as_retriever(search_kwargs={"k": RETRIEVAL_K})
    prompt = PromptTemplate.from_template(PROMPT_TEMPLATE)
    llm = ChatOpenAI(model=OPENAI_CHAT_MODEL)

    return (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
