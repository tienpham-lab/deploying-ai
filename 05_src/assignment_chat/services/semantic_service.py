"""
semantic_service.py
-------------------
Service 2: Semantic Query — ChromaDB vector search
Answers climate-related questions using semantic similarity search
over a curated climate knowledge base.
"""

import os
import chromadb
from chromadb.utils import embedding_functions

CHROMA_PATH = os.path.join(os.path.dirname(__file__), "../chroma_db")
COLLECTION_NAME = "climate_knowledge"
N_RESULTS = 3  # number of passages to retrieve


def get_collection(openai_api_key: str):
    """Initialize and return the ChromaDB collection."""
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    openai_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=openai_ef
    )
    return collection


def semantic_search(query: str, openai_api_key: str, n_results: int = N_RESULTS) -> str:
    """
    Search the climate knowledge base for passages semantically similar to the query.
    Returns a formatted string with the retrieved context.
    """
    try:
        collection = get_collection(openai_api_key)
        results = collection.query(
            query_texts=[query],
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )

        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        if not docs:
            return "I couldn't find relevant information in my climate knowledge base for that query."

        # Format retrieved passages
        context_parts = []
        for i, (doc, meta, dist) in enumerate(zip(docs, metas, distances)):
            topic = meta.get("topic", "general").replace("_", " ").title()
            region = meta.get("region", "global").title()
            relevance = round((1 - dist) * 100, 1)  # cosine similarity → %
            context_parts.append(
                f"[Source {i+1} | Topic: {topic} | Region: {region} | Relevance: {relevance}%]\n{doc}"
            )

        context = "\n\n".join(context_parts)
        return context

    except Exception as e:
        return f"Semantic search encountered an error: {str(e)}. Make sure the database has been initialized by running prepare_database.py."


def build_rag_prompt(query: str, context: str) -> str:
    """Build a RAG-style prompt combining retrieved context with the user query."""
    return f"""You are Delta, a climate and environment AI assistant. Answer the following question using ONLY the provided context passages. If the context doesn't fully answer the question, say so clearly and offer to search for more current information.

CONTEXT:
{context}

USER QUESTION: {query}

Answer in a clear, informative, and conversational tone. Cite which source(s) informed your answer (e.g., "According to Source 1..."). If appropriate, connect the information to broader climate implications."""
