import numpy as np
from sentence_transformers import SentenceTransformer

# ═════════════════════════════════════════════════════════
# YOUR KNOWLEDGE BASE
# In a real system: loaded from files, a database, or an API.
# Today: defined directly as a list of dicts.
# Each dict has: 'source' (citation) and 'text' (the content)
# ═════════════════════════════════════════════════════════
KNOWLEDGE_BASE = [
    {
        "source": "Python Docs — asyncio.gather()",
        "text": """asyncio.gather() runs multiple coroutines concurrently.
        If any coroutine raises an exception, it propagates to the
        gather() call by default. Use return_exceptions=True to
        collect exceptions as results instead of propagating them.
        This is the standard pattern for running parallel async tasks."""
    },
    {
        "source": "Python Docs — Exception Handling in Coroutines",
        "text": """Exception handling in async functions works the same way
        as in regular functions. Use try/except blocks inside async
        def functions. Exceptions propagate through await expressions.
        Always handle exceptions in long-running coroutines to prevent
        silent failures in your async application."""
    },
    {
        "source": "Python Docs — asyncio Event Loop",
        "text": """The event loop is the core of asyncio. It runs coroutines,
        handles I/O events, and manages callbacks. Use asyncio.run()
        to run the top-level entry point. Never call loop.run_forever()
        from within a running event loop — this causes a RuntimeError."""
    },
    {
        "source": "Machine Learning Guide — Neural Networks",
        "text": """Neural networks consist of layers of interconnected nodes.
        During training, the network adjusts its weights using gradient
        descent to minimize a loss function. Deep learning refers to
        networks with many hidden layers, enabling them to learn
        complex hierarchical representations of data."""
    },
    {
        "source": "Machine Learning Guide — Supervised Learning",
        "text": """Supervised learning trains models on labeled data.
        The model learns to predict outputs from inputs by minimizing
        prediction error. Common algorithms include linear regression,
        decision trees, and support vector machines. The key requirement
        is a labeled training dataset where correct answers are known."""
    },
    {
        "source": "DevOps Guide — Docker Containers",
        "text": """Docker containers package applications with all dependencies.
        A Dockerfile defines the environment: base image, dependencies,
        application code, and startup command. Use docker build to
        create an image and docker run to start a container.
        Containers ensure consistent behavior across different environments."""
    },
]

# ═════════════════════════════════════════════════════════
# PHASE 1: INDEXING
# This runs once. In production, you'd save vectors to disk
# and reload them instead of recomputing every time.
# ═════════════════════════════════════════════════════════

print("▶ Phase 1: Indexing...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Extract just the text strings for batch embedding
texts = [doc["text"] for doc in KNOWLEDGE_BASE]

# Embed all documents at once — batch processing is faster
# Result shape: (6, 384) — 6 documents × 384 dimensions
doc_vectors = model.encode(texts, show_progress_bar=False)

print(f"  ✓ Embedded {len(KNOWLEDGE_BASE)} documents")
print(f"  ✓ Vector matrix shape: {doc_vectors.shape}")
print(f"  ✓ Indexing complete\n")

# ═════════════════════════════════════════════════════════
# PHASE 2: QUERYING
# This runs every time a user asks a question.
# ═════════════════════════════════════════════════════════

def retrieve(query: str, top_k: int = 2) -> list[dict]:
    """
    Find the top_k most relevant documents for a given query.

    Steps:
    1. Embed the query using the same model used for documents
       (CRITICAL: always use the same model for both)
    2. Compute cosine similarity between query vector and all doc vectors
    3. Return the top_k highest scoring documents
    """
    # Step 1: embed the query
    query_vector = model.encode([query])[0]

    # Step 2: compute cosine similarity — all documents at once (efficient)
    # np.dot(doc_vectors, query_vector) = dot product of each doc with query
    # np.linalg.norm(...) = magnitude of each vector
    doc_norms   = np.linalg.norm(doc_vectors, axis=1)
    query_norm  = np.linalg.norm(query_vector)
    similarities = np.dot(doc_vectors, query_vector) / (doc_norms * query_norm)

    # Step 3: get indices sorted by similarity, highest first
    # argsort() returns indices that would sort the array ascending
    # [::-1] reverses it → descending (highest similarity first)
    # [:top_k] takes only the top_k results
    top_indices = np.argsort(similarities)[::-1][:top_k]

    return [
        {
            "source": KNOWLEDGE_BASE[i]["source"],
            "text":   KNOWLEDGE_BASE[i]["text"],
            "score":  float(similarities[i]),
        }
        for i in top_indices
    ]


def rag_pipeline(query: str) -> None:
    """
    The complete RAG pipeline. Given a user query:
    1. Retrieve the most relevant documents
    2. Build a prompt that includes those documents
    3. (Print the prompt — in real life you'd call an LLM here)
    """
    print(f"\n{'═'*60}")
    print(f"QUERY: {query}")
    print(f"{'─'*60}")

    # Step 1: retrieve
    results = retrieve(query, top_k=2)

    print("RETRIEVED DOCUMENTS:")
    for i, r in enumerate(results, 1):
        relevance = "HIGH" if r["score"] > 0.65 else "MEDIUM" if r["score"] > 0.45 else "LOW"
        print(f"  [{i}] score={r['score']:.4f} ({relevance}) — {r['source']}")

    # Step 2: build the prompt
    # This is exactly what gets sent to the LLM
    context_text = "\n\n---\n\n".join([
        f"[SOURCE: {r['source']}]\n{r['text']}"
        for r in results
    ])

    prompt = f"""You are a helpful technical assistant.
Answer the question using ONLY the information in the passages below.
If the passages don't contain the answer, say "I don't have that information."
Always cite which source your answer comes from.

PASSAGES:
{context_text}

QUESTION: {query}

ANSWER:"""

    print("\nPROMPT SENT TO LLM:")
    print("-" * 50)
    print(prompt)


# ═════════════════════════════════════════════════════════
# TEST YOUR RAG SYSTEM
# ═════════════════════════════════════════════════════════

print("▶ Phase 2: Querying\n")

# Query 1: Should retrieve async/Python documents
rag_pipeline("How do I handle exceptions in async Python code?")

# Query 2: Should retrieve machine learning documents
rag_pipeline("What is the training process for neural networks?")

# Query 3: Out-of-scope — should get low scores
rag_pipeline("What is the best way to cook pasta?")

# After running, ask yourself:
# 1. Did the right documents get retrieved for each query?
# 2. For the pasta question — what scores did you get?
#    Low scores = correct behavior. The system knows it doesn't know.
# 3. What would a well-prompted LLM say given the pasta context chunks?