from sentence_transformers import SentenceTransformer
import numpy as np

# ─────────────────────────────────────────────────────────
# STEP 1: Load the model
# First run: downloads ~22MB to your local cache
# Every run after: loads from cache instantly
# ─────────────────────────────────────────────────────────
model = SentenceTransformer("all-MiniLM-L6-v2")

# CRITICAL: always check this before using any model
print(f"Max token limit: {model.max_seq_length}")
# → Max token limit: 256
# If you feed text longer than 256 tokens, the rest is silently ignored

# ─────────────────────────────────────────────────────────
# STEP 2: Embed a single sentence
# ─────────────────────────────────────────────────────────
sentence = "How do I handle errors in asynchronous Python code?"
vector = model.encode(sentence)

print(f"Type:  {type(vector)}")      # → numpy.ndarray
print(f"Shape: {vector.shape}")      # → (384,) — 384 numbers
print(f"First 8 numbers: {vector[:8].round(4)}")
# → something like: [ 0.0234 -0.1823  0.0891  0.3421 -0.0567  0.1234 -0.2891  0.0123]
# These are your sentence's coordinates in 384-dimensional space

# ─────────────────────────────────────────────────────────
# STEP 3: Embed multiple sentences at once
# Always do this — batch processing is much faster than one-by-one
# ─────────────────────────────────────────────────────────
sentences = [
    "How do I handle errors in asynchronous Python code?",     # query
    "Exception management in async/await coroutines.",          # very similar
    "Try/except blocks work inside async functions.",            # similar
    "The best recipe for homemade chocolate chip cookies.",      # unrelated
    "Machine learning models need large training datasets.",     # different domain
]

vectors = model.encode(sentences)
print(f"\nBatch shape: {vectors.shape}")
# → (5, 384)
# 5 sentences × 384 dimensions = a 5×384 matrix
# Each row is one sentence's vector

# ─────────────────────────────────────────────────────────
# STEP 4: Compute cosine similarity — from scratch
# Build this yourself so you understand the formula
# ─────────────────────────────────────────────────────────
def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """
    Cosine similarity = dot product / (magnitude of v1 × magnitude of v2)
    Returns a value between -1.0 and 1.0
    1.0  = identical meaning
    0.0  = completely unrelated
    -1.0 = opposite meaning (rare in practice)
    """
    dot_product = np.dot(v1, v2)
    magnitude_v1 = np.linalg.norm(v1)
    magnitude_v2 = np.linalg.norm(v2)
    return dot_product / (magnitude_v1 * magnitude_v2)

# ─────────────────────────────────────────────────────────
# STEP 5: Compare every sentence against the query
# ─────────────────────────────────────────────────────────
query_vec = vectors[0]  # "How do I handle errors in async Python?"

print("\n── Similarity to query ──────────────────────────────")
for i, (sent, vec) in enumerate(zip(sentences[1:], vectors[1:]), start=1):
    score = cosine_similarity(query_vec, vec)
    bar = "█" * int(score * 20)
    print(f"[{score:.4f}] {bar}")
    print(f"         {sent[:55]}")
    print()