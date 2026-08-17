# Use this sample document for all experiments today
# Replace with your own text later
DOCUMENT = """
Machine learning is a subset of artificial intelligence that enables
systems to learn from data without being explicitly programmed.
Instead of following hardcoded rules, ML models identify patterns
in training data and use those patterns to make predictions.

Supervised learning is the most common type of machine learning.
In supervised learning, models are trained on labeled data — examples
where the correct answer is already known. The model learns to map
inputs to outputs by minimizing the difference between its predictions
and the known correct answers.

Unsupervised learning works with unlabeled data. Instead of predicting
a specific output, the model finds hidden structure in the input data.
Clustering algorithms are a common example — they group similar data
points together without being told in advance what the groups are.

Neural networks are computing systems loosely inspired by biological
brains. They consist of layers of interconnected nodes that transform
input data through a series of mathematical operations. Deep learning
refers to neural networks with many layers, which can learn increasingly
abstract representations of data.

The training process involves feeding data through the network,
computing how wrong the predictions are using a loss function,
and adjusting the network's parameters using an optimization algorithm
called gradient descent. This process repeats thousands of times until
the network's predictions become accurate enough.
"""

# ═════════════════════════════════════════════════════════
# STRATEGY 1: Fixed-Size Character Chunking
# Split every N characters regardless of sentence boundaries
# Simplest approach. Weakness: may cut sentences mid-thought.
# ═════════════════════════════════════════════════════════
def chunk_fixed(text: str, size: int = 300, overlap: int = 30) -> list[str]:
    """
    Split text every 'size' characters.
    'overlap' = how many characters to repeat between consecutive chunks.
    This prevents losing context at chunk boundaries.
    """
    chunks = []
    start = 0
    text = text.strip()
    while start < len(text):
        end = min(start + size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap  # step back by overlap amount
        if start >= len(text) - overlap:
            break
    return chunks

# ═════════════════════════════════════════════════════════
# STRATEGY 2: Sentence-Aware Chunking
# Group N sentences together. Respects sentence boundaries.
# Better than fixed-size. Weakness: chunks have uneven lengths.
# ═════════════════════════════════════════════════════════
def chunk_sentences(text: str, sentences_per_chunk: int = 3) -> list[str]:
    """
    Split at sentence boundaries, grouping N sentences per chunk.
    Much better than character splitting for preserving meaning.
    """
    # Split on '. ' — imperfect but good enough for learning
    sentences = [s.strip() for s in text.split('.') if s.strip() and len(s.strip()) > 20]
    chunks = []
    for i in range(0, len(sentences), sentences_per_chunk):
        group = sentences[i : i + sentences_per_chunk]
        chunk = '. '.join(group) + '.'
        if chunk.strip():
            chunks.append(chunk)
    return chunks

# ═════════════════════════════════════════════════════════
# STRATEGY 3: Paragraph (Structural) Chunking
# Split at double newlines — paragraph boundaries.
# Best for well-structured documents. Each chunk = one complete idea.
# ═════════════════════════════════════════════════════════
def chunk_paragraphs(text: str) -> list[str]:
    """
    Split at paragraph breaks (double newlines).
    Assumes each paragraph is a coherent, complete thought.
    Works extremely well for documentation, articles, and textbooks.
    """
    paragraphs = text.split('\n\n')
    return [p.strip() for p in paragraphs if p.strip() and len(p.strip()) > 30]

# ═════════════════════════════════════════════════════════
# COMPARE ALL THREE STRATEGIES
# ═════════════════════════════════════════════════════════
fixed      = chunk_fixed(DOCUMENT)
sentences  = chunk_sentences(DOCUMENT)
paragraphs = chunk_paragraphs(DOCUMENT)

for name, chunks in [
    ("Fixed-Size (300 chars)", fixed),
    ("Sentence-Aware (3 per chunk)", sentences),
    ("Paragraph Boundaries", paragraphs),
]:
    print(f"\n{'='*55}")
    print(f"Strategy: {name}")
    print(f"Number of chunks: {len(chunks)}")
    print(f"Avg chunk length: {sum(len(c) for c in chunks)//len(chunks)} chars")
    print(f"\nFirst chunk preview:")
    print(f"'{chunks[0][:200]}...'")
    print(f"\nLast chunk preview:")
    print(f"'{chunks[-1][:200]}...'")

# KEY QUESTION TO ANSWER AFTER RUNNING THIS:
# Strategy 1: Does the first chunk end mid-sentence? (It likely does)
# Strategy 3: Does each chunk represent one complete topic? (It should)
# Which strategy would you pick for a technical documentation corpus?