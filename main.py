import os
import numpy as np
from google import genai
from google.genai import types

api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    raise ValueError("Please set the GEMINI_API_KEY environment variable.")

client = genai.Client(api_key=api_key)

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-2.5-flash"


def load_and_chunk(filepath: str, chunk_size: int = 350, overlap: int = 50) -> list[str]:
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read().strip()

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []

    for para in paragraphs:
        if len(para) <= chunk_size:
            chunks.append(para)
        else:
            start = 0
            while start < len(para):
                end = start + chunk_size
                chunks.append(para[start:end])
                start += chunk_size - overlap
    return chunks


def get_embedding(text: str, task_type: str) -> np.ndarray:
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    return np.array(response.embeddings[0].values, dtype=np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def retrieve_top_k(query: str, chunks: list[str], chunk_embeddings: list[np.ndarray], k: int = 2, min_score: float = 0.45):
    query_emb = get_embedding(query, task_type="RETRIEVAL_QUERY")
    scored = []
    for idx, emb in enumerate(chunk_embeddings):
        score = cosine_similarity(query_emb, emb)
        if score >= min_score:
            scored.append((score, idx, chunks[idx]))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:k]


def generate_grounded_answer(query: str, retrieved: list[tuple[float, int, str]]) -> str:
    if not retrieved:
        return "Not in the documents."

    context = "\n\n".join(
        [f"[Passage {idx + 1}]: {text}" for _, idx, text in retrieved]
    )

    prompt = f"""You are a strict document-grounded assistant.
Answer the user's question using ONLY the provided passages below.
Rules:
1. Do NOT use any outside knowledge or assumptions.
2. If the answer cannot be found in the passages, respond with exactly: "Not in the documents."
3. Cite the passage number(s) used (e.g., [Passage 1]).

Passages:
{context}

Question: {query}
Answer:"""

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.0),
    )
    return response.text.strip()


def main():
    print("Loading and chunking document...")
    chunks = load_and_chunk("document.txt")
    print(f"Total chunks created: {len(chunks)}")

    print("Generating embeddings...")
    chunk_embeddings = [get_embedding(chunk, task_type="RETRIEVAL_DOCUMENT") for chunk in chunks]
    print("Index ready!\n" + "=" * 50)

    sample_questions = [
        "How much home office setup stipend do employees get?",
        "Can unused sick leaves be carried forward?",
        "What is the maternity leave policy at NovaTech?",
    ]

    for q in sample_questions:
        print(f"\nQuestion: {q}")
        retrieved = retrieve_top_k(q, chunks, chunk_embeddings, k=2)

        print("\n--- Retrieved Passages ---")
        if not retrieved:
            print("No relevant passages met the similarity threshold.")
        else:
            for score, idx, passage in retrieved:
                print(f"[Passage {idx + 1}] (Similarity: {score:.3f}): {passage}\n")

        answer = generate_grounded_answer(q, retrieved)
        print(f"--- Answer ---\n{answer}\n" + "-" * 50)

    while True:
        user_q = input("\nAsk a question about the document (or type 'exit' to quit): ").strip()
        if user_q.lower() in {"exit", "quit"}:
            break
        if not user_q:
            continue

        retrieved = retrieve_top_k(user_q, chunks, chunk_embeddings, k=2)
        print("\n--- Retrieved Passages ---")
        if not retrieved:
            print("No relevant passages met the similarity threshold.")
        else:
            for score, idx, passage in retrieved:
                print(f"[Passage {idx + 1}] (Similarity: {score:.3f}): {passage}\n")

        answer = generate_grounded_answer(user_q, retrieved)
        print(f"--- Answer ---\n{answer}")


if __name__ == "__main__":
    main()
