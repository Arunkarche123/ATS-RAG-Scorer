import faiss
import pickle
from sentence_transformers import SentenceTransformer
import ollama


# ==========================================
# 1. Load Embedding Model
# ==========================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Embedding model loaded.")


# ==========================================
# 2. Load FAISS Database
# ==========================================

index = faiss.read_index(
    "vector_db/jd_index.faiss"
)


# ==========================================
# 3. Load Original JD Chunks
# ==========================================

with open(
    "vector_db/jd_chunks.pkl",
    "rb"
) as file:

    chunks = pickle.load(file)


print(
    "Total vectors:",
    index.ntotal
)


# ==========================================
# 4. Ask User Question
# ==========================================

query = input(
    "\nAsk a question about the job roles: "
)


# ==========================================
# 5. Convert Question → Embedding
# ==========================================

query_embedding = embedding_model.encode(
    [query]
)


# ==========================================
# 6. Search FAISS
# ==========================================

k = 3

distances, indices = index.search(
    query_embedding,
    k
)


# ==========================================
# 7. Get Retrieved Context
# ==========================================

retrieved_chunks = []

for index_number in indices[0]:

    retrieved_chunks.append(
        chunks[index_number]["text"]
    )


context = "\n\n".join(
    retrieved_chunks
)


# ==========================================
# 8. Create Prompt
# ==========================================

prompt = f"""
You are an assistant for an ATS and job-role
analysis application.

Answer the user's question using ONLY the
provided context.

If the answer cannot be found in the context,
say that the information is not available.

CONTEXT:
{context}

USER QUESTION:
{query}

Give a clear and concise answer.
"""


# ==========================================
# 9. Send Context + Question to Qwen
# ==========================================

print("\nGenerating answer...\n")


response = ollama.chat(
    model="qwen2.5:3b",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ]
)


# ==========================================
# 10. Display Answer
# ==========================================

answer = response["message"]["content"]


print("=" * 70)

print("QWEN ANSWER")

print("=" * 70)

print(answer)

print("=" * 70)