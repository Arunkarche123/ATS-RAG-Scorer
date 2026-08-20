import faiss
import pickle
from sentence_transformers import SentenceTransformer


# --------------------------------
# 1. Load embedding model
# --------------------------------

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding model loaded!")


# --------------------------------
# 2. Load FAISS database
# --------------------------------

index = faiss.read_index(
    "vector_db/jd_index.faiss"
)


# --------------------------------
# 3. Load original chunks
# --------------------------------

with open(
    "vector_db/jd_chunks.pkl",
    "rb"
) as file:

    chunks = pickle.load(file)


print("Vector database loaded!")

print(
    "Total vectors:",
    index.ntotal
)


# --------------------------------
# 4. User question
# --------------------------------

query = input(
    "\nEnter your question: "
)


# --------------------------------
# 5. Convert question to embedding
# --------------------------------

query_embedding = model.encode(
    [query]
)


# --------------------------------
# 6. Search FAISS
# --------------------------------

k = 3

distances, indices = index.search(
    query_embedding,
    k
)


# --------------------------------
# 7. Display results
# --------------------------------

print("\n" + "=" * 70)

print("SEARCH RESULTS")

print("=" * 70)


for i, index_number in enumerate(indices[0]):

    print("\nResult:", i + 1)

    print(
        "Distance:",
        distances[0][i]
    )

    print(
        "Source:",
        chunks[index_number]["filename"]
    )

    print("\nText:")

    print(
        chunks[index_number]["text"]
    )

    print("-" * 70)