import os
import re
import pickle
import faiss
from sentence_transformers import SentenceTransformer


# --------------------------------
# 1. Configuration
# --------------------------------

JD_FOLDER = "JD"
VECTOR_DB_FOLDER = "vector_db"


# Create vector_db folder if it doesn't exist
os.makedirs(VECTOR_DB_FOLDER, exist_ok=True)


# --------------------------------
# 2. Load embedding model
# --------------------------------

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding model loaded!")


# --------------------------------
# 3. Chunking function
# --------------------------------

def split_into_sections(text):

    pattern = r"\n(?=[A-Z][A-Z &/]+(?:\n|$))"

    sections = re.split(pattern, text)

    return [
        section.strip()
        for section in sections
        if section.strip()
    ]


# --------------------------------
# 4. Load and chunk JD files
# --------------------------------

chunks = []


for filename in os.listdir(JD_FOLDER):

    if filename.endswith(".txt"):

        file_path = os.path.join(
            JD_FOLDER,
            filename
        )

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:

            text = file.read()


        sections = split_into_sections(text)


        for section in sections:

            chunks.append({
                "filename": filename,
                "text": section
            })


print("Total chunks:", len(chunks))


# --------------------------------
# 5. Create embeddings
# --------------------------------

texts = [
    chunk["text"]
    for chunk in chunks
]


print("Creating embeddings...")

embeddings = model.encode(
    texts,
    show_progress_bar=True
)


print("Embeddings created!")

print(
    "Embedding shape:",
    embeddings.shape
)


# --------------------------------
# 6. Create FAISS index
# --------------------------------

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)


# Add embeddings to FAISS
index.add(embeddings)


print("FAISS index created!")

print(
    "Vectors stored in FAISS:",
    index.ntotal
)


# --------------------------------
# 7. Save FAISS index
# --------------------------------

faiss.write_index(
    index,
    os.path.join(
        VECTOR_DB_FOLDER,
        "jd_index.faiss"
    )
)


# --------------------------------
# 8. Save chunk information
# --------------------------------

with open(
    os.path.join(
        VECTOR_DB_FOLDER,
        "jd_chunks.pkl"
    ),
    "wb"
) as file:

    pickle.dump(
        chunks,
        file
    )


print("\nVector database saved successfully!")

print("Files created:")

print("vector_db/jd_index.faiss")

print("vector_db/jd_chunks.pkl")