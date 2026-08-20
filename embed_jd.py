import os
import re
from sentence_transformers import SentenceTransformer

JD_FOLDER = "JD"

chunks = []


def split_into_sections(text):
    pattern = r"\n(?=[A-Z][A-Z &/]+(?:\n|$))"

    sections = re.split(pattern, text)

    return [section.strip() for section in sections if section.strip()]


# -----------------------------
# 1. Load and chunk JD files
# -----------------------------

for filename in os.listdir(JD_FOLDER):

    if filename.endswith(".txt"):

        file_path = os.path.join(JD_FOLDER, filename)

        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()

        sections = split_into_sections(text)

        for section in sections:

            chunks.append({
                "filename": filename,
                "text": section
            })


print("Total chunks:", len(chunks))


# -----------------------------
# 2. Load embedding model
# -----------------------------

print("\nLoading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding model loaded successfully!")


# -----------------------------
# 3. Create embeddings
# -----------------------------

texts = [chunk["text"] for chunk in chunks]

embeddings = model.encode(
    texts,
    show_progress_bar=True
)


# -----------------------------
# 4. Display results
# -----------------------------

print("\nEmbedding completed!")

print("Number of embeddings:", len(embeddings))

print("Embedding dimension:", embeddings.shape[1])


print("\nFirst chunk:")
print(chunks[0]["text"])

print("\nFirst embedding:")
print(embeddings[0])