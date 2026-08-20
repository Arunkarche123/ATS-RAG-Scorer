import os

# Path to JD folder
JD_FOLDER = "JD"

# Store all documents
documents = []

# Read every .txt file
for filename in os.listdir(JD_FOLDER):

    if filename.endswith(".txt"):

        file_path = os.path.join(JD_FOLDER, filename)

        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()

        documents.append({
            "filename": filename,
            "text": text
        })

# Display results
print("Total JD files loaded:", len(documents))

for document in documents:
    print("\n" + "=" * 60)
    print("FILE:", document["filename"])
    print("=" * 60)
    print(document["text"][:500])