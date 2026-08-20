import os
import re

JD_FOLDER = "JD"

chunks = []


def split_into_sections(text):
    """
    Split JD text whenever a new section heading appears.
    """

    pattern = r"\n(?=[A-Z][A-Z &/]+(?:\n|$))"

    sections = re.split(pattern, text)

    return [section.strip() for section in sections if section.strip()]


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


for i, chunk in enumerate(chunks):

    print("\n" + "=" * 70)
    print("Chunk:", i + 1)
    print("Source:", chunk["filename"])
    print("=" * 70)
    print(chunk["text"])