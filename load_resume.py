import fitz
import os


# -----------------------------
# Resume path
# -----------------------------

RESUME_FOLDER = "Resume"


# -----------------------------
# Find PDF file
# -----------------------------

pdf_files = [
    file for file in os.listdir(RESUME_FOLDER)
    if file.lower().endswith(".pdf")
]


if len(pdf_files) == 0:

    print("No PDF resume found.")

    exit()


resume_path = os.path.join(
    RESUME_FOLDER,
    pdf_files[0]
)


print("Resume found:", pdf_files[0])


# -----------------------------
# Open PDF
# -----------------------------

document = fitz.open(resume_path)


resume_text = ""


# -----------------------------
# Extract text
# -----------------------------

for page in document:

    resume_text += page.get_text()


document.close()


# -----------------------------
# Display result
# -----------------------------

print("\n" + "=" * 70)

print("EXTRACTED RESUME TEXT")

print("=" * 70)

print(resume_text)


print("\n" + "=" * 70)

print("Total characters:", len(resume_text))

print("=" * 70)