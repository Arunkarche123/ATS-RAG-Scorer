import os
import re
import pickle

import fitz
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import ollama


# ============================================================
# CONFIGURATION
# ============================================================

RESUME_FOLDER = "Resume"

VECTOR_DB_PATH = "vector_db/jd_index.faiss"
CHUNKS_PATH = "vector_db/jd_chunks.pkl"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "qwen2.5:3b"

TOP_K = 3


# ============================================================
# AVAILABLE JOB ROLES
# ============================================================

ROLES = [
    "data_analyst",
    "data_scientist",
    "data_engineer",
    "ml_engineer",
    "business_analyst",
    "ai_engineer",
    "software_developer",
    "quality_testing"
]


# ============================================================
# FUNCTION 1: LOAD RESUME
# ============================================================

def load_resume():

    pdf_files = [
        file
        for file in os.listdir(RESUME_FOLDER)
        if file.lower().endswith(".pdf")
    ]

    if not pdf_files:

        print("ERROR: No PDF resume found inside Resume folder.")
        exit()

    resume_path = os.path.join(
        RESUME_FOLDER,
        pdf_files[0]
    )

    print("\nResume:", pdf_files[0])

    document = fitz.open(resume_path)

    resume_text = ""

    for page in document:

        resume_text += page.get_text()

    document.close()

    return resume_text


# ============================================================
# FUNCTION 2: LOAD JD
# ============================================================

def load_jd(role):

    jd_path = os.path.join(
        "JD",
        role + ".txt"
    )

    if not os.path.exists(jd_path):

        print(
            f"ERROR: JD file not found: {jd_path}"
        )

        exit()

    with open(
        jd_path,
        "r",
        encoding="utf-8"
    ) as file:

        jd_text = file.read()

    return jd_text


# ============================================================
# FUNCTION 3: EXTRACT SKILLS FROM JD
# ============================================================

def extract_skills(jd_text):

    # --------------------------------------------------------
    # Required Skills
    # --------------------------------------------------------

    required_match = re.search(
        r"REQUIRED TECHNICAL SKILLS(.*?)(?=PREFERRED TECHNICAL SKILLS)",
        jd_text,
        re.DOTALL
    )

    if required_match:

        required_text = required_match.group(1)

    else:

        required_text = ""


    required_skills = []

    for line in required_text.splitlines():

        line = line.strip()

        if line.startswith("-"):

            skill = line.replace(
                "-",
                "",
                1
            ).strip()

            if skill:

                required_skills.append(skill)


    # --------------------------------------------------------
    # Preferred Skills
    # --------------------------------------------------------

    preferred_match = re.search(
        r"PREFERRED TECHNICAL SKILLS(.*?)(?=PROGRAMMING LANGUAGES)",
        jd_text,
        re.DOTALL
    )

    if preferred_match:

        preferred_text = preferred_match.group(1)

    else:

        preferred_text = ""


    preferred_skills = []

    for line in preferred_text.splitlines():

        line = line.strip()

        if line.startswith("-"):

            skill = line.replace(
                "-",
                "",
                1
            ).strip()

            if skill:

                preferred_skills.append(skill)


    return required_skills, preferred_skills


# ============================================================
# FUNCTION 4: COMPARE RESUME WITH JD
# ============================================================

def compare_skills(
    resume_text,
    required_skills,
    preferred_skills
):

    resume_lower = resume_text.lower()


    # --------------------------------------------------------
    # Required Skills
    # --------------------------------------------------------

    matched_required = []
    missing_required = []

    for skill in required_skills:

        if skill.lower() in resume_lower:

            matched_required.append(skill)

        else:

            missing_required.append(skill)


    # --------------------------------------------------------
    # Preferred Skills
    # --------------------------------------------------------

    matched_preferred = []
    missing_preferred = []

    for skill in preferred_skills:

        if skill.lower() in resume_lower:

            matched_preferred.append(skill)

        else:

            missing_preferred.append(skill)


    # --------------------------------------------------------
    # Required Score
    # --------------------------------------------------------

    if required_skills:

        required_score = (
            len(matched_required)
            / len(required_skills)
        ) * 100

    else:

        required_score = 0


    # --------------------------------------------------------
    # Preferred Score
    # --------------------------------------------------------

    if preferred_skills:

        preferred_score = (
            len(matched_preferred)
            / len(preferred_skills)
        ) * 100

    else:

        preferred_score = 0


    return (
        required_score,
        preferred_score,
        matched_required,
        missing_required,
        matched_preferred,
        missing_preferred
    )


# ============================================================
# FUNCTION 5: LOAD VECTOR DATABASE
# ============================================================

def load_vector_database():

    index = faiss.read_index(
        VECTOR_DB_PATH
    )


    with open(
        CHUNKS_PATH,
        "rb"
    ) as file:

        chunks = pickle.load(file)


    return index, chunks


# ============================================================
# FUNCTION 6: RETRIEVE RELEVANT JD KNOWLEDGE
# ============================================================

def retrieve_context(
    resume_text,
    selected_role,
    embedding_model,
    index,
    chunks
):

    query = f"""
    Job Role: {selected_role}

    Resume:
    {resume_text}

    Find the most relevant job requirements,
    required skills, preferred skills,
    responsibilities, qualifications,
    and keywords for evaluating this resume.
    """


    # Convert query into embedding

    query_embedding = embedding_model.encode(
        [query]
    )


    # Search FAISS

    distances, indices = index.search(
        query_embedding,
        TOP_K
    )


    # Retrieve chunks

    retrieved_chunks = []

    for index_number in indices[0]:

        chunk = chunks[index_number]

        retrieved_chunks.append(
            f"Source: {chunk['filename']}\n"
            f"{chunk['text']}"
        )


    context = "\n\n".join(
        retrieved_chunks
    )


    # Calculate average distance

    average_distance = np.mean(
        distances[0]
    )


    return context, average_distance


# ============================================================
# FUNCTION 7: CALCULATE SEMANTIC SCORE
# ============================================================

def calculate_semantic_score(
    average_distance
):

    # Convert distance into a simple similarity score.

    semantic_score = (
        1 / (1 + average_distance)
    ) * 100


    # Keep score between 0 and 100

    semantic_score = max(
        0,
        min(
            semantic_score,
            100
        )
    )


    return semantic_score


# ============================================================
# FUNCTION 8: CALCULATE FINAL ATS SCORE
# ============================================================

def calculate_final_score(
    required_score,
    preferred_score,
    semantic_score
):

    final_score = (

        required_score * 0.50

        +

        preferred_score * 0.20

        +

        semantic_score * 0.30
    )


    return final_score


# ============================================================
# FUNCTION 9: ASK QWEN
# ============================================================

def ask_qwen(
    selected_role,
    resume_text,
    context,
    final_score,
    required_score,
    preferred_score,
    semantic_score,
    matched_required,
    missing_required,
    matched_preferred,
    missing_preferred
):

    prompt = f"""
You are an ATS resume analysis assistant.

Your job is to explain the ATS analysis clearly
and honestly.

Do NOT invent experience, skills, projects,
certifications, education, or achievements.

Do NOT change the ATS score.

The ATS score has already been calculated
by the Python program.

==================================================
SELECTED JOB ROLE
==================================================

{selected_role}


==================================================
ATS SCORE
==================================================

Final ATS Score:
{final_score:.2f} / 100

Required Skill Match:
{required_score:.2f}%

Preferred Skill Match:
{preferred_score:.2f}%

Semantic Match:
{semantic_score:.2f}%


==================================================
MATCHED REQUIRED SKILLS
==================================================

{matched_required}


==================================================
MISSING REQUIRED SKILLS
==================================================

{missing_required}


==================================================
MATCHED PREFERRED SKILLS
==================================================

{matched_preferred}


==================================================
MISSING PREFERRED SKILLS
==================================================

{missing_preferred}


==================================================
RESUME
==================================================

{resume_text}


==================================================
RETRIEVED JOB KNOWLEDGE
==================================================

{context}


==================================================
TASK
==================================================

Provide a simple ATS analysis with these sections:

1. Resume Strengths
2. Missing or Weak Skills
3. Relevant Experience
4. Three Improvement Suggestions

Keep the explanation concise and useful.

Do not change the calculated ATS score.

Do not invent information that is not present
in the resume or retrieved job knowledge.
"""


    response = ollama.chat(

        model=LLM_MODEL,

        messages=[

            {
                "role": "user",
                "content": prompt
            }

        ]
    )


    return response["message"]["content"]


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("\n")
    print("=" * 70)
    print("                 ATS SCORER - RAG")
    print("=" * 70)


    # --------------------------------------------------------
    # Load Embedding Model
    # --------------------------------------------------------

    print("\nLoading embedding model...")

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    print("Embedding model loaded.")


    # --------------------------------------------------------
    # Load FAISS
    # --------------------------------------------------------

    print("\nLoading FAISS database...")

    index, chunks = load_vector_database()

    print(
        "FAISS loaded successfully."
    )

    print(
        "Total vectors:",
        index.ntotal
    )


    # --------------------------------------------------------
    # Select Role
    # --------------------------------------------------------

    print("\nAvailable Job Roles:")

    for i, role in enumerate(
        ROLES,
        start=1
    ):

        print(
            f"{i}. {role}"
        )


    while True:

        try:

            choice = int(
                input(
                    "\nSelect job role number: "
                )
            )

            if 1 <= choice <= len(ROLES):

                break

            print(
                "Please select a valid number."
            )

        except ValueError:

            print(
                "Please enter a number."
            )


    selected_role = ROLES[
        choice - 1
    ]


    print(
        "\nSelected Role:",
        selected_role
    )


    # --------------------------------------------------------
    # Load JD
    # --------------------------------------------------------

    jd_text = load_jd(
        selected_role
    )


    # --------------------------------------------------------
    # Extract Skills
    # --------------------------------------------------------

    (
        required_skills,
        preferred_skills
    ) = extract_skills(
        jd_text
    )


    print(
        "\nRequired skills found:",
        len(required_skills)
    )

    print(
        "Preferred skills found:",
        len(preferred_skills)
    )


    # --------------------------------------------------------
    # Load Resume
    # --------------------------------------------------------

    print("\nLoading resume...")

    resume_text = load_resume()

    print(
        "Resume text extracted."
    )

    print(
        "Resume characters:",
        len(resume_text)
    )


    # --------------------------------------------------------
    # Compare Skills
    # --------------------------------------------------------

    print(
        "\nCalculating skill match..."
    )


    (
        required_score,
        preferred_score,
        matched_required,
        missing_required,
        matched_preferred,
        missing_preferred
    ) = compare_skills(

        resume_text,

        required_skills,

        preferred_skills
    )


    # --------------------------------------------------------
    # Retrieve RAG Context
    # --------------------------------------------------------

    print(
        "\nRetrieving relevant JD knowledge..."
    )


    (
        context,
        average_distance
    ) = retrieve_context(

        resume_text,

        selected_role,

        embedding_model,

        index,

        chunks
    )


    print(
        "RAG retrieval completed."
    )


    # --------------------------------------------------------
    # Semantic Score
    # --------------------------------------------------------

    semantic_score = calculate_semantic_score(
        average_distance
    )


    # --------------------------------------------------------
    # Final ATS Score
    # --------------------------------------------------------

    final_score = calculate_final_score(

        required_score,

        preferred_score,

        semantic_score
    )


    # --------------------------------------------------------
    # Display ATS Score
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("                    ATS SCORE")
    print("=" * 70)


    print(
        f"\nRequired Skill Match : "
        f"{required_score:.2f}%"
    )


    print(
        f"Preferred Skill Match: "
        f"{preferred_score:.2f}%"
    )


    print(
        f"Semantic Match       : "
        f"{semantic_score:.2f}%"
    )


    print(
        f"\nFINAL ATS SCORE      : "
        f"{final_score:.2f} / 100"
    )


    # --------------------------------------------------------
    # Display Skills
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("                 SKILL ANALYSIS")
    print("=" * 70)


    print("\nMatched Required Skills:")

    if matched_required:

        for skill in matched_required:

            print(
                "✓",
                skill
            )

    else:

        print(
            "No required skills matched."
        )


    print("\nMissing Required Skills:")

    if missing_required:

        for skill in missing_required:

            print(
                "✗",
                skill
            )

    else:

        print(
            "No required skills missing."
        )


    print("\nMatched Preferred Skills:")

    if matched_preferred:

        for skill in matched_preferred:

            print(
                "✓",
                skill
            )

    else:

        print(
            "No preferred skills matched."
        )


    print("\nMissing Preferred Skills:")

    if missing_preferred:

        for skill in missing_preferred:

            print(
                "✗",
                skill
            )

    else:

        print(
            "No preferred skills missing."
        )


    # --------------------------------------------------------
    # Ask Qwen
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("              QWEN AI ANALYSIS")
    print("=" * 70)

    print(
        "\nGenerating AI analysis..."
    )


    ai_analysis = ask_qwen(

        selected_role,

        resume_text,

        context,

        final_score,

        required_score,

        preferred_score,

        semantic_score,

        matched_required,

        missing_required,

        matched_preferred,

        missing_preferred
    )


    print("\n")
    print(ai_analysis)


    # --------------------------------------------------------
    # Finish
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("                 ANALYSIS COMPLETE")
    print("=" * 70)


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()