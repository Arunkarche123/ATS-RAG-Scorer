# 📄 ATS Resume Scorer using RAG

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![FAISS](https://img.shields.io/badge/Vector%20Search-FAISS-00A67E)](https://github.com/facebookresearch/faiss)
[![Ollama](https://img.shields.io/badge/LLM-Qwen2.5%203B%20via%20Ollama-000000?logo=ollama&logoColor=white)](https://ollama.com/)
[![License](https://img.shields.io/badge/License-MIT-blue)](#license)

An AI-powered **ATS (Applicant Tracking System) Resume Scorer** built with **Retrieval-Augmented Generation (RAG)**, semantic search, FAISS, Sentence Transformers, and a locally running **Qwen2.5 3B** model via Ollama.

Upload a resume, pick a target job role, and the app returns a full ATS-style breakdown:

- 🎯 Overall ATS score
- ✅ Required skill match
- ⭐ Preferred skill match
- 🧠 Semantic (RAG-based) match
- 📌 Matched and missing skills
- 💡 AI-generated resume strengths and improvement suggestions

This project was built as a **beginner-friendly, hands-on RAG project** — a practical way to learn how document loading, chunking, embeddings, vector databases, retrieval, and local LLMs fit together in a real application rather than a tutorial.

---

## Table of Contents

- [Project Overview](#project-overview)
- [RAG Architecture](#rag-architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [Scoring Methodology](#scoring-methodology)
- [Adding a New Job Role](#adding-a-new-job-role)
- [Supported Roles](#supported-roles)
- [Known Limitations](#known-limitations)
- [Roadmap](#roadmap)
- [What This Project Demonstrates](#what-this-project-demonstrates)
- [Contributing](#contributing)
- [License](#license)
- [Author](#author)

---

## Project Overview

Traditional ATS systems mostly rely on plain keyword matching. This project goes a step further by combining **classic ATS-style skill matching** with **RAG and semantic search**, so a resume is judged both on the exact skills it mentions and on how closely its overall content aligns with what the role actually needs.

End-to-end, the system:

1. Reads job-description (JD) documents for each supported role.
2. Splits them into smaller chunks.
3. Converts the chunks into embeddings.
4. Stores the embeddings in a FAISS vector index.
5. Extracts text from an uploaded resume (PDF).
6. Compares resume skills against the JD's required and preferred skills.
7. Retrieves the most relevant JD context for that resume via FAISS.
8. Sends the resume and retrieved context to a local Qwen2.5 3B model.
9. Generates a concise, AI-written resume analysis — without letting the LLM touch the numeric score.

---

## RAG Architecture

```text
                    ATS RAG SCORER
                          │
                          ▼
                  ┌───────────────┐
                  │   JD Files    │
                  │   8 Roles     │
                  └───────┬───────┘
                          │
                          ▼
                    Document Loading
                          │
                          ▼
                       Chunking
                          │
                          ▼
                  Sentence Transformer
                  all-MiniLM-L6-v2
                          │
                          ▼
                    384D Embeddings
                          │
                          ▼
                         FAISS
                  Vector Database
                          │
                          │
        ┌─────────────────┘
        │
        ▼
   User uploads
    Resume PDF
        │
        ▼
   PyMuPDF Extraction
        │
        ▼
    Resume Text
        │
        ├──────────────────────┐
        │                      │
        ▼                      ▼
   Skill Matching         RAG Retrieval
        │                      │
        ▼                      ▼
   ATS Components       Relevant JD Context
        │                      │
        └──────────┬───────────┘
                   ▼
              Qwen2.5 3B
                Ollama
                   │
                   ▼
             AI Analysis
                   │
                   ▼
             Streamlit UI
```

---

## Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| UI | [Streamlit](https://streamlit.io/) | Interactive web app |
| PDF Parsing | [PyMuPDF (fitz)](https://pymupdf.readthedocs.io/) | Extracting text from uploaded resumes |
| Embeddings | [Sentence-Transformers](https://www.sbert.net/) (`all-MiniLM-L6-v2`) | Turning text into 384-dimensional vectors |
| Vector Search | [FAISS](https://github.com/facebookresearch/faiss) | Storing and retrieving JD embeddings |
| LLM | [Qwen2.5 3B](https://ollama.com/library/qwen2.5) via [Ollama](https://ollama.com/) | Local, offline AI resume analysis |
| Language | Python 3.9+ | Core application logic |

---

## Project Structure

> Filenames below reflect the current app; rename to match your repo if it differs, especially the vector-DB build script, which isn't shown here.

```text
ats-resume-scorer/
│
├── app.py                    # Streamlit application (UI + scoring pipeline)
├── build_vector_db.py        # Loads JD files, chunks & embeds them, writes the FAISS index
├── requirements.txt          # Python dependencies
│
├── JD/                        # Job description source files, one per role
│   ├── data_analyst.txt
│   ├── data_scientist.txt
│   ├── data_engineer.txt
│   ├── ml_engineer.txt
│   ├── business_analyst.txt
│   ├── ai_engineer.txt
│   ├── software_developer.txt
│   └── quality_testing.txt
│
└── vector_db/                 # Generated — do not edit by hand
    ├── jd_index.faiss         # FAISS vector index
    └── jd_chunks.pkl          # Pickled text chunks + metadata
```

---

## Prerequisites

- **Python 3.9+**
- **[Ollama](https://ollama.com/download)** installed and running locally
- The **`qwen2.5:3b`** model pulled in Ollama
- JD text files for each role placed in `JD/`
- A FAISS index already built into `vector_db/` (see [Installation & Setup](#installation--setup))

---

## Installation & Setup

1. **Clone the repository**

   ```bash
   git clone https://github.com/<your-username>/ats-resume-scorer.git
   cd ats-resume-scorer
   ```

2. **Create and activate a virtual environment**

   ```bash
   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   ```

3. **Install Python dependencies**

   ```bash
   pip install streamlit pymupdf faiss-cpu sentence-transformers ollama numpy
   ```

   Or, if you maintain a `requirements.txt`:

   ```bash
   pip install -r requirements.txt
   ```

4. **Pull the local LLM**

   ```bash
   ollama pull qwen2.5:3b
   ```

5. **Build the FAISS vector index**

   Run your ingestion script once to chunk the JD files and generate `vector_db/jd_index.faiss` and `vector_db/jd_chunks.pkl`:

   ```bash
   python build_vector_db.py
   ```

6. **Start Ollama** (if it isn't already running)

   ```bash
   ollama serve
   ```

7. **Launch the app**

   ```bash
   streamlit run app.py
   ```

The app will open automatically at `http://localhost:8501`.

---

## Usage

1. Open the app and pick your **target job role** from the sidebar.
2. **Upload your resume** as a PDF.
3. Click **Analyze Resume**.
4. Review:
   - The overall **ATS score** and its tier (e.g. Excellent / Good / Fair / Needs Work)
   - The **Required / Preferred / Semantic** score breakdown
   - **Matched** vs **missing** skills, grouped by required and preferred
   - The **AI-generated analysis** — strengths, gaps, relevant experience, and three improvement suggestions
   - The **retrieved RAG context** used to generate that analysis (in the expandable panel)

---

## Scoring Methodology

The final ATS score is a weighted blend of three components, calculated entirely in Python — the LLM is explicitly instructed not to alter it:

| Component | Weight | How it's calculated |
|---|---|---|
| Required Skill Match | 50% | `% of REQUIRED skills found in the resume text` |
| Preferred Skill Match | 20% | `% of PREFERRED skills found in the resume text` |
| Semantic Match | 30% | FAISS retrieval distance converted to a 0–100 similarity score |

```text
final_score = (required_score * 0.50) + (preferred_score * 0.20) + (semantic_score * 0.30)
```

Skill matching is a case-insensitive substring check against the extracted resume text, and semantic similarity comes from the average distance of the top-`k` FAISS matches for a query built from the resume text and selected role.

---

## Adding a New Job Role

The skill extractor expects each JD file in `JD/<role_name>.txt` to follow this structure, since skills are parsed with regex between section headers:

```text
REQUIRED TECHNICAL SKILLS
- SQL
- Python
- Power BI

PREFERRED TECHNICAL SKILLS
- Tableau
- Excel

PROGRAMMING LANGUAGES
- Python
- R
```

To add a role:

1. Create `JD/<new_role>.txt` following the format above.
2. Add `"<new_role>"` to the `ROLES` list in `app.py`.
3. Re-run `build_vector_db.py` to re-index the JD files.

---

## Supported Roles

- Data Analyst
- Data Scientist
- Data Engineer
- ML Engineer
- Business Analyst
- AI Engineer
- Software Developer
- Quality / Testing

---

## Known Limitations

- Skill matching is **substring-based**, so it can miss synonyms/abbreviations (e.g. "Power BI" vs "PowerBI") or produce false positives inside unrelated words.
- Requires **Ollama running locally** — there's no hosted/cloud fallback for the AI analysis step.
- The score is a **guideline, not a guarantee** — real ATS platforms use proprietary, undisclosed algorithms.
- Currently supports **PDF resumes only**; scanned/image-based PDFs with no extractable text won't work.
- One resume and one role are analyzed at a time — no batch mode or history yet..

---

## Roadmap

- [ ] Fuzzy / synonym-aware skill matching
- [ ] Support for `.docx` resumes
- [ ] Downloadable PDF analysis report
- [ ] Score history and resume version comparison
- [ ] Support for user-supplied/custom JD files at runtime
- [ ] Optional hosted LLM fallback (for environments without local Ollama)

---

## What This Project Demonstrates

Built as a practical entry point into RAG, this project touches most of the core building blocks:

- Document loading and chunking
- Embedding generation with Sentence-Transformers
- Vector storage and similarity search with FAISS
- Combining structured (rule-based) scoring with unstructured (semantic + LLM) analysis
- Prompting a local LLM to reason over retrieved context without overriding ground-truth numbers
- Building a polished, production-feeling UI on top of an ML/RAG pipeline with Streamlit

---

## Contributing

Contributions, issues, and suggestions are welcome.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes
4. Open a pull request describing what you changed and why

---

## License

This project is licensed under the **MIT License** — update this section if you choose a different license.

---

## Author

**Arun** — Data Analyst / BI Analyst, building practical data & AI projects.

- GitHub: [github.com/Arunkarche123](https://github.com/Arunkarche123)
- LinkedIn: [linkedin.com/in/arunkarche](https://linkedin.com/in/arunkarche)

If this project helped you, consider ⭐ starring the repo!
