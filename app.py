import os
import re
import html
import tempfile
import pickle

import streamlit as st
import fitz
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer
import ollama


# ============================================================
# CONFIGURATION
# ============================================================

VECTOR_DB_PATH = "vector_db/jd_index.faiss"
CHUNKS_PATH = "vector_db/jd_chunks.pkl"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "qwen2.5:3b"

TOP_K = 3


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
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ATS Resume Scorer",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# PREMIUM THEME (CSS) — presentation only, no logic below touches this
# ============================================================

APP_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&display=swap');

:root {
    --bg: #0B0F17;
    --bg-alt: #0E141F;
    --surface: #131A26;
    --surface-alt: #1A2233;
    --border: #232C3D;
    --track: #1F2937;
    --text-primary: #ECEFF4;
    --text-secondary: #8B95A8;
    --text-muted: #5C6478;

    --gold: #D4AF6A;
    --gold-soft: rgba(212, 175, 106, 0.12);
    --emerald: #3DDC97;
    --emerald-soft: rgba(61, 220, 151, 0.12);
    --coral: #E8615C;
    --coral-soft: rgba(232, 97, 92, 0.12);
    --violet: #8B93F8;
    --violet-soft: rgba(139, 147, 248, 0.12);
    --amber: #F5B759;
    --amber-soft: rgba(245, 183, 89, 0.12);
}

/* ---------- base ---------- */
.stApp {
    background: radial-gradient(circle at 15% 0%, #16202F 0%, #0B0F17 55%);
    color: var(--text-primary);
}
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
h1, h2, h3, h4, h5, h6 { font-family: 'Space Grotesk', sans-serif; color: var(--text-primary); }
p, span, label, div { color: var(--text-primary); }

#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
[data-testid="stHeader"] { background: transparent; }

::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 8px; }

/* ---------- hero header ---------- */
.app-header { padding: 6px 0 4px 0; }
.app-badge {
    display: inline-block;
    font-family: 'Inter', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    color: var(--gold);
    background: var(--gold-soft);
    border: 1px solid rgba(212, 175, 106, 0.3);
    padding: 5px 12px;
    border-radius: 999px;
    margin-bottom: 16px;
}
.app-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.5rem;
    font-weight: 700;
    color: var(--text-primary);
    margin: 0 0 10px 0;
    line-height: 1.1;
}
.app-title .accent { color: var(--gold); }
.app-subtitle {
    font-family: 'Inter', sans-serif;
    font-size: 1rem;
    color: var(--text-secondary);
    max-width: 640px;
    margin: 0;
}

/* ---------- steps strip ---------- */
.steps-strip {
    display: flex;
    align-items: center;
    gap: 16px;
    margin: 28px 0 8px 0;
    flex-wrap: wrap;
}
.step { display: flex; align-items: center; gap: 10px; }
.step-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 700;
    color: var(--gold);
    background: var(--gold-soft);
    width: 26px;
    height: 26px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.step-text { font-family: 'Inter', sans-serif; font-size: 0.85rem; color: var(--text-secondary); }
.step-divider { width: 28px; height: 1px; background: var(--border); }

/* ---------- section labels / dividers ---------- */
.section-label {
    font-family: 'Inter', sans-serif;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin: 30px 0 14px 0;
}
.custom-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--border) 20%, var(--border) 80%, transparent);
    margin: 10px 0 2px 0;
}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { background: var(--bg-alt); border-right: 1px solid var(--border); }
.sidebar-title {
    font-family: 'Inter', sans-serif;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin: 6px 0 14px 0;
}
.sidebar-hint {
    font-family: 'Inter', sans-serif;
    font-size: 0.78rem;
    color: var(--text-muted);
    margin-top: 10px;
    line-height: 1.5;
}

/* ---------- upload ---------- */
.upload-label {
    font-family: 'Inter', sans-serif;
    font-size: 0.85rem;
    font-weight: 600;
    color: var(--text-secondary);
    margin: 6px 0 8px 0;
}
[data-testid="stFileUploaderDropzone"] {
    background: var(--surface) !important;
    border: 1.5px dashed var(--border) !important;
    border-radius: 14px !important;
}

/* ---------- cards (targeted via st.container(key=...)) ---------- */
.st-key-score_card, .st-key-matched_card, .st-key-missing_card, .st-key-ai_card {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    padding: 10px 6px !important;
}
.card-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--text-primary);
    margin: 4px 0 16px 4px;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* ---------- gauge ---------- */
.gauge-wrap { display: flex; flex-direction: column; align-items: center; gap: 14px; padding: 18px 0; }
.gauge {
    width: 180px;
    height: 180px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    transition: background 0.6s ease;
}
.gauge-inner {
    width: 140px;
    height: 140px;
    border-radius: 50%;
    background: var(--surface);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    box-shadow: inset 0 0 0 1px var(--border);
}
.gauge-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.3rem;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1;
}
.gauge-max { font-family: 'JetBrains Mono', monospace; font-size: 0.82rem; color: var(--text-secondary); margin-top: 4px; }
.gauge-tier {
    font-family: 'Inter', sans-serif;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 6px 16px;
    border-radius: 999px;
}

/* ---------- stat cards ---------- */
.stat-card { margin: 6px 4px 20px 4px; }
.stat-card:last-child { margin-bottom: 6px; }
.stat-card-head { display: flex; align-items: center; gap: 8px; margin-bottom: 6px; }
.stat-icon { font-size: 1rem; }
.stat-name { font-family: 'Inter', sans-serif; font-size: 0.92rem; color: var(--text-primary); font-weight: 600; flex: 1; }
.stat-percent { font-family: 'JetBrains Mono', monospace; font-size: 0.95rem; font-weight: 700; }
.stat-bar-track { width: 100%; height: 8px; background: var(--track); border-radius: 999px; overflow: hidden; }
.stat-bar-fill { height: 100%; border-radius: 999px; transition: width 0.6s ease; }
.stat-weight { font-family: 'Inter', sans-serif; font-size: 0.72rem; color: var(--text-muted); margin-top: 4px; }

/* ---------- skill pills ---------- */
.pill-subhead {
    font-family: 'Inter', sans-serif;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin: 4px 0 8px 4px;
}
.pill-group { display: flex; flex-wrap: wrap; gap: 8px; margin: 0 0 16px 4px; }
.pill {
    font-family: 'Inter', sans-serif;
    font-size: 0.82rem;
    font-weight: 600;
    padding: 6px 14px;
    border-radius: 999px;
    border: 1px solid transparent;
    white-space: nowrap;
}
.pill-matched { color: var(--emerald); background: var(--emerald-soft); border-color: rgba(61, 220, 151, 0.35); }
.pill-missing { color: var(--coral); background: var(--coral-soft); border-color: rgba(232, 97, 92, 0.35); }
.pill-weak { color: var(--amber); background: var(--amber-soft); border-color: rgba(245, 183, 89, 0.35); }
.pill-empty { color: var(--text-muted); font-size: 0.85rem; font-style: italic; margin: 0 0 16px 4px; }

/* ---------- AI analysis card ---------- */
.st-key-ai_card p, .st-key-ai_card li, .st-key-ai_card strong { color: var(--text-primary); }
.st-key-ai_card { padding: 18px 20px !important; }

/* ---------- RAG context box ---------- */
.rag-box {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    line-height: 1.6;
    color: var(--text-secondary);
    background: var(--bg-alt);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
    white-space: pre-wrap;
    max-height: 420px;
    overflow-y: auto;
}

/* ---------- buttons ---------- */
.stButton > button {
    background: linear-gradient(135deg, var(--gold), #B8935A) !important;
    color: #0B0F17 !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: 0.02em;
    padding: 0.7rem 1.4rem !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.stButton > button:hover { transform: translateY(-1px); box-shadow: 0 8px 24px rgba(212, 175, 106, 0.25); }

/* ---------- selectbox / expander / alerts ---------- */
[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    background: var(--surface) !important;
    border-color: var(--border) !important;
    border-radius: 10px !important;
}
[data-testid="stExpander"] {
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    background: var(--surface) !important;
}
[data-testid="stAlert"] { border-radius: 12px !important; font-family: 'Inter', sans-serif !important; }
[data-testid="stSpinner"] { color: var(--text-secondary) !important; font-family: 'Inter', sans-serif !important; }

/* ---------- footer ---------- */
.app-footer {
    margin-top: 60px;
    padding-top: 20px;
    border-top: 1px solid var(--border);
    text-align: center;
    font-family: 'Inter', sans-serif;
    font-size: 0.78rem;
    color: var(--text-muted);
}

@media (max-width: 900px) {
    .app-title { font-size: 1.9rem; }
    .steps-strip { gap: 10px; }
}
"""

st.markdown("<style>" + APP_CSS + "</style>", unsafe_allow_html=True)


# ============================================================
# LOAD EMBEDDING MODEL
# ============================================================

@st.cache_resource
def load_embedding_model():

    return SentenceTransformer(
        EMBEDDING_MODEL
    )


# ============================================================
# LOAD FAISS
# ============================================================

@st.cache_resource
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
# EXTRACT RESUME TEXT
# ============================================================

def extract_resume_text(uploaded_file):

    pdf_bytes = uploaded_file.read()

    document = fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    resume_text = ""

    for page in document:

        resume_text += page.get_text()

    document.close()

    return resume_text


# ============================================================
# LOAD JD
# ============================================================

def load_jd(role):

    jd_path = os.path.join(
        "JD",
        role + ".txt"
    )

    with open(
        jd_path,
        "r",
        encoding="utf-8"
    ) as file:

        return file.read()


# ============================================================
# EXTRACT SKILLS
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
# COMPARE SKILLS
# ============================================================

def compare_skills(
    resume_text,
    required_skills,
    preferred_skills
):

    resume_lower = resume_text.lower()


    matched_required = []
    missing_required = []

    for skill in required_skills:

        if skill.lower() in resume_lower:

            matched_required.append(skill)

        else:

            missing_required.append(skill)


    matched_preferred = []
    missing_preferred = []

    for skill in preferred_skills:

        if skill.lower() in resume_lower:

            matched_preferred.append(skill)

        else:

            missing_preferred.append(skill)


    if required_skills:

        required_score = (
            len(matched_required)
            / len(required_skills)
        ) * 100

    else:

        required_score = 0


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
# RAG RETRIEVAL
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
    skills, responsibilities, qualifications,
    and keywords for evaluating this resume.
    """


    query_embedding = embedding_model.encode(
        [query]
    )


    distances, indices = index.search(
        query_embedding,
        TOP_K
    )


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


    average_distance = np.mean(
        distances[0]
    )


    return context, average_distance


# ============================================================
# SEMANTIC SCORE
# ============================================================

def calculate_semantic_score(
    average_distance
):

    score = (
        1 / (1 + average_distance)
    ) * 100

    return max(
        0,
        min(
            score,
            100
        )
    )


# ============================================================
# FINAL ATS SCORE
# ============================================================

def calculate_final_score(
    required_score,
    preferred_score,
    semantic_score
):

    return (

        required_score * 0.50

        +

        preferred_score * 0.20

        +

        semantic_score * 0.30

    )


# ============================================================
# QWEN ANALYSIS
# ============================================================

def generate_ai_analysis(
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

Analyze the resume against the selected job role.

Do not invent experience, skills, projects,
certifications, education, or achievements.

Do not change the ATS score.

The ATS score was calculated by Python.

SELECTED JOB ROLE:
{selected_role}

ATS SCORE:
{final_score:.2f} / 100

REQUIRED SKILL MATCH:
{required_score:.2f}%

PREFERRED SKILL MATCH:
{preferred_score:.2f}%

SEMANTIC MATCH:
{semantic_score:.2f}%

MATCHED REQUIRED SKILLS:
{matched_required}

MISSING REQUIRED SKILLS:
{missing_required}

MATCHED PREFERRED SKILLS:
{matched_preferred}

MISSING PREFERRED SKILLS:
{missing_preferred}

RESUME:
{resume_text}

RETRIEVED JOB KNOWLEDGE:
{context}

Provide:

1. Resume Strengths
2. Missing or Weak Skills
3. Relevant Experience
4. Three Improvement Suggestions

Keep the answer concise and useful.

Do not change the ATS score.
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
# PRESENTATION HELPERS (display-only — no scoring logic here)
# ============================================================

def divider():
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)


def get_score_tier(score):
    if score >= 80:
        return "Excellent Match", "var(--emerald)", "var(--emerald-soft)"
    elif score >= 60:
        return "Good Match", "var(--gold)", "var(--gold-soft)"
    elif score >= 40:
        return "Fair Match", "var(--amber)", "var(--amber-soft)"
    else:
        return "Needs Work", "var(--coral)", "var(--coral-soft)"


def render_gauge(final_score):
    tier_label, tier_color, tier_soft = get_score_tier(final_score)
    degrees = max(0, min(final_score, 100)) / 100 * 360

    gauge_html = f"""
    <div class="gauge-wrap">
        <div class="gauge" style="background: conic-gradient({tier_color} {degrees:.1f}deg, var(--track) {degrees:.1f}deg 360deg);">
            <div class="gauge-inner">
                <div class="gauge-value">{final_score:.1f}</div>
                <div class="gauge-max">/ 100</div>
            </div>
        </div>
        <div class="gauge-tier" style="color: {tier_color}; background: {tier_soft};">{tier_label}</div>
    </div>
    """
    st.markdown(gauge_html, unsafe_allow_html=True)


def render_stat_card(icon, label, value, weight_note, color_var):
    pct = max(0, min(value, 100))
    block = f"""
    <div class="stat-card">
        <div class="stat-card-head">
            <span class="stat-icon">{icon}</span>
            <span class="stat-name">{label}</span>
            <span class="stat-percent" style="color: {color_var};">{value:.1f}%</span>
        </div>
        <div class="stat-bar-track">
            <div class="stat-bar-fill" style="width: {pct:.1f}%; background: {color_var};"></div>
        </div>
        <div class="stat-weight">{weight_note}</div>
    </div>
    """
    st.markdown(block, unsafe_allow_html=True)


def render_pills(skills, variant):
    if not skills:
        st.markdown('<div class="pill-empty">None 🎉</div>', unsafe_allow_html=True)
        return

    icon = {"matched": "✓", "missing": "✕", "weak": "!"}[variant]
    css_class = {"matched": "pill-matched", "missing": "pill-missing", "weak": "pill-weak"}[variant]

    pills = "".join(
        f'<span class="pill {css_class}">{icon} {html.escape(str(skill))}</span>'
        for skill in skills
    )
    st.markdown(f'<div class="pill-group">{pills}</div>', unsafe_allow_html=True)


# ============================================================
# HERO HEADER
# ============================================================

st.markdown(
    """
    <div class="app-header">
        <div class="app-badge">AI-POWERED RESUME INTELLIGENCE</div>
        <h1 class="app-title">ATS Resume <span class="accent">Scorer</span></h1>
        <p class="app-subtitle">
            Benchmark your resume against real job requirements using local RAG,
            semantic matching, and an on-device LLM review.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="steps-strip">
        <div class="step"><span class="step-num">01</span><span class="step-text">Select your target role</span></div>
        <div class="step-divider"></div>
        <div class="step"><span class="step-num">02</span><span class="step-text">Upload your resume PDF</span></div>
        <div class="step-divider"></div>
        <div class="step"><span class="step-num">03</span><span class="step-text">Run the analysis</span></div>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.markdown('<div class="sidebar-title">⚙️ Configuration</div>', unsafe_allow_html=True)

selected_role = st.sidebar.selectbox(
    "Target Job Role",
    ROLES,
    format_func=lambda r: r.replace("_", " ").title()
)

st.sidebar.markdown(
    '<div class="sidebar-hint">The job description for this role is matched '
    'against your resume using keyword and semantic (RAG) comparison.</div>',
    unsafe_allow_html=True
)


# ============================================================
# FILE UPLOAD
# ============================================================

st.markdown('<div class="upload-label">📎 Upload Resume (PDF)</div>', unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Upload Resume",
    type=["pdf"],
    label_visibility="collapsed"
)


# ============================================================
# ANALYZE BUTTON
# ============================================================

if st.button(
    "🔍 Analyze Resume",
    type="primary",
    use_container_width=True
):

    if uploaded_file is None:

        st.warning(
            "Please upload a resume PDF first."
        )

        st.stop()


    # --------------------------------------------------------
    # Load models
    # --------------------------------------------------------

    with st.spinner(
        "Loading AI models..."
    ):

        embedding_model = load_embedding_model()

        index, chunks = load_vector_database()


    # --------------------------------------------------------
    # Extract Resume
    # --------------------------------------------------------

    with st.spinner(
        "Reading resume..."
    ):

        resume_text = extract_resume_text(
            uploaded_file
        )


    if not resume_text.strip():

        st.error(
            "Could not extract text from the PDF."
        )

        st.stop()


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


    # --------------------------------------------------------
    # Skill Comparison
    # --------------------------------------------------------

    with st.spinner(
        "Calculating ATS score..."
    ):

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
    # RAG Retrieval
    # --------------------------------------------------------

    with st.spinner(
        "Retrieving relevant job knowledge..."
    ):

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


    # ========================================================
    # DISPLAY SCORE
    # ========================================================

    st.markdown('<div class="section-label">Score Breakdown</div>', unsafe_allow_html=True)

    with st.container(border=True, key="score_card"):

        col_gauge, col_stats = st.columns([1, 1.4], gap="large")

        with col_gauge:

            render_gauge(final_score)

        with col_stats:

            st.markdown("<div style='height: 18px'></div>", unsafe_allow_html=True)

            render_stat_card("🎯", "Required Skills", required_score, "Weighted 50% of final score", "var(--emerald)")

            render_stat_card("⭐", "Preferred Skills", preferred_score, "Weighted 20% of final score", "var(--violet)")

            render_stat_card("🧠", "Semantic Match", semantic_score, "Weighted 30% of final score", "var(--gold)")


    # ========================================================
    # SKILLS
    # ========================================================

    divider()

    st.markdown('<div class="section-label">Skill Gap Analysis</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")


    with col1:

        with st.container(border=True, key="matched_card"):

            st.markdown('<div class="card-title">✅ Matched Skills</div>', unsafe_allow_html=True)

            st.markdown('<div class="pill-subhead">Required</div>', unsafe_allow_html=True)
            render_pills(matched_required, "matched")

            st.markdown('<div class="pill-subhead">Preferred</div>', unsafe_allow_html=True)
            render_pills(matched_preferred, "matched")


    with col2:

        with st.container(border=True, key="missing_card"):

            st.markdown('<div class="card-title">🚩 Missing / Weak Skills</div>', unsafe_allow_html=True)

            st.markdown('<div class="pill-subhead">Required (critical)</div>', unsafe_allow_html=True)
            render_pills(missing_required, "missing")

            st.markdown('<div class="pill-subhead">Preferred (nice-to-have)</div>', unsafe_allow_html=True)
            render_pills(missing_preferred, "weak")


    # ========================================================
    # AI ANALYSIS
    # ========================================================

    divider()

    st.markdown('<div class="section-label">AI Analysis</div>', unsafe_allow_html=True)


    with st.spinner(
        "Qwen is analyzing your resume..."
    ):

        ai_analysis = generate_ai_analysis(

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


    with st.container(border=True, key="ai_card"):

        st.markdown('<div class="card-title">🤖 Recruiter-Style Insights</div>', unsafe_allow_html=True)

        st.markdown(
            ai_analysis
        )


    # ========================================================
    # RAG CONTEXT
    # ========================================================

    with st.expander(
        "🔎 View Retrieved RAG Context"
    ):

        st.markdown(
            f'<div class="rag-box">{html.escape(context)}</div>',
            unsafe_allow_html=True
        )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="app-footer">
        Local RAG · Sentence-Transformers · Qwen 2.5 · Runs entirely on-device
    </div>
    """,
    unsafe_allow_html=True
)