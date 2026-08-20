import fitz
import os
import re


# --------------------------------
# 1. Select Job Role
# --------------------------------

role = input(
    "Enter job role (example: data_analyst): "
).strip().lower()


jd_path = os.path.join(
    "JD",
    role + ".txt"
)


if not os.path.exists(jd_path):

    print("JD file not found.")

    exit()


# --------------------------------
# 2. Load JD
# --------------------------------

with open(
    jd_path,
    "r",
    encoding="utf-8"
) as file:

    jd_text = file.read()


# --------------------------------
# 3. Extract required skills
# --------------------------------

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

        skill = line.replace("-", "").strip()

        required_skills.append(skill)


# --------------------------------
# 4. Extract preferred skills
# --------------------------------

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

        skill = line.replace("-", "").strip()

        preferred_skills.append(skill)


# --------------------------------
# 5. Load Resume
# --------------------------------

resume_folder = "Resume"

pdf_files = [
    file
    for file in os.listdir(resume_folder)
    if file.lower().endswith(".pdf")
]


if len(pdf_files) == 0:

    print("No resume PDF found.")

    exit()


resume_path = os.path.join(
    resume_folder,
    pdf_files[0]
)


document = fitz.open(resume_path)

resume_text = ""

for page in document:

    resume_text += page.get_text()

document.close()


# Convert resume to lowercase

resume_text_lower = resume_text.lower()


# --------------------------------
# 6. Compare Required Skills
# --------------------------------

matched_required = []
missing_required = []


for skill in required_skills:

    if skill.lower() in resume_text_lower:

        matched_required.append(skill)

    else:

        missing_required.append(skill)


# --------------------------------
# 7. Compare Preferred Skills
# --------------------------------

matched_preferred = []
missing_preferred = []


for skill in preferred_skills:

    if skill.lower() in resume_text_lower:

        matched_preferred.append(skill)

    else:

        missing_preferred.append(skill)


# --------------------------------
# 8. Calculate scores
# --------------------------------

if len(required_skills) > 0:

    required_score = (
        len(matched_required)
        / len(required_skills)
    ) * 100

else:

    required_score = 0


if len(preferred_skills) > 0:

    preferred_score = (
        len(matched_preferred)
        / len(preferred_skills)
    ) * 100

else:

    preferred_score = 0


# Simple combined score

ats_score = (
    required_score * 0.7
    +
    preferred_score * 0.3
)


# --------------------------------
# 9. Display Results
# --------------------------------

print("\n" + "=" * 60)

print("ATS COMPARISON RESULT")

print("=" * 60)

print("\nJob Role:", role)

print("\nRequired Skills:")
print(required_skills)

print("\nMatched Required Skills:")
print(matched_required)

print("\nMissing Required Skills:")
print(missing_required)

print("\nRequired Skill Match:")
print(f"{required_score:.2f}%")

print("\nPreferred Skills:")
print(preferred_skills)

print("\nMatched Preferred Skills:")
print(matched_preferred)

print("\nMissing Preferred Skills:")
print(missing_preferred)

print("\nPreferred Skill Match:")
print(f"{preferred_score:.2f}%")

print("\n" + "-" * 60)

print(
    f"Simple ATS Score: {ats_score:.2f} / 100"
)

print("-" * 60)