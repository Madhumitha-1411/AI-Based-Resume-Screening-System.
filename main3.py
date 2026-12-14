
# ============================================================
# AI-BASED RESUME SCREENING SYSTEM
# Python + NLP + TF-IDF + Scikit-learn
# Google Colab - Single Cell Project
# ============================================================

!pip -q install PyPDF2 python-docx

import re
import io
import PyPDF2
import docx
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from IPython.display import display
from google.colab import files

# 1. Define job description
job_description = """
We are looking for a Python Developer with knowledge of
Python, SQL, Machine Learning, Data Analysis, Pandas,
NumPy, Scikit-learn, NLP, Flask, APIs and Data Visualization.
Candidates should have problem solving and communication skills.
"""

# 2. Define skill keywords
skills = [
    "python", "sql", "machine learning", "data analysis",
    "pandas", "numpy", "scikit-learn", "nlp",
    "flask", "api", "data visualization",
    "deep learning", "excel", "power bi",
    "tensorflow", "communication", "problem solving",
    "java", "c++", "html", "css", "javascript"
]

# 3. Extract text from uploaded resumes
def extract_text(file):
    name = file.name.lower()
    content = file.read()

    if name.endswith(".pdf"):
        reader = PyPDF2.PdfReader(io.BytesIO(content))
        return " ".join(page.extract_text() or "" for page in reader.pages)

    elif name.endswith(".docx"):
        document = docx.Document(io.BytesIO(content))
        return " ".join(p.text for p in document.paragraphs)

    elif name.endswith(".txt"):
        return content.decode("utf-8", errors="ignore")

    return ""

# 4. Extract skills
def extract_skills(text):
    text = text.lower()
    found = []

    for skill in skills:
        pattern = r'(?<!\w)' + re.escape(skill) + r'(?!\w)'
        if re.search(pattern, text):
            found.append(skill)

    return found

# 5. Calculate resume matching score
def calculate_score(resume, job):
    vectorizer = TfidfVectorizer(stop_words="english")
    vectors = vectorizer.fit_transform([resume, job])
    score = cosine_similarity(vectors[0], vectors[1])[0][0]
    return round(score * 100, 2)

# 6. Upload resumes
print("Upload PDF, DOCX or TXT resumes")
uploaded_files = files.upload()

# 7. Process resumes
results = []

job_skills = extract_skills(job_description)

for filename, file in uploaded_files.items():

    text = extract_text(file)

    if not text.strip():
        print("Could not extract text from:", filename)
        continue

    resume_skills = extract_skills(text)

    matched = list(set(resume_skills) & set(job_skills))
    missing = list(set(job_skills) - set(resume_skills))

    score = calculate_score(text, job_description)

    results.append({
        "Resume": filename,
        "Match Score (%)": score,
        "Matched Skills": ", ".join(sorted(matched)),
        "Missing Skills": ", ".join(sorted(missing)),
        "Skills Found": len(matched)
    })

# 8. Display results
if results:

    df = pd.DataFrame(results)
    df = df.sort_values("Match Score (%)", ascending=False)

    print("\n========== RESUME SCREENING RESULTS ==========")
    display(df)

    # 9. Visualize scores
    plt.figure(figsize=(10, 5))
    plt.bar(df["Resume"], df["Match Score (%)"])
    plt.title("AI Resume Matching Scores")
    plt.xlabel("Candidates")
    plt.ylabel("Match Score (%)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.show()

    # 10. Save results
    df.to_csv("resume_screening_results.csv", index=False)
    files.download("resume_screening_results.csv")

else:
    print("No valid resumes were processed.")

print("\nResume screening completed!")
