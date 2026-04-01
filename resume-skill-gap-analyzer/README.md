# Resume Skill Gap Analyzer

## Project Abstract
The **Resume Skill Gap Analyzer** compares a candidate’s resume against a job description and identifies **skill gaps** (skills required by the job but missing or weak in the resume). The system uses **NLP text processing** and **machine learning (TF-IDF)** to extract important keywords/phrases, then computes:
1. **Matched skills** (overlap)
2. **Missing skills** (job skills not found in the resume)
3. **Actionable suggestions** to improve the resume, plus a **match score**.

The implementation is designed for college submissions: it is fully runnable with **Python + Streamlit** (simple UI) and includes a small labeled sample dataset and an evaluation script.

## Problem Statement
Job applications are time-consuming because resumes must be evaluated against job requirements. Many applicants don’t know which skills to highlight or how to improve their resume for a specific role.  
**Goal:** Automatically analyze a resume against a job description and recommend improvements by detecting **missing skills**.

## Methodology (Simple, Human-Readable)
### Step 1: Data preprocessing
For both resume text and job description text:
- Normalize whitespace and casing.
- Tokenize into meaningful text units (keeps tech tokens like `C++`, `scikit-learn`, `SQL`).

### Step 2: Feature extraction (Skill candidates)
We extract skills using **two sources**:
1. **TF-IDF keyword extraction (core method)**
   - Build a TF-IDF model using both the resume and job description.
   - Take the **top TF-IDF terms** from each text.
2. **Optional spaCy noun-chunk/NER-like phrases (enhancement)**
   - If `spaCy` and the model `en_core_web_sm` are installed, add extra candidate skill phrases (noun chunks and entities).

### Step 3: Compare extracted skills
- Convert extracted skills into normalized forms (example: `NLP` -> `natural language processing`).
- Compute:
  - **Matched skills**: intersection of resume skills and job skills
  - **Missing skills**: job skills minus resume skills

### Step 4: Compute match score (%)
The final match score is a weighted combination of:
- **Skill overlap score** (weighted overlap of skill weights)
- **Text similarity score** using cosine similarity on TF-IDF vectors

The output is then shown as a clear percentage in the UI.

### Step 5: Suggestions to improve the resume
For each missing skill:
- Find an **evidence sentence** in the job description (when possible).
- Suggest how to update the resume (add a Skills entry and 1–2 bullet points describing relevant work).

## System Architecture
High-level components:
1. **Streamlit UI (`app.py`)**
   - Upload resume (PDF/TXT) or paste text
   - Paste job description
   - Display matched/missing skills + suggestions + match score
2. **Skill extraction (`src/skill_extractor.py`)**
   - TF-IDF keyword extraction (always)
   - Optional spaCy noun-phrase enrichment
3. **Gap analysis (`src/gap_analyzer.py`)**
   - Matched vs missing skills
   - Match score computation
   - Suggestions generation
4. **PDF reader (`src/pdf_reader.py`)**
   - Extracts text from uploaded PDFs
5. **Evaluation (`src/evaluation.py` + `evaluate.py`)**
   - Uses labeled sample pairs to compute precision/recall/F1 for missing-skill prediction

## Folder Structure
```
resume-skill-gap-analyzer/
  app.py
  evaluate.py
  requirements.txt
  README.md
  src/
    __init__.py
    nlp_utils.py
    pdf_reader.py
    skill_extractor.py
    gap_analyzer.py
    evaluation.py
  data/
    sample_dataset/
      pairs.csv
      resumes/
        resume_1.txt ... resume_5.txt
      jobs/
        job_1.txt ... job_5.txt
```

## Advantages & Limitations
### Advantages
- Uses widely understood ML/NLP techniques (**TF-IDF**, cosine similarity).
- Works without deep learning (optional spaCy enhancement only).
- Generates actionable output: matched skills, missing skills, and resume improvement suggestions.
- Includes evaluation metrics and a sample dataset.

### Limitations
- TF-IDF keyword extraction may miss skills expressed with different wording (synonyms).
- spaCy noun chunks/entities are helpful but not guaranteed to identify “skills” perfectly.
- This project uses **heuristic suggestions**; it does not guarantee perfect resume-writing advice.
- PDF text extraction quality depends on the PDF formatting.

## Future Scope
- Add a larger labeled dataset and train a supervised model (or use learning-to-rank).
- Improve skill normalization using a skills taxonomy (e.g., ESCO/O*NET).
- Use embeddings (e.g., sentence-transformers) for better semantic matching (optional).
- Add resume section detection (Skills vs Experience) and give section-specific recommendations.
- Provide citation/traceability (highlight exact matched phrases).

## Sample Input / Output (Example)
### Example Resume (short)
Skills: Python, pandas, SQL, machine learning.

### Example Job (short)
Required: Python, NLP, data mining, scikit-learn, Git.

### Example Output (format)
- Matched skills: `python`, `pandas`, `sql`, `machine learning`
- Missing skills: `natural language processing`, `data mining`, `scikit-learn`, `git`
- Suggestions:
  - Add `natural language processing` to Skills + add bullets describing an NLP project.

## How to Run (Easy Setup)
### 1) Install dependencies
Run in this folder:
```bash
pip install -r requirements.txt
```

### 2) (Optional) Install spaCy model for extra quality
```bash
python -m spacy download en_core_web_sm
```

### 3) Start Streamlit UI
```bash
streamlit run app.py
```

### 4) Run evaluation (precision/recall/F1)
```bash
python evaluate.py
```

## Evaluation Method
The sample dataset (`data/sample_dataset/pairs.csv`) contains labeled expected missing skills for each resume/job pair.

For each pair:
- Predict missing skills using the analyzer.
- Compare predicted missing skills with expected missing skills.

Metrics:
- **Precision** = (correct missing skills predicted) / (all predicted missing skills)
- **Recall** = (correct missing skills predicted) / (all expected missing skills)
- **F1** = harmonic mean of precision and recall

The evaluation script prints per-pair metrics and averages.

## Viva Questions (with Answers)
1. **What is TF-IDF and why is it useful here?**  
   TF-IDF measures how important a word/phrase is in one document relative to the corpus. In this project, it highlights job-specific skills and resume-related technologies.

2. **How do you decide matched vs missing skills?**  
   We extract top TF-IDF (and optional spaCy phrases) from both texts, normalize the skill strings, and compute set intersection (matched) and set difference (missing).

3. **What is the role of cosine similarity?**  
   Cosine similarity measures overall textual similarity between resume and job using TF-IDF vectors, giving a semantic-ish score beyond exact keyword overlap.

4. **Why combine skill overlap score and text similarity score?**  
   Keyword overlap might miss paraphrases; text similarity helps capture broader alignment. The weighted combination gives a more stable match score.

5. **Is this system using deep learning?**  
   The core method is classic ML/NLP (TF-IDF). spaCy usage is optional and used only for phrase extraction, not training a neural model.

6. **What NLP preprocessing do you do?**  
   Basic normalization (whitespace, casing) and regex-based tokenization that keeps tech tokens such as `scikit-learn` and `C++`.

7. **What are common failure cases?**  
   Synonyms and reworded skills may not match exactly (e.g., “NLP” vs “text mining”). PDF extraction quality can also affect results.

8. **How would you improve accuracy in the future?**  
   Use a skill ontology and better canonicalization, add a labeled dataset, and optionally use embedding-based similarity.

9. **How do you evaluate this system?**  
   With labeled sample pairs: compute precision/recall/F1 based on whether predicted missing skills match expected missing skills.

10. **Why is a match score not the same as “true correctness”?**  
   Match score reflects similarity/alignment based on extracted keywords, not the real proficiency level of a candidate.

