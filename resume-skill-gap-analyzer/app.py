import os
import streamlit as st
from src.gap_analyzer import ResumeSkillGapAnalyzer
from src.skill_extractor import SkillExtractor
from src.pdf_reader import extract_text_from_pdf


@st.cache_resource
def get_analyzer() -> ResumeSkillGapAnalyzer:
    extractor = SkillExtractor(
        top_k_keywords=20,
        tfidf_max_features=6000,
        ngram_range=(1, 2),
        use_spacy=True,
        spacy_model="en_core_web_sm",
    )
    return ResumeSkillGapAnalyzer(extractor=extractor)


def _read_uploaded_file(uploaded_file) -> str:
    if uploaded_file is None:
        return ""
    data = uploaded_file.getvalue()
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        return extract_text_from_pdf(data)
    # For .txt and anything else, treat as plain text.
    return data.decode("utf-8", errors="ignore")


def _load_sample(pair_id: int = 1):
    base_dir = os.path.join("data", "sample_dataset")
    resumes_dir = os.path.join(base_dir, "resumes")
    jobs_dir = os.path.join(base_dir, "jobs")

    # Keep sample mapping simple for a college project.
    mapping = {
        1: ("resume_1.txt", "job_1.txt"),
        2: ("resume_2.txt", "job_2.txt"),
        3: ("resume_3.txt", "job_3.txt"),
    }
    resume_file, job_file = mapping.get(pair_id, mapping[1])
    with open(os.path.join(resumes_dir, resume_file), "r", encoding="utf-8") as f:
        resume_text = f.read()
    with open(os.path.join(jobs_dir, job_file), "r", encoding="utf-8") as f:
        job_text = f.read()
    return resume_text, job_text


st.set_page_config(page_title="Resume Skill Gap Analyzer", layout="wide")
st.title("Resume Skill Gap Analyzer")
st.caption("TF-IDF based skill extraction + keyword gap matching (with optional spaCy phrases).")

analyzer = get_analyzer()
extractor = analyzer.extractor

colA, colB = st.columns(2)

with colA:
    st.subheader("1) Upload Resume (PDF or TXT)")
    uploaded = st.file_uploader("Choose a resume file", type=["pdf", "txt"])
    resume_text_pasted = st.text_area("Or paste resume text here (optional)", height=220)

    if st.button("Use Sample #1"):
        r, j = _load_sample(1)
        st.session_state["resume_text_pasted"] = r
        st.session_state["job_text"] = j

    if st.button("Use Sample #2"):
        r, j = _load_sample(2)
        st.session_state["resume_text_pasted"] = r
        st.session_state["job_text"] = j

    if uploaded is not None:
        resume_text = _read_uploaded_file(uploaded)
    else:
        resume_text = st.session_state.get("resume_text_pasted", "") or resume_text_pasted or ""

with colB:
    st.subheader("2) Paste Job Description")
    job_text = st.text_area("Job description", height=520, value=st.session_state.get("job_text", ""))

spa_status = "spaCy model loaded" if getattr(extractor, "spacy_nlp", None) is not None else "spaCy model not available (TF-IDF only)"
st.info(spa_status)

run = st.button("Analyze Skill Gaps")

if run:
    if not resume_text.strip():
        st.error("Please upload a resume or paste resume text.")
    elif not job_text.strip():
        st.error("Please paste a job description.")
    else:
        with st.spinner("Extracting skills + comparing..."):
            result = analyzer.analyze(resume_text=resume_text, job_text=job_text)

        st.subheader("Results")
        st.metric("Match Score", f"{result.match_score * 100:.1f}%")
        st.write(f"Skill overlap score: {result.skill_score * 100:.1f}%")
        st.write(f"Text similarity score: {result.text_similarity * 100:.1f}%")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("### Matched Skills")
            if result.matched_skills:
                for s, w in result.matched_skills:
                    st.write(f"- {s}")
            else:
                st.write("No matched skills found (try adding more resume details).")

        with c2:
            st.markdown("### Missing Skills")
            if result.missing_skills:
                for s, w in result.missing_skills:
                    st.write(f"- {s}")
            else:
                st.write("No missing skills detected from the extracted job keywords.")

        st.markdown("### Suggestions to Improve Resume")
        if result.suggestions:
            for sug in result.suggestions:
                st.write(f"**{sug.skill}**")
                st.write(sug.suggestion)
                if sug.evidence:
                    st.caption(f'Job evidence: "{sug.evidence}"')
                st.divider()
        else:
            st.write("No suggestions at this time.")

