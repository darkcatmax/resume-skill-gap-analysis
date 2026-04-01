from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer

from .nlp_utils import normalize_skill, pretty_percent, split_sentences, tokenize_terms


def _try_load_spacy(model_name: str):
    """Load spaCy model if available; return None if not."""
    try:
        import spacy  # type: ignore

        return spacy.load(model_name)
    except Exception:
        return None


def _tfidf_keywords(text: str, vectorizer: TfidfVectorizer, top_k: int) -> Dict[str, float]:
    """Return top-k TF-IDF terms with weights for a single text."""
    if not text or not text.strip():
        return {}

    X = vectorizer.transform([text])
    row = X[0]
    if row.nnz == 0:
        return {}

    feature_names = vectorizer.get_feature_names_out()
    indices = row.indices
    scores = row.data

    pairs = [(feature_names[i], float(s)) for i, s in zip(indices, scores)]
    pairs.sort(key=lambda x: x[1], reverse=True)

    out: Dict[str, float] = {}
    for term, score in pairs[:top_k]:
        norm = normalize_skill(term)
        # Avoid empty/very generic terms.
        if not norm or len(norm) < 2:
            continue
        out[norm] = max(out.get(norm, 0.0), score)
    return out


def _spacy_noun_phrases(text: str, nlp) -> Dict[str, float]:
    """
    Extract candidate "skill phrases" using noun chunks and named entities.
    Note: This is not perfect NER for skills, but helps discover phrases like
    "machine learning" or "data mining".
    """
    if nlp is None or not text or not text.strip():
        return {}

    doc = nlp(text)
    phrases = []
    for nc in doc.noun_chunks:
        phrases.append(nc.text)
    for ent in doc.ents:
        phrases.append(ent.text)

    out: Dict[str, float] = {}
    for p in phrases:
        norm = normalize_skill(p)
        if not norm or len(norm) < 2:
            continue
        # Simple heuristic: require at least one alphabetic character.
        if not any(ch.isalpha() for ch in norm):
            continue
        # spaCy-derived phrases get a small default weight.
        out[norm] = max(out.get(norm, 0.0), 0.1)
    return out


@dataclass
class SkillExtractionResult:
    resume_skills: Dict[str, float]
    job_skills: Dict[str, float]


class SkillExtractor:
    """
    Extract skills from resume and job description using TF-IDF keywords.
    Optional spaCy adds noun chunks / entities as additional candidates.
    """

    def __init__(
        self,
        top_k_keywords: int = 20,
        tfidf_max_features: int = 6000,
        ngram_range: Tuple[int, int] = (1, 2),
        use_spacy: bool = True,
        spacy_model: str = "en_core_web_sm",
    ):
        self.top_k_keywords = top_k_keywords
        self.tfidf_max_features = tfidf_max_features
        self.ngram_range = ngram_range
        self.spacy_nlp = _try_load_spacy(spacy_model) if use_spacy else None

    def _build_vectorizer(self):
        # Use our regex tokenizer so tech tokens like C++/Node.js/SQL survive.
        return TfidfVectorizer(
            tokenizer=tokenize_terms,
            preprocessor=None,
            lowercase=False,
            stop_words="english",
            ngram_range=self.ngram_range,
            max_features=self.tfidf_max_features,
            min_df=1,
        )

    def extract(self, resume_text: str, job_text: str) -> SkillExtractionResult:
        resume_text = resume_text or ""
        job_text = job_text or ""

        corpus = [resume_text, job_text]
        vectorizer = self._build_vectorizer()
        vectorizer.fit(corpus)

        resume_kw = _tfidf_keywords(resume_text, vectorizer, self.top_k_keywords)
        job_kw = _tfidf_keywords(job_text, vectorizer, self.top_k_keywords)

        # Optional phrase enrichment (noun chunks/ents) if spaCy is available.
        if self.spacy_nlp is not None:
            resume_spacy = _spacy_noun_phrases(resume_text, self.spacy_nlp)
            job_spacy = _spacy_noun_phrases(job_text, self.spacy_nlp)
            # Merge, keeping higher weight for TF-IDF-derived terms.
            for k, v in resume_spacy.items():
                if k not in resume_kw:
                    resume_kw[k] = v
            for k, v in job_spacy.items():
                if k not in job_kw:
                    job_kw[k] = v

        return SkillExtractionResult(resume_skills=resume_kw, job_skills=job_kw)

