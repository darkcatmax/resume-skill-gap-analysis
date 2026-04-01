from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .nlp_utils import normalize_skill, split_sentences, tokenize_terms
from .skill_extractor import SkillExtractionResult, SkillExtractor


@dataclass
class GapSuggestion:
    skill: str
    suggestion: str
    evidence: str


@dataclass
class GapAnalysisResult:
    match_score: float
    skill_score: float
    text_similarity: float
    matched_skills: List[Tuple[str, float]]
    missing_skills: List[Tuple[str, float]]
    suggestions: List[GapSuggestion]


def _weighted_jaccard(resume_skills: Dict[str, float], job_skills: Dict[str, float]) -> float:
    """Weighted overlap between two weighted skill dictionaries."""
    if not job_skills:
        return 0.0

    keys = set(resume_skills.keys()) | set(job_skills.keys())
    num = 0.0
    den = 0.0
    for k in keys:
        a = float(resume_skills.get(k, 0.0))
        b = float(job_skills.get(k, 0.0))
        num += min(a, b)
        den += max(a, b)
    return num / den if den > 0 else 0.0


def _text_cosine_similarity(resume_text: str, job_text: str, ngram_range=(1, 2), max_features=6000) -> float:
    vectorizer = TfidfVectorizer(
        tokenizer=tokenize_terms,
        preprocessor=None,
        lowercase=False,
        stop_words="english",
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=1,
    )
    vectorizer.fit([resume_text or "", job_text or ""])
    X = vectorizer.transform([resume_text or "", job_text or ""])
    sim = cosine_similarity(X[0:1], X[1:2])[0][0]
    # With tf-idf non-negative features, sim should be in [0, 1], but clamp for safety.
    return float(max(0.0, min(1.0, sim)))


class ResumeSkillGapAnalyzer:
    def __init__(self, extractor: SkillExtractor):
        self.extractor = extractor

    def analyze(self, resume_text: str, job_text: str) -> GapAnalysisResult:
        extraction: SkillExtractionResult = self.extractor.extract(resume_text, job_text)
        resume_skills = extraction.resume_skills
        job_skills = extraction.job_skills

        matched = []
        missing = []
        resume_set = set(resume_skills.keys())
        for k, w in job_skills.items():
            if k in resume_set:
                matched.append((k, float(w)))
            else:
                missing.append((k, float(w)))

        matched.sort(key=lambda x: x[1], reverse=True)
        missing.sort(key=lambda x: x[1], reverse=True)

        skill_score = _weighted_jaccard(resume_skills, job_skills)
        text_similarity = _text_cosine_similarity(
            resume_text=resume_text,
            job_text=job_text,
            ngram_range=self.extractor.ngram_range,
            max_features=self.extractor.tfidf_max_features,
        )

        # Combine: skill coverage + overall semantic similarity.
        match_score = 0.65 * skill_score + 0.35 * text_similarity

        suggestions = self._build_suggestions(missing_skills=[s for s, _ in missing], job_text=job_text)

        return GapAnalysisResult(
            match_score=match_score,
            skill_score=skill_score,
            text_similarity=text_similarity,
            matched_skills=matched[:25],
            missing_skills=missing[:25],
            suggestions=suggestions,
        )

    def _build_suggestions(self, missing_skills: List[str], job_text: str) -> List[GapSuggestion]:
        job_text = job_text or ""
        sentences = split_sentences(job_text)
        suggestions: List[GapSuggestion] = []

        for skill in missing_skills[:15]:
            # Try to find an evidence sentence where the skill appears.
            skill_norm = normalize_skill(skill)
            evidence = ""
            for sent in sentences:
                s_low = sent.lower()
                if skill_norm.lower() in s_low or self._token_overlap(skill_norm, sent):
                    evidence = sent.strip()
                    break

            suggestion = (
                f"Add `{skill_norm}` to your resume (Skills section) and include 1-2 bullet points "
                f"describing a project/task where you used it. Match the wording from the job "
                f"description."
            )
            if evidence:
                suggestion += f" Evidence from job: \"{evidence}\""

            suggestions.append(GapSuggestion(skill=skill_norm, suggestion=suggestion, evidence=evidence))

        return suggestions

    @staticmethod
    def _token_overlap(skill: str, sentence: str) -> bool:
        # If the full phrase isn't found, still try a simple token overlap.
        skill_tokens = [t for t in re.split(r"\s+", skill.lower().strip()) if len(t) >= 2]
        sent_low = sentence.lower()
        return any(t in sent_low for t in skill_tokens)

