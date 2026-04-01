from __future__ import annotations

from dataclasses import dataclass
from typing import List, Set, Tuple

import pandas as pd

from .gap_analyzer import ResumeSkillGapAnalyzer


def _parse_skill_list(s: str) -> List[str]:
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return []
    raw = str(s).strip()
    if not raw:
        return []
    # Use ';' as the delimiter so commas can appear in skills.
    parts = [p.strip() for p in raw.split(";") if p.strip()]
    return parts


@dataclass
class EvalMetrics:
    precision: float
    recall: float
    f1: float


def _metrics(predicted_missing: Set[str], expected_missing: Set[str]) -> EvalMetrics:
    if not predicted_missing:
        precision = 0.0
    else:
        precision = len(predicted_missing & expected_missing) / len(predicted_missing)
    if not expected_missing:
        recall = 0.0
    else:
        recall = len(predicted_missing & expected_missing) / len(expected_missing)
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return EvalMetrics(precision=precision, recall=recall, f1=f1)


def evaluate_dataset(
    dataset_csv_path: str,
    analyzer: ResumeSkillGapAnalyzer,
    resumes_base_dir: str,
    jobs_base_dir: str,
) -> Tuple[pd.DataFrame, EvalMetrics]:
    pairs = pd.read_csv(dataset_csv_path)
    required_cols = {"resume_file", "job_file", "expected_missing_skills"}
    missing_cols = required_cols - set(pairs.columns)
    if missing_cols:
        raise ValueError(f"Dataset CSV missing columns: {sorted(missing_cols)}")

    rows = []
    f1s: List[float] = []
    precisions: List[float] = []
    recalls: List[float] = []

    for i, r in pairs.iterrows():
        resume_path = str(r["resume_file"])
        job_path = str(r["job_file"])
        expected = set(_parse_skill_list(str(r["expected_missing_skills"])))

        with open(f"{resumes_base_dir}/{resume_path}", "r", encoding="utf-8") as f:
            resume_text = f.read()
        with open(f"{jobs_base_dir}/{job_path}", "r", encoding="utf-8") as f:
            job_text = f.read()

        result = analyzer.analyze(resume_text=resume_text, job_text=job_text)
        predicted_missing = set([s for s, _ in result.missing_skills])

        m = _metrics(predicted_missing=predicted_missing, expected_missing=expected)
        precisions.append(m.precision)
        recalls.append(m.recall)
        f1s.append(m.f1)

        rows.append(
            {
                "pair_id": i,
                "expected_missing": ";".join(sorted(expected)),
                "predicted_missing": ";".join(sorted(predicted_missing)),
                "precision": m.precision,
                "recall": m.recall,
                "f1": m.f1,
            }
        )

    df = pd.DataFrame(rows)
    avg = EvalMetrics(
        precision=float(sum(precisions) / len(precisions)) if precisions else 0.0,
        recall=float(sum(recalls) / len(recalls)) if recalls else 0.0,
        f1=float(sum(f1s) / len(f1s)) if f1s else 0.0,
    )
    return df, avg

