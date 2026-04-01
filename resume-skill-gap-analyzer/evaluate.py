import argparse
import os

from src.evaluation import evaluate_dataset
from src.gap_analyzer import ResumeSkillGapAnalyzer
from src.skill_extractor import SkillExtractor


def main():
    parser = argparse.ArgumentParser(description="Evaluate Resume Skill Gap Analyzer")
    parser.add_argument("--dataset_csv", default=os.path.join("data", "sample_dataset", "pairs.csv"))
    args = parser.parse_args()

    dataset_csv_path = args.dataset_csv
    base_dir = os.path.dirname(dataset_csv_path)
    resumes_dir = os.path.join(base_dir, "resumes")
    jobs_dir = os.path.join(base_dir, "jobs")

    extractor = SkillExtractor(
        top_k_keywords=20,
        tfidf_max_features=6000,
        ngram_range=(1, 2),
        use_spacy=True,
        spacy_model="en_core_web_sm",
    )
    analyzer = ResumeSkillGapAnalyzer(extractor=extractor)

    df, avg = evaluate_dataset(
        dataset_csv_path=dataset_csv_path,
        analyzer=analyzer,
        resumes_base_dir=resumes_dir,
        jobs_base_dir=jobs_dir,
    )

    print("\nPer-pair results:")
    print(df[["pair_id", "precision", "recall", "f1"]].to_string(index=False))

    print("\nAverage metrics:")
    print(f"Precision: {avg.precision:.3f}")
    print(f"Recall:    {avg.recall:.3f}")
    print(f"F1:        {avg.f1:.3f}")


if __name__ == "__main__":
    main()

