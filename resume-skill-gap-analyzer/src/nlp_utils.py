import re
from typing import List


_TOKEN_RE = re.compile(r"[A-Za-z0-9_+#-]+")


def normalize_text(text: str) -> str:
    """Basic normalization for resume/job text."""
    if text is None:
        return ""
    text = str(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_terms(text: str) -> List[str]:
    """Regex tokenizer that keeps tech tokens like C++/Node.js/SQL."""
    text = normalize_text(text).lower()
    return _TOKEN_RE.findall(text)


def split_sentences(text: str) -> List[str]:
    """Sentence splitter for evidence snippets."""
    text = normalize_text(text)
    # Keep it simple; good enough for college-level NLP projects.
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def normalize_skill(skill: str) -> str:
    """Map obvious variants to a canonical form (small, explicit mapping)."""
    s = normalize_text(skill).lower()
    s = s.replace("nlp", "natural language processing")
    s = s.replace("ml", "machine learning")
    s = s.replace("node js", "node.js")
    s = s.replace("c#", "csharp")
    s = s.replace("c + +", "c++")
    s = re.sub(r"[^a-z0-9_+.#-]+", " ", s).strip()
    s = re.sub(r"\s+", " ", s)
    return s


def pretty_percent(x: float) -> str:
    return f"{x * 100:.1f}%"

