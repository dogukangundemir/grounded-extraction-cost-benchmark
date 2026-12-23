"""Local assets, the fixed question subset and the passage index."""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

LANGUAGE_MODEL = "HuggingFaceTB--SmolLM2-360M-Instruct"
EMBEDDER = "sentence-transformers--all-MiniLM-L6-v2"
DATASET = "rajpurkar--squad_v2"
VALIDATION_FILE = "squad_v2/validation-00000-of-00001.parquet"
ASSETS = {
    LANGUAGE_MODEL: "a10cc1512eabd3dde888204e902eca88bddb4951",
    EMBEDDER: "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    DATASET: "3ffb306f725f7d2ce8394bc1873b24868140c412",
}
FILES = ["*.json", "model.safetensors", "vocab.txt", "README.md", VALIDATION_FILE]
LICENCES = {"apache-2.0", "cc-by-sa-4.0"}
SIZE_LIMIT = 1_500_000_000
MAX_PARAGRAPH_CHARACTERS = 700
TOP_K = 3


@dataclass(frozen=True)
class Question:
    """One question; `answers` is empty if its source paragraph holds no answer."""

    id: str
    text: str
    answers: tuple[str, ...]
    paragraph_id: str


@dataclass(frozen=True)
class Passage:
    """One indexed paragraph."""

    id: str
    text: str


def download_assets(root: Path) -> None:
    """Download the pinned revisions; this is the only function that uses the network."""
    from huggingface_hub import snapshot_download

    for name, revision in ASSETS.items():
        snapshot_download(
            name.replace("--", "/"),
            repo_type="dataset" if name == DATASET else "model",
            revision=revision,
            local_dir=root / name,
            allow_patterns=FILES,
        )


def check_assets(root: Path) -> list[dict]:
    """Check licence and total size of the files that `download_assets` selects."""
    described = []
    for name, revision in ASSETS.items():
        card = (root / name / "README.md").read_text(encoding="utf-8")
        found = re.search(r"^license:\s*(?:-\s*)?(\S+)", card, flags=re.MULTILINE)
        if not found or found[1] not in LICENCES:
            raise ValueError(f"{name}: the licence is missing or not accepted")
        files = {file for pattern in FILES for file in (root / name).rglob(pattern)}
        size = sum(file.stat().st_size for file in files)
        repository = name.replace("--", "/")
        described.append(
            {"repository": repository, "revision": revision, "licence": found[1], "bytes": size}
        )
    if sum(item["bytes"] for item in described) > SIZE_LIMIT:
        raise ValueError("the selected files exceed the size limit")
    return described


def select_subset(
    frame: pd.DataFrame, paragraphs: int, questions: int, seed: int
) -> tuple[list[Passage], list[Question]]:
    """Sample paragraphs, then one question per paragraph.

    Answerable and unanswerable questions alternate, so every even-sized prefix is balanced.
    """
    rng = np.random.default_rng(seed)
    contexts = frame["context"].drop_duplicates()
    contexts = contexts[contexts.str.len() <= MAX_PARAGRAPH_CHARACTERS].tolist()
    chosen = [contexts[i] for i in rng.permutation(len(contexts))[:paragraphs]]
    passages = [Passage(f"p{i:04d}", text) for i, text in enumerate(chosen)]
    selected: list[Question] = []
    for passage in passages:
        group = frame[frame["context"] == passage.text]
        answerable = group["answers"].map(lambda item: len(item["text"]) > 0)
        candidates = group[answerable == (len(selected) % 2 == 0)]
        if len(candidates) and len(selected) < questions:
            row = candidates.iloc[int(rng.integers(len(candidates)))]
            answers = tuple(dict.fromkeys(row["answers"]["text"]))
            selected.append(Question(row["id"], row["question"].strip(), answers, passage.id))
    if len(selected) < questions:
        raise ValueError("not enough questions")
    return passages, selected


class PassageIndex:
    """Cosine search over paragraph embeddings in an in-process Qdrant collection."""

    def __init__(self, model_path: Path, passages: list[Passage]) -> None:
        self._embedder = SentenceTransformer(str(model_path), device="cpu")
        self._passages = {passage.id: passage for passage in passages}
        vectors = self._embed([passage.text for passage in passages])
        self._client = QdrantClient(":memory:")
        shape = models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE)
        self._client.create_collection("passages", vectors_config=shape)
        points = [
            models.PointStruct(id=i, vector=vector.tolist(), payload={"paragraph_id": passage.id})
            for i, (vector, passage) in enumerate(zip(vectors, passages, strict=True))
        ]
        self._client.upsert("passages", points=points)

    def _embed(self, texts: list[str]) -> np.ndarray:
        return self._embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    def search(self, query: str) -> list[Passage]:
        """Return the `TOP_K` passages closest to the query."""
        vector = self._embed([query])[0].tolist()
        points = self._client.query_points("passages", query=vector, limit=TOP_K).points
        return [self._passages[point.payload["paragraph_id"]] for point in points]
