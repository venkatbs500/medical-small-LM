"""Train a lightweight router that decides whether to use the
fine-tuned LLaMA model or the smaller Meerkat model for a given prompt."""
from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import pandas as pd
from openai import OpenAI
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = REPO_ROOT / "data" / "processed" / "router"
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "router.pkl"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


def _parse_quality(evaluation_text: str) -> float:
    """Extract an average numeric score from the free-form evaluation column."""
    scores = [int(score) for score in re.findall(r"(\d+)", str(evaluation_text))]
    return sum(scores) / len(scores) if scores else 0.0


def _load_metric_table(path: Path) -> pd.DataFrame:
    """Load the spreadsheet exported from the evaluation notebooks."""
    df = pd.read_excel(path, header=1)
    df = df.rename(columns={"Unnamed: 0": "prompt"})
    df["prompt"] = df["prompt"].ffill()
    return df


def _embed_variants(prompts: Sequence[str], *, model: str, client: OpenAI | None = None) -> List[List[float]]:
    client = client or OpenAI()
    response = client.embeddings.create(model=model, input=list(prompts))
    return [record.embedding for record in response.data]


def build_training_frame(gpt_metrics_path: Path, meerkat_metrics_path: Path) -> pd.DataFrame:
    """Create a dataframe containing paired prompts with quality deltas."""
    df_gpt = _load_metric_table(gpt_metrics_path)
    df_meerkat = _load_metric_table(meerkat_metrics_path)

    merged = pd.merge(
        df_gpt[["prompt", "variant_prompt", "evaluation"]].rename(columns={"evaluation": "evaluation_llama"}),
        df_meerkat[["variant_prompt", "evaluation"]].rename(columns={"evaluation": "evaluation_meerkat"}),
        on="variant_prompt",
        how="inner",
        validate="one_to_one",
    )

    merged["quality_llama"] = merged["evaluation_llama"].apply(_parse_quality)
    merged["quality_meerkat"] = merged["evaluation_meerkat"].apply(_parse_quality)
    merged["quality_gap"] = merged["quality_llama"] - merged["quality_meerkat"]
    return merged


def prepare_training_data(
    gpt_metrics_path: Path = PROCESSED_DIR / "llama_eval_summary.xlsx",
    meerkat_metrics_path: Path = PROCESSED_DIR / "meerkat_eval_summary.xlsx",
    *,
    complexity_threshold: float = 0.0,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    client: OpenAI | None = None,
):
    """Return embeddings and labels used to train the logistic regression router."""
    frame = build_training_frame(gpt_metrics_path, meerkat_metrics_path)
    frame["is_complex"] = frame["quality_meerkat"] < frame["quality_llama"] - complexity_threshold

    embeddings = _embed_variants(frame["variant_prompt"].tolist(), model=embedding_model, client=client)
    labels = frame["is_complex"].astype(int)
    return embeddings, labels, frame


@dataclass
class TrainingResult:
    model: LogisticRegression
    report: str
    confusion: list


def train_router(
    *,
    gpt_metrics_path: Path = PROCESSED_DIR / "llama_eval_summary.xlsx",
    meerkat_metrics_path: Path = PROCESSED_DIR / "meerkat_eval_summary.xlsx",
    complexity_threshold: float = 0.0,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    model_out: Path = DEFAULT_MODEL_PATH,
    client: OpenAI | None = None,
) -> TrainingResult:
    """Train and persist the routing model, returning evaluation artefacts."""
    X, y, _ = prepare_training_data(
        gpt_metrics_path=gpt_metrics_path,
        meerkat_metrics_path=meerkat_metrics_path,
        complexity_threshold=complexity_threshold,
        embedding_model=embedding_model,
        client=client,
    )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    report = classification_report(y_test, y_pred)
    confusion = confusion_matrix(y_test, y_pred).tolist()

    model_out.parent.mkdir(parents=True, exist_ok=True)
    with open(model_out, "wb") as handle:
        pickle.dump(clf, handle)

    return TrainingResult(model=clf, report=report, confusion=confusion)


class RouterService:
    """Runtime helper that embeds a prompt and decides between the two models."""

    def __init__(
        self,
        *,
        model_path: Path = DEFAULT_MODEL_PATH,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        client: OpenAI | None = None,
    ) -> None:
        self.client = client or OpenAI()
        self.embedding_model = embedding_model
        with open(model_path, "rb") as handle:
            self.router = pickle.load(handle)

    def route(self, prompt: str) -> str:
        embedding = _embed_variants([prompt], model=self.embedding_model, client=self.client)[0]
        should_use_llama = bool(self.router.predict([embedding])[0])
        return "llama" if should_use_llama else "meerkat"


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Train the routing model that balances LLaMA and Meerkat usage.")
    parser.add_argument("--llama-metrics", type=Path, default=PROCESSED_DIR / "llama_eval_summary.xlsx", help="Path to the LLaMA evaluation summary spreadsheet.")
    parser.add_argument("--meerkat-metrics", type=Path, default=PROCESSED_DIR / "meerkat_eval_summary.xlsx", help="Path to the Meerkat evaluation summary spreadsheet.")
    parser.add_argument("--threshold", type=float, default=0.0, help="Minimum quality gap required before routing to LLaMA.")
    parser.add_argument("--embedding-model", type=str, default=DEFAULT_EMBEDDING_MODEL, help="OpenAI embedding model id.")
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH, help="Where to store the trained router.")

    args = parser.parse_args()

    result = train_router(
        gpt_metrics_path=args.llama_metrics,
        meerkat_metrics_path=args.meerkat_metrics,
        complexity_threshold=args.threshold,
        embedding_model=args.embedding_model,
        model_out=args.model_out,
    )

    print("Training completed. Evaluation on hold-out set:\n")
    print(result.report)
    print("Confusion matrix (rows=true, cols=pred):")
    for row in result.confusion:
        print(row)
    print(f"\nRouter persisted to {args.model_out}")


if __name__ == "__main__":
    _main()
