import pandas as pd

from src.config import ROOT_DIR

INPUT_CSV = ROOT_DIR / "benchmark_results.csv"


def summarize_benchmark() -> None:
    """Aggregate benchmark_results.csv by category and engine and print a Markdown table."""
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"{INPUT_CSV} not found. Run `python3 -m src.evaluation.benchmark` first."
        )

    df = pd.read_csv(INPUT_CSV)

    summary = (
        df.groupby(["category", "engine"], as_index=False)
        .agg(
            count=("question", "count"),
            avg_latency_sec=("latency_sec", "mean"),
            faithfulness=("faithful", "mean"),
            relevancy=("relevant", "mean"),
        )
        .round(2)
    )

    print(summary.to_markdown(index=False))


if __name__ == "__main__":
    summarize_benchmark()