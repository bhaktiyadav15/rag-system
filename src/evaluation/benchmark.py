import time
from collections.abc import Callable
from typing import Any

import pandas as pd
from llama_index.core.evaluation import FaithfulnessEvaluator, RelevancyEvaluator

from src.config import ROOT_DIR, configure_settings
from src.engines import load_engines

OUTPUT_CSV = ROOT_DIR / "benchmark_results.csv"

# 10-query benchmark suite (2 semantic, 3 relational, 5 hybrid)
TEST_QUERIES: list[dict[str, str]] = [
    # Semantic (Vector-heavy)
    {
        "category": "semantic",
        "question": "How is the core game logic and win-condition validation designed?",
    },
    {
        "category": "semantic",
        "question": "What architectural trade-offs were discussed regarding state management?",
    },
    # Relational (Graph-heavy)
    {
        "category": "relational",
        "question": "Which developers authored pull requests that modified src/board.py?",
    },
    {
        "category": "relational",
        "question": "Which Jira tickets are linked to pull requests touching src/game.py?",
    },
    {
        "category": "relational",
        "question": "Who collaborated on both Jira tickets and code reviews for the board module?",
    },
    # Hybrid (Requires both Vector + Graph)
    {
        "category": "hybrid",
        "question": "Who authored the PR for the win-check bug, and how did they explain the fix?",
    },
    {
        "category": "hybrid",
        "question": "Which developer owns the board rendering logic, and what design docs describe it?",
    },
    {
        "category": "hybrid",
        "question": "What Slack discussions relate to the tickets linked to src/game.py?",
    },
    {
        "category": "hybrid",
        "question": "Which PRs resolved input validation tickets, and what edge cases were noted?",
    },
    {
        "category": "hybrid",
        "question": "Summarize the recent architectural changes made by the lead developer on src/board.py.",
    },
]


def run_with_retry(fn: Callable[..., Any], *args: Any, max_retries: int = 3, **kwargs: Any) -> Any:
    """Execute an LLM call with automatic backoff on Gemini 429 rate-limit errors."""
    for attempt in range(1, max_retries + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001
            err_msg = str(e)
            if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
                print(f"[Rate Limit] Attempt {attempt}/{max_retries}. Sleeping 60s...")
                time.sleep(60)
            else:
                raise
    raise RuntimeError("Exceeded max retries due to rate limits.")


def evaluate_all() -> None:
    """Run the benchmark across Single_Router and Hybrid_Engine and save to CSV."""
    llm, _ = configure_settings()
    single_router_engine, hybrid_synthesis_engine = load_engines()

    faithfulness_eval = FaithfulnessEvaluator(llm=llm)
    relevancy_eval = RelevancyEvaluator(llm=llm)

    engines = {
        "Single_Router": single_router_engine,
        "Hybrid_Engine": hybrid_synthesis_engine,
    }

    results: list[dict[str, Any]] = []

    for idx, item in enumerate(TEST_QUERIES, start=1):
        category = item["category"]
        question = item["question"]
        print(f"\n[{idx}/{len(TEST_QUERIES)}] ({category}) {question}")

        for engine_name, engine in engines.items():
            start_time = time.time()
            response = run_with_retry(engine.query, question)
            latency_sec = round(time.time() - start_time, 2)

            # Cooldown before judge calls to respect 15 RPM free tier
            time.sleep(5)
            faith_res = run_with_retry(faithfulness_eval.evaluate_response, response=response)

            time.sleep(5)
            rel_res = run_with_retry(
                relevancy_eval.evaluate_response,
                query=question,
                response=response,
            )

            row = {
                "category": category,
                "question": question,
                "engine": engine_name,
                "latency_sec": latency_sec,
                "faithful": int(bool(faith_res.passing)),
                "relevant": int(bool(rel_res.passing)),
                "answer": str(response),
            }
            results.append(row)

            # Save incrementally so partial runs are never lost
            pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False)
            print(
                f"  -> {engine_name}: {latency_sec}s | "
                f"Faithful={row['faithful']} | Relevant={row['relevant']}"
            )
            time.sleep(5)

    print(f"\nBenchmark complete. Results saved to {OUTPUT_CSV}")


if __name__ == "__main__":
    evaluate_all()