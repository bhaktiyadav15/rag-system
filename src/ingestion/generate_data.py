import json
from pathlib import Path

from openai import OpenAI
from pydantic import BaseModel

from src.config import DATA_DIR, GOOGLE_API_KEY, LLM_MODEL

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


class EngineeringArtifact(BaseModel):
    artifact_id: str
    artifact_type: str  # "jira_ticket", "github_pr", "confluence_doc", "slack_thread"
    title: str
    author: str
    related_ids: list[str]
    modified_files: list[str]
    content: str


class SyntheticDataset(BaseModel):
    artifacts: list[EngineeringArtifact]


def generate_synthetic_data(output_dir: Path = DATA_DIR) -> None:
    """Generate cross-linked synthetic engineering artifacts and save them as JSON/Markdown."""
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY is missing from your .env file.")

    output_dir.mkdir(parents=True, exist_ok=True)

    client = OpenAI(
        api_key=GOOGLE_API_KEY,
        base_url=GEMINI_OPENAI_BASE_URL,
    )

    prompt = (
        "Generate a realistic, cross-linked set of 8 software engineering artifacts "
        "(2 Jira tickets, 2 GitHub PRs, 2 Confluence docs, 2 Slack threads) for a Python "
        "Tic-Tac-Toe codebase with files src/board.py and src/game.py. "
        "Ensure PRs reference Jira ticket IDs, Slack threads discuss the same tickets/PRs, "
        "and developers have consistent names across artifacts."
    )

    completion = client.beta.chat.completions.parse(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "You generate realistic software engineering records."},
            {"role": "user", "content": prompt},
        ],
        response_format=SyntheticDataset,
    )

    dataset = completion.choices[0].message.parsed
    if not dataset:
        raise RuntimeError("Failed to parse synthetic dataset from Gemini response.")

    for item in dataset.artifacts:
        file_path = output_dir / f"{item.artifact_id}.json"
        file_path.write_text(json.dumps(item.model_dump(), indent=2), encoding="utf-8")

    print(f"Generated {len(dataset.artifacts)} artifacts in {output_dir}")


if __name__ == "__main__":
    generate_synthetic_data()