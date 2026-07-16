"""Collect progress-report outputs into one short summary file."""

from __future__ import annotations

import json
from pathlib import Path


RESULTS_DIR = Path("results")
PROCESSED_DIR = Path("data/processed")


def load_json(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    with path.open() as f:
        return json.load(f)


def metrics_table(name: str, metrics: dict[str, object] | None) -> list[str]:
    if metrics is None:
        return [f"## {name}", "", "Not run yet.", ""]

    lines = [f"## {name}", ""]
    for key, value in metrics.items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    return lines


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["# Progress Report Output Summary", ""]

    data_summary = load_json(PROCESSED_DIR / "data_summary.json")
    lines.extend(metrics_table("Data Summary", data_summary))
    lines.extend(metrics_table("TF-IDF Baseline", load_json(RESULTS_DIR / "tfidf_metrics.json")))
    lines.extend(metrics_table("Sentence-BERT Model", load_json(RESULTS_DIR / "sbert_metrics.json")))

    lines.append("## Report Checklist")
    lines.append("")
    lines.append("- Include `figures/ingredient_count_hist.png` if preprocessing has been run.")
    lines.append("- Include `figures/top_ingredients.png` if preprocessing has been run.")
    lines.append("- Use `results/tfidf_examples.md` for baseline qualitative examples.")
    lines.append("- Use `results/sbert_examples.md` for neural qualitative examples.")
    lines.append("- Do not report missing values as results.")
    lines.append("")

    out_path = RESULTS_DIR / "progress_report_summary.md"
    out_path.write_text("\n".join(lines))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
