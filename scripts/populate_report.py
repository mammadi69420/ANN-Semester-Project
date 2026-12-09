"""
Populate docs/final_report.md from Colab-generated CSV tables in results/.

Usage:
    python scripts/populate_report.py
"""

from pathlib import Path
import pandas as pd


def df_to_markdown(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    return "\n".join(lines)


def load_table_or_placeholder(csv_path: Path, label: str) -> str:
    if not csv_path.exists():
        return f"> *[Pending Colab Run]* `{csv_path}` not found yet. Run Colab notebook first."
    df = pd.read_csv(csv_path)
    return df_to_markdown(df)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    template_path = root / "docs" / "report_draft.md"
    out_path = root / "docs" / "final_report.md"

    text = template_path.read_text(encoding="utf-8")
    repro_md = load_table_or_placeholder(root / "results" / "reproduction_summary.csv", "Reproduction")
    pneumo_md = load_table_or_placeholder(root / "results" / "pneumonia_summary.csv", "PneumoniaMNIST")
    ablation_md = load_table_or_placeholder(root / "results" / "ablations.csv", "Ablations")

    text = text.replace("{{REPRODUCTION_TABLE}}", repro_md)
    text = text.replace("{{PNEUMONIA_TABLE}}", pneumo_md)
    text = text.replace("{{ABLATIONS_TABLE}}", ablation_md)

    out_path.write_text(text, encoding="utf-8")
    print(f"[Report] Wrote populated report to {out_path}")


if __name__ == "__main__":
    main()
