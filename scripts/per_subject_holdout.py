"""
scripts/per_subject_holdout.py

Per-subject view of the holdout evaluation: macro-F1 for each of the three
holdout subjects under LDA and the CNN, side by side. Reads the "per_subject"
field that scripts/evaluate_holdout.py already saved in
reports/holdout_lda_results.json and reports/holdout_cnn_results.json. No model
is loaded or re-run, and the holdout split is not touched again.

Writes:
  reports/per_subject_holdout.json        the numbers and summary
  reports/per_subject_holdout.md          a table + plain-language summary
  reports/figures/holdout_per_subject.png grouped bar chart

What this can and cannot show. The validation-era pattern (subject 23 weakest,
subject 16 strongest) concerns validation subjects. Neither is a holdout
subject, so that pattern cannot "replicate" here by construction. What the
holdout subjects can show is (a) how large the between-subject spread is under
each model and (b) whether the two models rank the subjects the same way. With
three subjects, that is a description, not a statistical test.

Usage:
    python scripts/per_subject_holdout.py
    python scripts/per_subject_holdout.py --reports-dir path/to/reports
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

METRIC_KEYS = ("macro_f1", "macro_f1_score", "f1_macro", "f1")
SUBJECT_KEYS = ("subject", "subject_id", "id")

# Chart colours: categorical slots 1 and 2 of the validated reference palette
# (light surface; all checks pass, adjacent CVD delta-E 24.7).
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"
COLOR_LDA = "#2a78d6"
COLOR_CNN = "#eb6834"


def _as_float(value, where):
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict):
        for key in METRIC_KEYS:
            if key in value and isinstance(value[key], (int, float)):
                return float(value[key])
        raise KeyError(
            f"No macro-F1 value found for {where}. Keys present: {list(value.keys())}"
        )
    raise TypeError(f"Unexpected per-subject entry for {where}: {type(value)}")


def extract_per_subject(results, label):
    """Return {subject_id(str): macro_f1(float)} from a holdout results dict.

    Accepts the shapes a per-subject block commonly takes: {subject: number},
    {subject: {"macro_f1": number, ...}}, or a list of
    {"subject": id, "macro_f1": number, ...} rows.
    """
    if not isinstance(results, dict) or "per_subject" not in results:
        keys = list(results.keys()) if isinstance(results, dict) else type(results)
        raise KeyError(f"{label}: no 'per_subject' field. Top-level keys: {keys}")
    block = results["per_subject"]
    out = {}
    if isinstance(block, dict):
        for subject, value in block.items():
            out[str(subject)] = _as_float(value, f"{label} subject {subject}")
    elif isinstance(block, list):
        for i, row in enumerate(block):
            if not isinstance(row, dict):
                raise TypeError(f"{label}: per_subject[{i}] is {type(row)}, expected dict")
            subject = next((row[k] for k in SUBJECT_KEYS if k in row), None)
            if subject is None:
                raise KeyError(
                    f"{label}: per_subject[{i}] has no subject id. Keys: {list(row.keys())}"
                )
            out[str(subject)] = _as_float(row, f"{label} subject {subject}")
    else:
        raise TypeError(f"{label}: per_subject is {type(block)}, expected dict or list")
    if not out:
        raise ValueError(f"{label}: per_subject is empty")
    return out


def _sort_key(subject):
    return (0, int(subject)) if subject.lstrip("-").isdigit() else (1, subject)


def build_summary(lda, cnn):
    if set(lda) != set(cnn):
        raise ValueError(
            f"LDA and CNN cover different subjects: {sorted(lda)} vs {sorted(cnn)}"
        )
    subjects = sorted(lda, key=_sort_key)
    rows = [
        {
            "subject": s,
            "lda_macro_f1": lda[s],
            "cnn_macro_f1": cnn[s],
            "cnn_minus_lda": cnn[s] - lda[s],
        }
        for s in subjects
    ]
    order_lda = sorted(subjects, key=lambda s: lda[s], reverse=True)
    order_cnn = sorted(subjects, key=lambda s: cnn[s], reverse=True)
    return {
        "subjects": subjects,
        "rows": rows,
        "lda": {
            "strongest": order_lda[0],
            "weakest": order_lda[-1],
            "spread": max(lda.values()) - min(lda.values()),
            "order_best_to_worst": order_lda,
        },
        "cnn": {
            "strongest": order_cnn[0],
            "weakest": order_cnn[-1],
            "spread": max(cnn.values()) - min(cnn.values()),
            "order_best_to_worst": order_cnn,
        },
        "same_subject_ranking": order_lda == order_cnn,
        "subjects_where_cnn_higher": [s for s in subjects if cnn[s] > lda[s]],
    }


def render_markdown(summary):
    lines = [
        "# Per-subject holdout results",
        "",
        "Generated by `scripts/per_subject_holdout.py` from the `per_subject` fields in",
        "`holdout_lda_results.json` and `holdout_cnn_results.json`. Macro-F1 per holdout",
        "subject; no model was re-run.",
        "",
        "| Subject | LDA macro-F1 | CNN macro-F1 | CNN - LDA |",
        "|---|---:|---:|---:|",
    ]
    for r in summary["rows"]:
        lines.append(
            f"| {r['subject']} | {r['lda_macro_f1']:.4f} | {r['cnn_macro_f1']:.4f} "
            f"| {r['cnn_minus_lda']:+.4f} |"
        )
    lda, cnn = summary["lda"], summary["cnn"]
    n_higher = len(summary["subjects_where_cnn_higher"])
    n = len(summary["subjects"])
    lines += [
        "",
        f"- LDA: strongest subject {lda['strongest']}, weakest {lda['weakest']}, "
        f"spread (max - min) {lda['spread']:.4f}.",
        f"- CNN: strongest subject {cnn['strongest']}, weakest {cnn['weakest']}, "
        f"spread (max - min) {cnn['spread']:.4f}.",
        "- The two models "
        + ("rank the holdout subjects in the same order."
           if summary["same_subject_ranking"]
           else "rank the holdout subjects in a different order."),
        f"- The CNN scores higher than LDA on {n_higher} of {n} holdout subjects.",
        "",
        "With three subjects this describes the spread; it is not a significance test.",
        "",
    ]
    return "\n".join(lines)


def render_figure(summary, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    subjects = summary["subjects"]
    lda_vals = [r["lda_macro_f1"] for r in summary["rows"]]
    cnn_vals = [r["cnn_macro_f1"] for r in summary["rows"]]
    x = np.arange(len(subjects))
    width = 0.36

    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    # 1.5pt surface-coloured edge gives the 2px gap between adjacent fills.
    bars_lda = ax.bar(x - width / 2, lda_vals, width, color=COLOR_LDA,
                      edgecolor=SURFACE, linewidth=1.5, label="LDA (empirical priors)")
    bars_cnn = ax.bar(x + width / 2, cnn_vals, width, color=COLOR_CNN,
                      edgecolor=SURFACE, linewidth=1.5, label="CNN (lr = 3e-4)")
    for bars in (bars_lda, bars_cnn):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                    f"{b.get_height():.3f}", ha="center", va="bottom",
                    fontsize=8.5, color=INK_SECONDARY)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Subject {s}" for s in subjects], color=INK, fontsize=9.5)
    ax.set_ylabel("Holdout macro-F1", color=INK_SECONDARY, fontsize=9.5)
    ax.set_ylim(0, max(lda_vals + cnn_vals) * 1.18)
    ax.tick_params(axis="y", colors=INK_SECONDARY, labelsize=9, length=0)
    ax.tick_params(axis="x", length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_title("Holdout macro-F1 by subject", loc="left", color=INK,
                 fontsize=11.5, fontweight="bold", pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False,
              fontsize=9, labelcolor=INK_SECONDARY, handlelength=1.0,
              borderaxespad=0.2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reports-dir", type=Path, default=REPO_ROOT / "reports")
    args = parser.parse_args()
    reports = args.reports_dir

    with open(reports / "holdout_lda_results.json") as f:
        lda = extract_per_subject(json.load(f), "holdout_lda_results.json")
    with open(reports / "holdout_cnn_results.json") as f:
        cnn = extract_per_subject(json.load(f), "holdout_cnn_results.json")

    summary = build_summary(lda, cnn)
    markdown = render_markdown(summary)

    with open(reports / "per_subject_holdout.json", "w") as f:
        json.dump(summary, f, indent=2)
    (reports / "per_subject_holdout.md").write_text(markdown)
    render_figure(summary, reports / "figures" / "holdout_per_subject.png")

    print(markdown)
    print("Wrote reports/per_subject_holdout.json")
    print("Wrote reports/per_subject_holdout.md")
    print("Wrote reports/figures/holdout_per_subject.png")


if __name__ == "__main__":
    main()
