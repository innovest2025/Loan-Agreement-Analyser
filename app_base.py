import os
import re
import json
import uuid
from datetime import datetime
from pathlib import Path

from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename

from balanced_loan_scorer import SAMPLE_CONTRACT, _load_contract

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import textwrap


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "static" / "outputs"
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"txt", "pdf"}

RULE_FILES = {
    "legality": BASE_DIR / "legality_based_contract_scoring_rules.json",
    "rbi": BASE_DIR / "rbi_based_contract_scoring_rules.json",
    "rubric": BASE_DIR / "rubric.json",
}

app = Flask(__name__)
app.secret_key = "change-this-secret-key"
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024


# ─────────────────────────────────────────────────────────────
# BASIC HELPERS
# ─────────────────────────────────────────────────────────────

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: dict, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def risk_level_from_pct(pct: float) -> str:
    if pct <= 20:
        return "Low"
    if pct <= 40:
        return "Moderate"
    if pct <= 60:
        return "High"
    return "Severe"


def snippet(text: str, start: int, end: int, pad: int = 75) -> str:
    s = max(0, start - pad)
    e = min(len(text), end + pad)
    return "..." + text[s:e].replace("\n", " ").strip() + "..."


# ─────────────────────────────────────────────────────────────
# GENERIC JSON RULE SCORER
# Works for:
#   1. legality_based_contract_scoring_rules.json
#   2. rbi_based_contract_scoring_rules.json
#   3. rubric.json
# ─────────────────────────────────────────────────────────────

def score_rule_json(contract_text: str, rules: dict, label: str, source_name: str) -> dict:
    lower = contract_text.lower()
    metadata = rules.get("metadata", {})
    scoring_model = rules.get("scoring_model", {})
    total_max_points = (
        metadata.get("total_max_points")
        or scoring_model.get("total_max_points")
        or sum(int(c.get("max_points", 0)) for c in rules.get("rubric", []))
        or 100
    )

    categories = []
    total_risk_score = 0
    raw_total_risk_score = 0
    clauses_flagged = 0
    risk_by_side = {}
    side_max_points = {}
    side_risk_scores = {}
    recommendations = []

    for cat in rules.get("rubric", []):
        cat_name = cat.get("name", "Unnamed Category")
        cat_side = cat.get("side")
        cat_max = int(cat.get("max_points", 0))
        cat_raw = 0
        cat_flags = 0
        clause_reports = []

        if cat_side:
            side_max_points[cat_side] = side_max_points.get(cat_side, 0) + cat_max

        for clause in cat.get("clauses", []):
            found = False
            matched_text = None
            matched_pattern = None
            deduction_value = int(clause.get("deduction", clause.get("points", 0)))

            for pattern in clause.get("keywords", []):
                try:
                    m = re.search(pattern, lower, re.IGNORECASE | re.DOTALL)
                except re.error:
                    m = None

                if m:
                    found = True
                    matched_pattern = pattern
                    matched_text = snippet(contract_text, m.start(), m.end())
                    break

            deduction = deduction_value if found else 0
            if found:
                cat_raw += deduction
                cat_flags += 1
                clauses_flagged += 1
                risk_side = clause.get("risk_side") or cat_side or "general"
                risk_by_side[risk_side] = risk_by_side.get(risk_side, 0) + deduction

                recommendations.append({
                    "priority": 0,
                    "category": cat_name,
                    "clause": clause.get("name", "Unnamed Clause"),
                    "severity": clause.get("severity", "Low"),
                    "risk_side": risk_side,
                    "impact": deduction,
                    "explanation": clause.get("explanation", ""),
                    "matched_snippet": matched_text,
                })

            clause_reports.append({
                "name": clause.get("name", "Unnamed Clause"),
                "found": found,
                "severity": clause.get("severity", "Low"),
                "risk_side": clause.get("risk_side") or cat_side or "general",
                "deduction": deduction,
                "max_deduction": deduction_value,
                "explanation": clause.get("explanation", ""),
                "matched_pattern": matched_pattern,
                "matched_snippet": matched_text,
            })

        cat_score = min(cat_raw, cat_max) if cat_max else cat_raw
        raw_total_risk_score += cat_raw
        total_risk_score += cat_score

        if cat_side:
            side_risk_scores[cat_side] = side_risk_scores.get(cat_side, 0) + cat_score

        categories.append({
            "name": cat_name,
            "side": cat_side,
            "risk_score": cat_score,
            "raw_risk_score": cat_raw,
            "max_points": cat_max,
            "risk_percentage": round((cat_score / cat_max) * 100, 1) if cat_max else 0.0,
            "clauses_flagged": cat_flags,
            "clauses": clause_reports,
        })

    risk_percentage = round((total_risk_score / total_max_points) * 100, 1) if total_max_points else 0.0

    severity_order = {"Critical": 0, "High": 1, "Medium": 2, "Moderate": 2, "Low": 3, "Minor": 4}
    recommendations.sort(key=lambda r: (severity_order.get(r["severity"], 9), -r["impact"]))
    for i, rec in enumerate(recommendations, start=1):
        rec["priority"] = i

    summary = {
        "label": label,
        "source_file": source_name,
        "total_risk_score": total_risk_score,
        "raw_total_risk_score": raw_total_risk_score,
        "max_score": total_max_points,
        "risk_percentage": risk_percentage,
        "risk_level": risk_level_from_pct(risk_percentage),
        "clauses_flagged": clauses_flagged,
        "risk_by_side": risk_by_side,
    }

    # Extra side-aware summary for the main rubric JSON.
    if side_risk_scores:
        side_percentages = {}
        for side, score in side_risk_scores.items():
            max_points = side_max_points.get(side, 100) or 100
            side_percentages[side] = round((score / max_points) * 100, 1)

        lender_pct = side_percentages.get("lender", 0.0)
        borrower_pct = side_percentages.get("borrower", 0.0)
        signed_gap = round(borrower_pct - lender_pct, 1)
        summary["side_risk_scores"] = side_risk_scores
        summary["side_max_points"] = side_max_points
        summary["side_risk_percentages"] = side_percentages
        summary["lender_risk_pct"] = lender_pct
        summary["borrower_risk_pct"] = borrower_pct
        summary["signed_gap_pct"] = signed_gap
        summary["balanced_gap_pct"] = abs(signed_gap)
        summary["balance_status"] = (
            "Balanced" if abs(signed_gap) < 5
            else "Borrower-side risk is higher" if signed_gap > 0
            else "Lender-side risk is higher"
        )

    return {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "source_json_title": metadata.get("title", label),
            "scorer_version": "4.0.0",
        },
        "summary": summary,
        "categories": categories,
        "recommendations": recommendations,
    }


# ─────────────────────────────────────────────────────────────
# COMBINED SUMMARY FROM THREE SEPARATE REPORTS
# ─────────────────────────────────────────────────────────────

def build_combined_report(legality_report: dict, rbi_report: dict, rubric_report: dict, source_name: str) -> dict:
    legality_pct = legality_report["summary"]["risk_percentage"]
    rbi_pct = rbi_report["summary"]["risk_percentage"]
    rubric_pct = rubric_report["summary"]["risk_percentage"]

    overall = round((legality_pct + rbi_pct + rubric_pct) / 3, 1)

    return {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "source_file": source_name,
            "scorer_version": "4.0.0",
            "report_note": "This is only a summary. Separate reports are generated for Legality, RBI, and Rubric.",
        },
        "summary": {
            "legality_risk_pct": legality_pct,
            "rbi_risk_pct": rbi_pct,
            "rubric_risk_pct": rubric_pct,
            "overall_combined_risk_pct": overall,
            "overall_status": risk_level_from_pct(overall),
        },
        "report_files": {
            "legality": "legality_report.json",
            "rbi": "rbi_report.json",
            "rubric": "rubric_report.json",
        },
        "top_findings": {
            "legality": legality_report.get("recommendations", [])[:5],
            "rbi": rbi_report.get("recommendations", [])[:5],
            "rubric": rubric_report.get("recommendations", [])[:5],
        },
    }


# ─────────────────────────────────────────────────────────────
# GRAPHING: THREE REPORT GRAPHS ONLY
# ─────────────────────────────────────────────────────────────

def _clean_label(label: str, width: int = 18) -> str:
    return "\n".join(textwrap.wrap(label, width=width))


def plot_report_categories(report: dict, path: Path, title: str) -> None:
    categories = report.get("categories", [])
    names = [c["name"] for c in categories]
    values = [c["risk_percentage"] for c in categories]
    y = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(12, max(5, len(names) * 0.48)), facecolor="#f9f8f5")
    colors = []
    for v in values:
        if v <= 20:
            colors.append("#2ecc71")
        elif v <= 40:
            colors.append("#f1c40f")
        elif v <= 60:
            colors.append("#e67e22")
        else:
            colors.append("#e74c3c")

    ax.barh(y, values, color=colors, alpha=0.88, edgecolor="white")
    ax.set_yticks(y)
    ax.set_yticklabels([_clean_label(n, 22) for n in names], fontsize=8)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Risk %")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    for i, v in enumerate(values):
        ax.text(v + 1, i, f"{v}%", va="center", fontsize=8)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#f9f8f5")
    plt.close()


def plot_rubric_signed_gauge(report: dict, path: Path) -> None:
    summary = report["summary"]
    lender = float(summary.get("lender_risk_pct", 0))
    borrower = float(summary.get("borrower_risk_pct", 0))
    signed_gap = borrower - lender

    VIOLET = "#7F00FF"
    INDIGO = "#4B0082"
    BLUE = "#0057FF"
    GREEN = "#00A651"
    YELLOW = "#FFD400"
    ORANGE = "#FF7F00"
    RED = "#D71920"

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), facecolor="#f9f8f5")

    ax = axes[0]
    values = [borrower, -lender]
    labels = ["Borrower\nPositive", "Lender\nNegative"]
    colors = [BLUE if borrower < 40 else INDIGO if borrower < 70 else VIOLET,
              YELLOW if lender < 40 else ORANGE if lender < 70 else RED]
    x = np.arange(2)
    bars = ax.bar(x, values, color=colors, width=0.45, edgecolor="white")
    ax.axhline(0, color=GREEN, lw=2, linestyle="--", label="Balanced zero")
    limit = max(abs(v) for v in values + [10]) * 1.25
    ax.set_ylim(-limit, limit)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Rubric: Borrower (+) vs Lender (-)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Signed Risk %")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(fontsize=8)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width()/2, v + (2 if v >= 0 else -2), f"{v:.1f}%",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=9, fontweight="bold")
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)

    ax = axes[1]
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Signed VIBGYOR Gauge", fontsize=12, fontweight="bold")

    # Positive side on LEFT: VIB. Green in middle. Negative side on RIGHT: YOR.
    gauge_colors = [VIOLET, INDIGO, BLUE, GREEN, YELLOW, ORANGE, RED]
    zones = np.linspace(0, 1, len(gauge_colors) + 1)
    for i, color in enumerate(gauge_colors):
        t0 = np.pi * (1 - zones[i + 1])
        t1 = np.pi * (1 - zones[i])
        t = np.linspace(t1, t0, 80)
        xs = np.concatenate([np.cos(t), 0.55 * np.cos(t[::-1])])
        ys = np.concatenate([np.sin(t), 0.55 * np.sin(t[::-1])])
        ax.fill(xs, ys, color=color, alpha=0.88, zorder=1)

    # Inverted mapping: borrower positive goes left, lender negative goes right.
    needle_position = np.clip(-(signed_gap / 80), -1, 1)
    angle = np.pi / 2 - needle_position * np.pi / 2
    ax.annotate("", xy=(0.78 * np.cos(angle), 0.78 * np.sin(angle)), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="#1a1917", lw=2.7, mutation_scale=18))
    ax.add_patch(plt.Circle((0, 0), 0.07, color="#1a1917", zorder=6))
    ax.text(-1.05, -0.14, "Positive\nBorrower\nVIB", ha="center", fontsize=8, color=VIOLET, fontweight="bold")
    ax.text(0, -0.14, "Balanced\nG", ha="center", fontsize=8, color=GREEN, fontweight="bold")
    ax.text(1.05, -0.14, "Negative\nLender\nYOR", ha="center", fontsize=8, color=RED, fontweight="bold")
    ax.text(0, -0.42, f"Borrower - Lender = {signed_gap:.1f}%", ha="center", fontsize=11, fontweight="bold")
    ax.text(0, -0.60, summary.get("balance_status", ""), ha="center", fontsize=9, color="#555")
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-0.75, 1.15)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#f9f8f5")
    plt.close()


# ─────────────────────────────────────────────────────────────
# MAIN ANALYSIS PIPELINE
# ─────────────────────────────────────────────────────────────

def analyze_contract(contract_text: str, original_name: str):
    run_id = uuid.uuid4().hex[:10]

    legality_rules = load_json(RULE_FILES["legality"])
    rbi_rules = load_json(RULE_FILES["rbi"])
    rubric_rules = load_json(RULE_FILES["rubric"])

    legality_report = score_rule_json(contract_text, legality_rules, "Legality", original_name)
    rbi_report = score_rule_json(contract_text, rbi_rules, "RBI", original_name)
    rubric_report = score_rule_json(contract_text, rubric_rules, "Rubric", original_name)
    combined_report = build_combined_report(legality_report, rbi_report, rubric_report, original_name)

    report_paths = {
        "legality": OUTPUT_DIR / f"legality_report_{run_id}.json",
        "rbi": OUTPUT_DIR / f"rbi_report_{run_id}.json",
        "rubric": OUTPUT_DIR / f"rubric_report_{run_id}.json",
        "combined": OUTPUT_DIR / f"combined_report_{run_id}.json",
    }
    save_json(legality_report, report_paths["legality"])
    save_json(rbi_report, report_paths["rbi"])
    save_json(rubric_report, report_paths["rubric"])
    save_json(combined_report, report_paths["combined"])

    graph_paths = {
        "legality": OUTPUT_DIR / f"graph_legality_{run_id}.png",
        "rbi": OUTPUT_DIR / f"graph_rbi_{run_id}.png",
        "rubric": OUTPUT_DIR / f"graph_rubric_{run_id}.png",
    }
    plot_report_categories(legality_report, graph_paths["legality"], "Legality Report - Category Risk")
    plot_report_categories(rbi_report, graph_paths["rbi"], "RBI Report - Category Risk")
    plot_rubric_signed_gauge(rubric_report, graph_paths["rubric"])

    return {
        "source_name": original_name,
        "run_id": run_id,
        "legality": legality_report,
        "rbi": rbi_report,
        "rubric": rubric_report,
        "combined": combined_report,
        "reports": [
            {"key": "legality", "title": "Legality", "data": legality_report},
            {"key": "rbi", "title": "RBI", "data": rbi_report},
            {"key": "rubric", "title": "Rubric", "data": rubric_report},
        ],
        "graphs": {
            "legality": url_for("static", filename=f"outputs/graph_legality_{run_id}.png"),
            "rbi": url_for("static", filename=f"outputs/graph_rbi_{run_id}.png"),
            "rubric": url_for("static", filename=f"outputs/graph_rubric_{run_id}.png"),
        },
        "downloads": {
            "legality": url_for("static", filename=f"outputs/legality_report_{run_id}.json"),
            "rbi": url_for("static", filename=f"outputs/rbi_report_{run_id}.json"),
            "rubric": url_for("static", filename=f"outputs/rubric_report_{run_id}.json"),
            "combined": url_for("static", filename=f"outputs/combined_report_{run_id}.json"),
        },
    }


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        use_sample = request.form.get("use_sample") == "yes"

        try:
            if use_sample:
                contract_text = SAMPLE_CONTRACT
                original_name = "Built-in sample contract"
            else:
                uploaded_file = request.files.get("contract_file")
                if not uploaded_file or uploaded_file.filename == "":
                    flash("Please upload a .txt or .pdf loan agreement.")
                    return redirect(url_for("index"))

                if not allowed_file(uploaded_file.filename):
                    flash("Only .txt and .pdf files are supported.")
                    return redirect(url_for("index"))

                safe_name = secure_filename(uploaded_file.filename)
                saved_path = UPLOAD_DIR / f"{uuid.uuid4().hex[:10]}_{safe_name}"
                uploaded_file.save(saved_path)
                contract_text = _load_contract(str(saved_path))
                original_name = safe_name

                if not contract_text.strip():
                    flash("The uploaded document did not contain readable text.")
                    return redirect(url_for("index"))

            result = analyze_contract(contract_text, original_name)
        except Exception as exc:
            flash(f"Analysis failed: {exc}")
            return redirect(url_for("index"))

    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(debug=True)
