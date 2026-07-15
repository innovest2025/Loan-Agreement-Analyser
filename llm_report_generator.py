import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import requests
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


class ReportModelError(RuntimeError):
    pass


def _safe_text(value: Any) -> str:
    text = str(value or "")
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise ReportModelError("The model did not return valid JSON.")
        return json.loads(match.group(0))


def _compact_report(result: dict) -> dict:
    def compact_basis(report: dict) -> dict:
        return {
            "summary": report.get("summary", {}),
            "categories": [
                {
                    "name": c.get("name"),
                    "risk_percentage": c.get("risk_percentage"),
                    "clauses_flagged": c.get("clauses_flagged"),
                }
                for c in report.get("categories", [])
            ],
            "findings": [
                {
                    "category": r.get("category"),
                    "clause": r.get("clause"),
                    "severity": r.get("severity"),
                    "risk_side": r.get("risk_side"),
                    "impact": r.get("impact"),
                    "explanation": r.get("explanation"),
                    "matched_snippet": r.get("matched_snippet"),
                }
                for r in report.get("recommendations", [])
            ],
        }

    return {
        "document_name": result.get("source_name"),
        "combined": result.get("combined", {}).get("summary", {}),
        "legality": compact_basis(result.get("legality", {})),
        "rbi": compact_basis(result.get("rbi", {})),
        "rubric": compact_basis(result.get("rubric", {})),
    }


def _system_prompt() -> str:
    return """You are a plain-language loan contract report writer.

Your job is to explain VERIFIED rule-based analysis results to readers who may have no knowledge of finance, banking, law, RBI rules, or contracts.

Strict rules:
1. Never change, recalculate, or invent any score.
2. Never claim that a clause is illegal or compliant unless the supplied rule-based result says so.
3. Explain technical words immediately in simple language.
4. Use short sentences and practical examples.
5. Clearly distinguish borrower risk, lender risk, RBI compliance risk, and legal/enforceability risk.
6. Do not provide legal advice. Recommend professional review for important decisions.
7. Return valid JSON only.

Return this exact JSON structure:
{
  \"executive_summary\": \"...\",
  \"how_to_read_scores\": \"...\",
  \"fairness_explanation\": \"...\",
  \"sections\": {
    \"legality\": {
      \"overview\": \"...\",
      \"category_explanations\": [{\"category\": \"...\", \"explanation\": \"...\"}],
      \"finding_explanations\": [{\"clause\": \"...\", \"what_it_means\": \"...\", \"why_it_matters\": \"...\", \"simple_action\": \"...\"}]
    },
    \"rbi\": {
      \"overview\": \"...\",
      \"category_explanations\": [{\"category\": \"...\", \"explanation\": \"...\"}],
      \"finding_explanations\": [{\"clause\": \"...\", \"what_it_means\": \"...\", \"why_it_matters\": \"...\", \"simple_action\": \"...\"}]
    },
    \"rubric\": {
      \"overview\": \"...\",
      \"category_explanations\": [{\"category\": \"...\", \"explanation\": \"...\"}],
      \"finding_explanations\": [{\"clause\": \"...\", \"what_it_means\": \"...\", \"why_it_matters\": \"...\", \"simple_action\": \"...\"}]
    }
  },
  \"priority_actions\": [\"...\"],
  \"glossary\": [{\"term\": \"...\", \"meaning\": \"...\"}],
  \"limitations\": \"...\"
}"""


def _user_prompt(result: dict) -> str:
    return (
        "Create a detailed beginner-friendly report from this verified analysis. "
        "Preserve every number exactly. Explain categories with zero findings too, "
        "so the reader understands what was checked.\n\nANALYSIS JSON:\n"
        + json.dumps(_compact_report(result), ensure_ascii=False)
    )


def _call_ollama(result: dict) -> dict:
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    model = os.getenv("OLLAMA_REPORT_MODEL", "qwen2.5:3b")
    response = requests.post(
        f"{base_url}/api/chat",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": _system_prompt()},
                {"role": "user", "content": _user_prompt(result)},
            ],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.15},
        },
        timeout=int(
            os.getenv(
                "OLLAMA_TIMEOUT_SECONDS",
                "600",
            )
        ),
    )
    response.raise_for_status()
    return _extract_json(response.json()["message"]["content"])


def _call_openrouter(result: dict) -> dict:
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise ReportModelError("OPENROUTER_API_KEY is missing.")
    model = os.getenv("OPENROUTER_REPORT_MODEL", "qwen/qwen-2.5-7b-instruct")
    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": os.getenv("APP_PUBLIC_URL", "http://localhost:5000"),
            "X-Title": "Loan Contract Plain Language Report",
        },
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": _system_prompt()},
                {"role": "user", "content": _user_prompt(result)},
            ],
            "temperature": 0.15,
            "response_format": {"type": "json_object"},
        },
        timeout=int(os.getenv("OPENROUTER_TIMEOUT_SECONDS", "300")),
    )
    response.raise_for_status()
    return _extract_json(response.json()["choices"][0]["message"]["content"])


def _fallback_narrative(result: dict, error: str = "") -> dict:
    combined = result.get("combined", {}).get("summary", {})
    rubric = result.get("rubric", {}).get("summary", {})

    def basis(name: str) -> dict:
        report = result.get(name, {})
        summary = report.get("summary", {})
        return {
            "overview": (
                f"The {name.upper()} review produced a risk score of "
                f"{summary.get('risk_percentage', 0)}%. The reported level is "
                f"{summary.get('risk_level', 'Not available')}."
            ),
            "category_explanations": [
                {
                    "category": c.get("name", "Category"),
                    "explanation": (
                        f"This area was checked and received {c.get('risk_percentage', 0)}% "
                        f"risk, with {c.get('clauses_flagged', 0)} issue(s) detected."
                    ),
                }
                for c in report.get("categories", [])
            ],
            "finding_explanations": [
                {
                    "clause": f.get("clause", "Finding"),
                    "what_it_means": f.get("explanation", "This clause needs review."),
                    "why_it_matters": (
                        f"It affects the {f.get('risk_side', 'relevant')} side and added "
                        f"{f.get('impact', 0)} risk point(s)."
                    ),
                    "simple_action": "Ask the lender, borrower, or a qualified adviser to clarify and revise this wording.",
                }
                for f in report.get("recommendations", [])
            ],
        }

    return {
        "executive_summary": (
            f"The combined risk score is {combined.get('overall_combined_risk_pct', 0)}%. "
            f"The overall level is {combined.get('overall_status', 'not available')}."
        ),
        "how_to_read_scores": "A higher percentage means more issues were detected by the selected rule set. A score is a screening result, not a final legal decision.",
        "fairness_explanation": (
            f"Borrower risk is {rubric.get('borrower_risk_pct', 0)}% and lender risk is "
            f"{rubric.get('lender_risk_pct', 0)}%. The result is "
            f"{rubric.get('balance_status', 'not available')}."
        ),
        "sections": {"legality": basis("legality"), "rbi": basis("rbi"), "rubric": basis("rubric")},
        "priority_actions": [
            "Read every flagged clause together with the surrounding paragraphs.",
            "Ask for missing amounts, dates, interest rates, fees, and repayment details to be filled in.",
            "Obtain professional legal or financial advice before signing or enforcing the agreement.",
        ],
        "glossary": [
            {"term": "Borrower", "meaning": "The person or business receiving and repaying the loan."},
            {"term": "Lender", "meaning": "The person or institution providing the loan."},
            {"term": "RBI", "meaning": "The Reserve Bank of India, which regulates banks and many lending practices in India."},
            {"term": "Collateral", "meaning": "An asset promised as security for repayment of the loan."},
        ],
        "limitations": "This automated report is an initial screening tool and is not legal, financial, or regulatory advice." + (f" Model fallback reason: {error}" if error else ""),
    }


def generate_narrative(result: dict) -> tuple[dict, str]:
    provider = os.getenv("REPORT_LLM_PROVIDER", "auto").strip().lower()
    if provider == "auto":
        provider = "openrouter" if os.getenv("OPENROUTER_API_KEY", "").strip() else "ollama"
    try:
        if provider == "openrouter":
            return _call_openrouter(result), "OpenRouter"
        if provider == "ollama":
            return _call_ollama(result), "Ollama"
        if provider in {"none", "fallback"}:
            return _fallback_narrative(result), "Rule-based fallback"
        raise ReportModelError(f"Unsupported REPORT_LLM_PROVIDER: {provider}")
    except Exception as exc:
        if os.getenv("REPORT_LLM_REQUIRED", "false").lower() == "true":
            raise
        return _fallback_narrative(result, str(exc)), "Rule-based fallback"


def _styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"], fontSize=21, leading=26, textColor=colors.HexColor("#153E75"), alignment=TA_CENTER, spaceAfter=14))
    styles.add(ParagraphStyle(name="SectionTitle", parent=styles["Heading2"], fontSize=14, leading=18, textColor=colors.HexColor("#1E3A8A"), spaceBefore=10, spaceAfter=7))
    styles.add(ParagraphStyle(name="SubTitle", parent=styles["Heading3"], fontSize=11.5, leading=15, textColor=colors.HexColor("#334155"), spaceBefore=7, spaceAfter=4))
    styles.add(ParagraphStyle(name="BodySimple", parent=styles["BodyText"], fontSize=9.5, leading=14, textColor=colors.HexColor("#1F2937"), spaceAfter=7))
    styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=8, leading=11, textColor=colors.HexColor("#475569")))
    return styles


def create_plain_language_pdf(result: dict, output_path: Path) -> tuple[Path, str]:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    narrative, provider_label = generate_narrative(result)
    styles = _styles()
    doc = SimpleDocTemplate(str(output_path), pagesize=A4, rightMargin=17 * mm, leftMargin=17 * mm, topMargin=16 * mm, bottomMargin=16 * mm, title="Plain-Language Loan Contract Analysis", author="Loan Risk Console")
    story = [
        Paragraph("Plain-Language Loan Contract Analysis", styles["ReportTitle"]),
        Paragraph(f"Document: <b>{_safe_text(result.get('source_name'))}</b>", styles["BodySimple"]),
        Paragraph(f"Generated: {datetime.now().strftime('%d %B %Y, %I:%M %p')}", styles["Small"]),
        Paragraph(f"Explanation engine: {_safe_text(provider_label)}", styles["Small"]),
        Spacer(1, 8),
    ]

    combined = result.get("combined", {}).get("summary", {})
    rubric = result.get("rubric", {}).get("summary", {})
    summary_data = [
        ["Legality risk", f"{result.get('legality', {}).get('summary', {}).get('risk_percentage', 0)}%"],
        ["RBI risk", f"{result.get('rbi', {}).get('summary', {}).get('risk_percentage', 0)}%"],
        ["Rubric risk", f"{result.get('rubric', {}).get('summary', {}).get('risk_percentage', 0)}%"],
        ["Combined risk", f"{combined.get('overall_combined_risk_pct', 0)}%"],
        ["Borrower risk", f"{rubric.get('borrower_risk_pct', 0)}%"],
        ["Lender risk", f"{rubric.get('lender_risk_pct', 0)}%"],
        ["Fairness", str(rubric.get('balance_status', 'Not available'))],
    ]
    table = Table(summary_data, colWidths=[58 * mm, 92 * mm])
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E8EEF8")), ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")), ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 9), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("PADDING", (0, 0), (-1, -1), 6)]))
    story.append(table)
    story.extend([
        Paragraph("Executive Summary", styles["SectionTitle"]),
        Paragraph(_safe_text(narrative.get("executive_summary")), styles["BodySimple"]),
        Paragraph("How to Read the Scores", styles["SubTitle"]),
        Paragraph(_safe_text(narrative.get("how_to_read_scores")), styles["BodySimple"]),
        Paragraph("Borrower-Lender Fairness", styles["SubTitle"]),
        Paragraph(_safe_text(narrative.get("fairness_explanation")), styles["BodySimple"]),
    ])

    for key, title in [("legality", "Legality Review"), ("rbi", "RBI Review"), ("rubric", "Contract Fairness Rubric")]:
        section = narrative.get("sections", {}).get(key, {})
        story.extend([PageBreak(), Paragraph(title, styles["SectionTitle"]), Paragraph(_safe_text(section.get("overview")), styles["BodySimple"]), Paragraph("What Was Checked", styles["SubTitle"])])
        for item in section.get("category_explanations", []):
            story.append(Paragraph(f"<b>{_safe_text(item.get('category'))}:</b> {_safe_text(item.get('explanation'))}", styles["BodySimple"]))
        story.append(Paragraph("Important Findings", styles["SubTitle"]))
        findings = section.get("finding_explanations", [])
        if not findings:
            story.append(Paragraph("No clause-level issue was flagged in this section.", styles["BodySimple"]))
        for index, item in enumerate(findings, 1):
            story.extend([
                Paragraph(f"{index}. {_safe_text(item.get('clause'))}", styles["SubTitle"]),
                Paragraph(f"<b>What it means:</b> {_safe_text(item.get('what_it_means'))}", styles["BodySimple"]),
                Paragraph(f"<b>Why it matters:</b> {_safe_text(item.get('why_it_matters'))}", styles["BodySimple"]),
                Paragraph(f"<b>Simple action:</b> {_safe_text(item.get('simple_action'))}", styles["BodySimple"]),
            ])

    story.extend([PageBreak(), Paragraph("Priority Actions", styles["SectionTitle"])])
    for index, action in enumerate(narrative.get("priority_actions", []), 1):
        story.append(Paragraph(f"{index}. {_safe_text(action)}", styles["BodySimple"]))

    story.append(Paragraph("Simple Glossary", styles["SectionTitle"]))
    glossary_data = [["Term", "Simple meaning"]] + [[_safe_text(i.get("term")), _safe_text(i.get("meaning"))] for i in narrative.get("glossary", [])]
    glossary_table = Table(glossary_data, colWidths=[42 * mm, 108 * mm], repeatRows=1)
    glossary_table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")), ("FONTSIZE", (0, 0), (-1, -1), 8.5), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("PADDING", (0, 0), (-1, -1), 5)]))
    story.extend([glossary_table, Paragraph("Limitations and Disclaimer", styles["SectionTitle"]), Paragraph(_safe_text(narrative.get("limitations")), styles["BodySimple"]), Paragraph("This report is an automated screening aid. It does not replace advice from a lawyer, chartered accountant, banker, RBI compliance specialist, or other qualified professional.", styles["Small"])])
    doc.build(story)
    return output_path, provider_label