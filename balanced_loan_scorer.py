"""
Balanced Loan Agreement Scorer  —  FULLY SELF-CONTAINED
========================================================
No imports of loan_contract_scorer or loan_risk_scorer needed.
Drop this single file anywhere and run:  python balanced_loan_scorer.py

Requirements:  pip install matplotlib

JSON flow
---------
  run_lender_scorer()   reads rubric.json (or exports built-in)
                        writes lender_report.json

  run_borrower_scorer() writes borrower_report.json

  run_balanced_scorer() reads lender_report.json + borrower_report.json
                        writes balanced_report.json

Three console output sets + three PNG graphs are produced.

Usage
-----
  python balanced_loan_scorer.py                        # built-in sample
  python balanced_loan_scorer.py contract.txt
  python balanced_loan_scorer.py contract.pdf
  python balanced_loan_scorer.py contract.txt --rubric my_rubric.json
"""

import re
import sys
import os
import json
import textwrap
import argparse
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ═══════════════════════════════════════════════════════════════
# BUILT-IN SAMPLE CONTRACT
# ═══════════════════════════════════════════════════════════════

SAMPLE_CONTRACT = """
LOAN AGREEMENT - State of Alabama

BACKGROUND:
This Loan Agreement is entered into by and between the Borrower and the Lender.
The Borrower owes the Lender $2 (two US dollars) with interest on the unpaid Loan
at the rate of 50% per annum.

I. LOAN ACKNOWLEDGEMENT.
1. The Borrower agrees and acknowledges that they owe the Lender an amount equal to
the Loan.

II. OWING PARTY REPRESENTATION AND WARRANTY.
2. The Borrower hereby represents and warrants that this Agreement and the payment
plan have been developed in a manner that the Borrower reasonably believes they can
pay the Lender without further interruption notwithstanding an additional change in
circumstances.

III. PAYMENT PLAN.
3. A payment of $2 will be surrendered to the Lender annually.
4. The Borrower will continue payments until the Due Date, at which point the Borrower
will be required to pay a balloon payment of $2, which constitutes the remaining
balance of the Principal and accrued interest due on the Loan.

IV. METHOD OF PAYMENT.
5. Payments shall be made to the Lender via Cash.
6. The Borrower will make payments using this method unless prior written approval
from the Lender allows otherwise.

V. EARLY PAYOFF.
8. Should the Borrower choose to pay off any remaining amount due, in full, before the
Due Date, the Borrower will face an early payment penalty as follows: ________

VI. SECURITY.
9. This Loan Agreement is secured by the following collateral: ________
10. Until this Loan is paid in full, Borrower grants Lender a security interest in
the Collateral. Borrower agrees to list Lender as a lender on the title of the Security.
11. The Borrower shall bear the responsibility for ensuring all necessary steps are
taken to register or record the collateral. Failure to properly register or record the
real estate collateral may constitute an event of default.
12. If Borrower defaults and does not make payment for seven (7) days after it is
demanded by Lender, the Collateral will revert to Lender and all rights in the
ownership of such Collateral will belong to Lender.

VII. LATE FEES.
13. If Lender has not received the full amount of any installment within 7 calendar
days after the date it is due, Lender may assess a late charge of $2 for each day
the payment remains outstanding.

VIII. DEFAULT.
14. The following events constitute default:
a) Borrower's failure to pay the Principal Sum or accrued interest when due;
b) Borrower's insolvency;
c) Borrower's death, incompetency, liquidation, or dissolution;
d) Borrower's making of a general assignment for the benefit of creditors;
e) Borrower's filing of any bankruptcy proceedings;
f) Any application for the appointment of a receiver for Borrower;
g) Borrower's misrepresentation to Lender.

X. RELEASE AND INDEMNIFICATION.
15. The Borrower hereby releases any claims against the Lender related to the Loan
as of the date of this Agreement.

XI. ACCELERATION UPON BREACH.
16. In the event that the Borrower fails to make any payments in accordance with the
Plan, upon reaching 30 calendar days after the failure, the Lender can request that
the full amount of the Loan shall come immediately due and payable, at the Lender's
discretion.

XII. ASSIGNMENT.
17. The Lender may only assign this Agreement with written notice to the Borrower
and if the Borrower agrees to the Assignment.

XIII. NO MODIFICATION UNLESS IN WRITING.
18. No modification of this Agreement shall be valid unless in writing and agreed
upon by both Parties.

XIV. APPLICABLE LAW.
19. This Loan Agreement shall be governed by and construed in accordance with the
laws of the State of Alabama and subject to the exclusive jurisdiction of the federal
and state courts located in Alabama.

XV. SEVERABILITY.
20. In the event any provision of this Agreement is held to be invalid, illegal, or
unenforceable, the Parties agree that such provision shall be deemed struck and the
remainder of the Agreement shall be enforced as if the struck provision were never
included.
"""


# ═══════════════════════════════════════════════════════════════
# LENDER DATA MODELS
# ═══════════════════════════════════════════════════════════════

@dataclass
class LClause:
    name: str
    keywords: list
    deduction: int
    severity: str
    explanation: str
    found: bool = False
    matched_text: Optional[str] = None


@dataclass
class LCategory:
    name: str
    max_points: int
    clauses: list = field(default_factory=list)

    @property
    def deducted(self):
        return min(sum(c.deduction for c in self.clauses if c.found), self.max_points)

    @property
    def score(self):
        return self.max_points - self.deducted

    @property
    def found_clauses(self):
        return [c for c in self.clauses if c.found]


# ═══════════════════════════════════════════════════════════════
# BORROWER DATA MODELS
# ═══════════════════════════════════════════════════════════════

@dataclass
class BClause:
    name: str
    keywords: list
    points: int
    severity: str
    explanation: str
    found: bool = False
    matched_text: Optional[str] = None


@dataclass
class BCategory:
    name: str
    max_points: int
    clauses: list = field(default_factory=list)

    @property
    def scored(self):
        return min(sum(c.points for c in self.clauses if c.found), self.max_points)

    @property
    def found_clauses(self):
        return [c for c in self.clauses if c.found]


# ═══════════════════════════════════════════════════════════════
# LENDER RUBRIC  (verbatim from loan_contract_scorer.py)
# ═══════════════════════════════════════════════════════════════

def _build_lender_rubric():
    return [
        LCategory(name="Assignment Rights", max_points=20, clauses=[
            LClause(
                name="Borrower consent required for assignment",
                keywords=[
                    r"assign.{0,60}(written notice|borrower agree|consent)",
                    r"(only assign|may only assign).{0,80}borrower",
                    r"borrower.{0,60}agrees? to the assignment",
                ],
                deduction=20, severity="High",
                explanation="Lender requires borrower's written consent to transfer the loan. This severely restricts liquidity and exit options for the lender.",
            ),
        ]),
        LCategory(name="Default & Enforcement", max_points=25, clauses=[
            LClause(
                name="Extended cure / delay before acceleration",
                keywords=[
                    r"(30|thirty)\s*(calendar\s*)?days.{0,80}(acceleration|full amount|immediately due)",
                    r"(30|thirty)\s*(calendar\s*)?days.{0,60}(failure|missed)",
                    r"acceleration.{0,80}(30|thirty)\s*(calendar\s*)?days",
                ],
                deduction=9, severity="Medium",
                explanation="Lender must wait 30 days after a missed payment before accelerating the full loan balance. Delays recovery in deteriorating situations.",
            ),
            LClause(
                name="No cross-default provision",
                keywords=[
                    r"cross.?default",
                    r"default.{0,60}other.{0,40}(loan|obligation|agreement)",
                ],
                deduction=5, severity="Low",
                explanation="No cross-default clause detected. Lender cannot trigger default here if borrower defaults on other obligations.",
            ),
            LClause(
                name="No cross-acceleration provision",
                keywords=[r"cross.?accelerat"],
                deduction=5, severity="Low",
                explanation="No cross-acceleration clause. Lender cannot accelerate this loan based on acceleration events in the borrower's other debt.",
            ),
        ]),
        LCategory(name="Repayment Terms", max_points=20, clauses=[
            LClause(
                name="Early payoff penalty undefined / blank",
                keywords=[
                    r"early.{0,30}(pay.?off|payment|repay).{0,60}penalty.{0,60}(_{4,}|tbd|n/?a|none|not specified)",
                    r"penalty.{0,30}(_{4,}|as follows\s*:\s*_{4,})",
                    r"early payment penalty.{0,40}(_{4,}|\[\s*\]|tbd)",
                ],
                deduction=8, severity="Medium",
                explanation="The early payment penalty field is blank. Borrower can repay at any time with no make-whole or yield-maintenance payment to the lender.",
            ),
            LClause(
                name="Prepayment right with no premium",
                keywords=[
                    r"prepay.{0,60}(without|no).{0,30}(penalty|premium|fee)",
                    r"(right|option).{0,40}prepay.{0,40}without",
                ],
                deduction=6, severity="Low",
                explanation="Borrower can prepay the loan without any penalty or premium, depriving the lender of expected interest income.",
            ),
            LClause(
                name="Borrower-only warranty on repayment ability",
                keywords=[
                    r"borrower.{0,60}(reasonably believes|represents? and warrants?).{0,80}(pay|repay)",
                    r"(represents?|warrants?).{0,80}(able to pay|without.{0,20}interruption)",
                ],
                deduction=4, severity="Low",
                explanation="Only the borrower provides a representation on repayment ability with no lender verification right or financial covenant attached.",
            ),
        ]),
        LCategory(name="Security & Collateral", max_points=20, clauses=[
            LClause(
                name="Borrower solely responsible for collateral registration",
                keywords=[
                    r"borrower.{0,80}(bear|bears|responsible).{0,60}(registr|record)",
                    r"borrower shall bear.{0,60}responsib",
                ],
                deduction=5, severity="Low",
                explanation="Borrower alone is responsible for registering collateral. If not done, lender's security interest may be unperfected.",
            ),
            LClause(
                name="Collateral undefined / blank",
                keywords=[
                    r"collateral.{0,30}(_{4,}|\[\s*\]|tbd|not specified)",
                    r"secured by.{0,30}(_{4,}|\[\s*\])",
                    r'following collateral.{0,20}("collateral"\s*)?[\s:]*_{4,}',
                ],
                deduction=4, severity="Low",
                explanation="The collateral is not specified. An executed agreement without defined collateral leaves the lender's security interest unenforceable.",
            ),
            LClause(
                name="Limited recourse / non-recourse language",
                keywords=[
                    r"non.?recourse",
                    r"limited\s+recourse",
                    r"lender.{0,60}(only|solely).{0,40}collateral.{0,60}(not|no).{0,40}(personal|borrower)",
                ],
                deduction=8, severity="Medium",
                explanation="Lender can only pursue collateral and not the borrower personally for any shortfall after enforcement.",
            ),
        ]),
        LCategory(name="Liability & Indemnity", max_points=15, clauses=[
            LClause(
                name="One-sided borrower release without reciprocal lender indemnity",
                keywords=[
                    r"borrower.{0,60}releases?.{0,60}(any|all).{0,40}claims?.{0,60}(lender|against)",
                    r"release.{0,60}claims?.{0,60}lender.{0,60}related to.{0,60}loan",
                ],
                deduction=7, severity="Low",
                explanation="Borrower releases claims against lender, but there is no reciprocal indemnity protecting the lender from future loan-administration claims.",
            ),
            LClause(
                name="Lender liability clause present",
                keywords=[
                    r"lender.{0,60}liable.{0,60}(operation|management|interference)",
                    r"lender liability",
                ],
                deduction=8, severity="Medium",
                explanation="Explicit lender liability language found. Lender exposed to claims if it interferes too much in borrower's operations.",
            ),
        ]),
        LCategory(name="Interest Rate Protections", max_points=10, clauses=[
            LClause(
                name="Usury savings clause that auto-reduces rate",
                keywords=[
                    r"usury.{0,80}(reduce|adjust|limit|exceed)",
                    r"exceed.{0,60}(maximum|permitted|legal).{0,30}rate.{0,60}(reduce|adjust|limit)",
                ],
                deduction=4, severity="Low",
                explanation="Usury savings clause automatically reduces the interest rate if it exceeds legal limits, potentially cutting lender's returns.",
            ),
            LClause(
                name="Interest rate cap",
                keywords=[
                    r"interest.{0,30}(cap|ceiling|maximum rate|shall not exceed)",
                    r"rate.{0,20}(capped|shall not exceed).{0,30}%",
                ],
                deduction=6, severity="Medium",
                explanation="The agreement caps the interest rate, limiting the lender's upside on variable-rate or penalty-interest scenarios.",
            ),
        ]),
        LCategory(name="Modification & Governing Law", max_points=10, clauses=[
            LClause(
                name="Modification requires both-party consent",
                keywords=[
                    r"modification.{0,60}(both|two).{0,20}part(y|ies)",
                    r"agreed upon by both parties",
                    r"no modification.{0,60}(valid|binding).{0,60}(both|agreed)",
                ],
                deduction=3, severity="Low",
                explanation="Any modification needs borrower's agreement. Lender cannot unilaterally update terms even when borrower defaults or conditions change.",
            ),
            LClause(
                name="Jurisdiction restricted to one state",
                keywords=[
                    r"exclusive jurisdiction.{0,60}(state of|courts.{0,30}in)",
                    r"governed by.{0,60}laws of the state of",
                ],
                deduction=3, severity="Low",
                explanation="Agreement locked to a single jurisdiction. If that state has strong borrower-protection laws it limits lender's enforcement options.",
            ),
        ]),
    ]


# ═══════════════════════════════════════════════════════════════
# BORROWER RUBRIC  (verbatim from loan_risk_scorer.py)
# ═══════════════════════════════════════════════════════════════

def _build_borrower_rubric():
    return [
        BCategory(name="Cost & Interest", max_points=30, clauses=[
            BClause(
                name="Predatory interest rate",
                keywords=[
                    r"interest.{0,30}(\d{2,})\s*%\s*per\s*ann",
                    r"(\d{2,})\s*%\s*per\s*ann.{0,30}interest",
                ],
                points=20, severity="Critical",
                explanation="Interest rate is extremely high. Rates above 20% p.a. are considered predatory in most jurisdictions and can quickly make the loan unrepayable.",
            ),
            BClause(
                name="Late fee - daily accrual, no cap",
                keywords=[
                    r"late\s+charg.{0,60}(each|per)\s+day",
                    r"(each|per)\s+day.{0,60}(payment|outstanding).{0,40}(late|fee|charge)",
                ],
                points=8, severity="Significant",
                explanation="Late charges accrue every calendar day with no stated ceiling. On a small principal, daily fees can rapidly exceed the loan itself.",
            ),
            BClause(
                name="Early repayment penalty",
                keywords=[
                    r"(early.{0,20}pay|prepay).{0,50}(penalty|fee|charge)",
                    r"pay.{0,30}(before|prior to).{0,60}(penalty|fee)",
                ],
                points=5, severity="Moderate",
                explanation="A prepayment penalty is imposed if the borrower attempts to pay off the loan early, preventing refinancing to better terms.",
            ),
            BClause(
                name="Capitalization of interest",
                keywords=[
                    r"capitaliz.{0,40}interest",
                    r"interest.{0,40}added.{0,30}principal",
                    r"unpaid.{0,20}interest.{0,40}(principal|balance)",
                ],
                points=15, severity="Critical",
                explanation="Unpaid interest is added to principal, causing future interest to compound on an ever-growing base - creating a debt spiral.",
            ),
        ]),
        BCategory(name="Payment Structure", max_points=15, clauses=[
            BClause(
                name="Balloon payment at end of term",
                keywords=[
                    r"balloon\s+payment",
                    r"remaining\s+balance.{0,60}(due|payable).{0,30}(date|term|end)",
                ],
                points=7, severity="Significant",
                explanation="A large lump-sum of remaining principal and accrued interest falls due at the end of term.",
            ),
            BClause(
                name="Payment method locked - no flexibility",
                keywords=[
                    r"payments? shall be made.{0,40}(cash|wire|check)",
                    r"(only|solely).{0,30}method.{0,60}(prior written|written approval)",
                ],
                points=3, severity="Minor",
                explanation="The payment method is fixed and can only be changed with prior written lender approval.",
            ),
        ]),
        BCategory(name="Default & Acceleration", max_points=25, clauses=[
            BClause(
                name="Acceleration clause - full balance on default",
                keywords=[
                    r"(full\s+amount|entire.{0,20}(balance|loan)).{0,60}(immediately\s+due|immediately\s+payable)",
                    r"acceleration.{0,80}(lender.{0,20}discretion|immediately)",
                    r"lender\s+can\s+request.{0,40}full\s+amount.{0,40}(due|payable)",
                ],
                points=15, severity="Critical",
                explanation="Any default event entitles the lender to demand the entire remaining balance immediately, at their sole discretion.",
            ),
            BClause(
                name="Broad default events - death, insolvency, bankruptcy",
                keywords=[
                    r"(insolvency|bankruptcy|dissolution|incompetency).{0,80}(default|constitute)",
                    r"default.{0,80}(insolvency|bankruptcy|dissolution|incompetency)",
                    r"(death|incompetency).{0,60}(default|event)",
                ],
                points=9, severity="Significant",
                explanation="Default is triggered by events including insolvency, death, or receiver appointment - many outside the borrower's direct control.",
            ),
            BClause(
                name="No cure period before acceleration",
                keywords=[
                    r"(30|thirty)\s*(calendar\s*)?days.{0,80}(full\s+amount|immediately\s+due|acceleration)",
                    r"(7|seven)\s*(calendar\s*)?days.{0,60}(demanded|default|revert)",
                ],
                points=6, severity="Significant",
                explanation="The borrower has no meaningful grace period to remedy a missed payment before acceleration or collateral seizure.",
            ),
        ]),
        BCategory(name="Collateral & Security", max_points=20, clauses=[
            BClause(
                name="Collateral seizure - automatic on short notice",
                keywords=[
                    r"collateral.{0,80}(revert|belong).{0,30}lender",
                    r"(revert|ownership).{0,40}lender.{0,60}(default|demanded)",
                    r"rights.{0,30}ownership.{0,40}(collateral|security).{0,40}lender",
                ],
                points=13, severity="Critical",
                explanation="After default and 7-day demand, all collateral ownership automatically reverts to the lender with no court process stated.",
            ),
            BClause(
                name="Borrower solely responsible for collateral registration",
                keywords=[
                    r"borrower.{0,80}(bear|bears|responsible).{0,60}(registr|record)",
                    r"borrower shall bear.{0,60}responsib",
                    r"failure.{0,40}(register|record).{0,60}(default|event)",
                ],
                points=3, severity="Moderate",
                explanation="The borrower alone must register collateral with authorities. Failure to do so is itself an event of default.",
            ),
            BClause(
                name="Security interest - lender on title",
                keywords=[
                    r"security\s+interest.{0,60}collateral",
                    r"list\s+lender.{0,60}(title|security)",
                    r"lender.{0,30}(lien|security\s+interest)",
                ],
                points=5, severity="Moderate",
                explanation="The lender holds a perfected security interest and is listed on the asset title, enabling seizure on default without a court judgment.",
            ),
        ]),
        BCategory(name="Borrower Rights & Protections", max_points=15, clauses=[
            BClause(
                name="Release of claims at signing",
                keywords=[
                    r"borrower.{0,60}releases?.{0,60}(any|all).{0,40}claims?.{0,60}(lender|against)",
                    r"release.{0,30}claims?.{0,60}lender.{0,60}related to.{0,60}loan",
                ],
                points=3, severity="Significant",
                explanation="The borrower releases all claims against the lender from the date of signing - before any wrongdoing could even occur.",
            ),
            BClause(
                name="No modification right - lender controls terms",
                keywords=[
                    r"no\s+modification.{0,60}(valid|binding).{0,60}(writing|both\s+parties)",
                    r"modification.{0,60}agreed\s+upon\s+by\s+both",
                ],
                points=2, severity="Minor",
                explanation="Any change requires written consent of both parties. In practice the lender can simply refuse any renegotiation request.",
            ),
            BClause(
                name="One-sided borrower warranty on repayment ability",
                keywords=[
                    r"borrower.{0,60}(reasonably believes|represents? and warrants?).{0,80}(pay|repay)",
                    r"(represents?|warrants?).{0,80}(able to pay|without.{0,20}interruption)",
                ],
                points=4, severity="Moderate",
                explanation="The borrower must warrant repayment ability with no corresponding lender obligation - one-sided risk.",
            ),
        ]),
        BCategory(name="Legal & Structural", max_points=10, clauses=[
            BClause(
                name="Exclusive jurisdiction - single state, lender-chosen",
                keywords=[
                    r"exclusive\s+jurisdiction.{0,60}(state of|courts.{0,30}in)",
                    r"governed by.{0,60}laws\s+of\s+the\s+state\s+of",
                ],
                points=5, severity="Moderate",
                explanation="All disputes are locked to a lender-chosen jurisdiction. The borrower is at a structural disadvantage.",
            ),
            BClause(
                name="Severability - lender framework survives struck clauses",
                keywords=[r"sever"],
                points=0, severity="Minor",
                explanation="If any clause is voided by a court, the rest of the contract survives intact.",
            ),
            BClause(
                name="Integration clause - verbal promises void",
                keywords=[
                    r"no\s+modification.{0,60}valid.{0,60}writing",
                    r"(entire|whole|complete)\s+agreement.{0,60}(parties|supersede)",
                ],
                points=2, severity="Minor",
                explanation="Only written terms count. Any verbal assurances made by the lender during negotiation are void.",
            ),
        ]),
    ]


# ═══════════════════════════════════════════════════════════════
# LENDER RUBRIC JSON I/O  (no external module needed)
# ═══════════════════════════════════════════════════════════════

def _lender_rubric_to_dict(rubric):
    return {
        "rubric": [
            {
                "name": cat.name,
                "max_points": cat.max_points,
                "clauses": [
                    {"name": c.name, "keywords": c.keywords,
                     "deduction": c.deduction, "severity": c.severity,
                     "explanation": c.explanation}
                    for c in cat.clauses
                ],
            }
            for cat in rubric
        ]
    }


def _lender_rubric_from_dict(data):
    cats = []
    for cd in data.get("rubric", []):
        clauses = [
            LClause(name=c["name"], keywords=c["keywords"],
                    deduction=int(c["deduction"]), severity=c["severity"],
                    explanation=c["explanation"])
            for c in cd.get("clauses", [])
        ]
        cats.append(LCategory(name=cd["name"],
                               max_points=int(cd["max_points"]),
                               clauses=clauses))
    return cats


def _export_lender_rubric(rubric, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_lender_rubric_to_dict(rubric), f, indent=2)
    print("  Lender rubric exported     -> " + path)


def _load_lender_rubric(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rubric = _lender_rubric_from_dict(data)
    print("  Loaded custom rubric from: " + path + " (" + str(len(rubric)) + " categories)")
    return rubric


# ═══════════════════════════════════════════════════════════════
# LENDER SCORING ENGINE
# ═══════════════════════════════════════════════════════════════

def _score_lender(text, rubric):
    lower = text.lower()
    for cat in rubric:
        for clause in cat.clauses:
            for pattern in clause.keywords:
                m = re.search(pattern, lower, re.IGNORECASE | re.DOTALL)
                if m:
                    clause.found = True
                    s = max(0, m.start() - 30)
                    e = min(len(text), m.end() + 60)
                    clause.matched_text = "..." + text[s:e].replace("\n", " ").strip() + "..."
                    break
    return rubric


def _lender_report_dict(rubric, source):
    max_s = sum(c.max_points for c in rubric)
    score = max(0, max_s - sum(c.deducted for c in rubric))
    pct   = score / max_s if max_s else 0
    return {
        "meta": {"generated_at": datetime.now().isoformat(timespec="seconds"),
                 "source_file": source, "scorer_version": "2.0.0"},
        "summary": {
            "overall_score":    score,
            "max_score":        max_s,
            "percentage":       round(pct * 100, 1),
            "risk_level":       "Low" if pct >= 0.80 else ("Moderate" if pct >= 0.55 else "High"),
            "total_deductions": max_s - score,
            "clauses_flagged":  sum(1 for c in rubric for cl in c.clauses if cl.found),
        },
        "categories": [
            {
                "name": cat.name, "score": cat.score,
                "max_points": cat.max_points, "deducted": cat.deducted,
                "clauses_flagged": len(cat.found_clauses),
                "clauses": [
                    {"name": c.name, "found": c.found, "severity": c.severity,
                     "deduction": c.deduction if c.found else 0,
                     "explanation": c.explanation, "matched_snippet": c.matched_text}
                    for c in cat.clauses
                ],
            }
            for cat in rubric
        ],
        "recommendations": [
            {"priority": i + 1, "severity": c.severity, "category": cat.name,
             "clause": c.name, "explanation": c.explanation}
            for i, (cat, c) in enumerate(
                sorted([(cat, c) for cat in rubric for c in cat.found_clauses
                        if c.severity in ("High", "Medium")],
                       key=lambda x: {"High": 0, "Medium": 1}[x[1].severity])
            )
        ],
    }


# ═══════════════════════════════════════════════════════════════
# BORROWER SCORING ENGINE
# ═══════════════════════════════════════════════════════════════

def _detect_rate(text):
    m = re.search(r"(\d+(?:\.\d+)?)\s*%\s*per\s*ann", text, re.IGNORECASE)
    return float(m.group(1)) if m else None


def _interest_points(rate):
    if rate >= 40: return 20
    if rate >= 25: return 15
    if rate >= 15: return 10
    if rate >= 8:  return 5
    return 0


def _score_borrower(text, rubric):
    lower = text.lower()
    rate  = _detect_rate(text)
    for cat in rubric:
        for clause in cat.clauses:
            for pattern in clause.keywords:
                m = re.search(pattern, lower, re.IGNORECASE | re.DOTALL)
                if m:
                    clause.found = True
                    s = max(0, m.start() - 30)
                    e = min(len(text), m.end() + 90)
                    clause.matched_text = "..." + text[s:e].replace("\n", " ").strip() + "..."
                    if clause.name == "Predatory interest rate" and rate is not None:
                        clause.points = _interest_points(rate)
                    break
    return rubric


def _borrower_report_dict(rubric, rate):
    total = min(sum(c.scored for c in rubric), 100)
    max_s = sum(c.max_points for c in rubric)
    pct   = total / max_s * 100 if max_s else 0
    if pct <= 20:   risk = "Low risk for borrower"
    elif pct <= 45: risk = "Moderate risk for borrower"
    elif pct <= 70: risk = "High risk for borrower"
    else:           risk = "Very high risk for borrower"
    return {
        "total_score": total, "max_score": max_s,
        "risk_level": risk, "interest_rate_pct": rate,
        "categories": [
            {
                "name": cat.name, "scored": cat.scored, "max_points": cat.max_points,
                "flags": [
                    {"keyword": c.name, "severity": c.severity, "points": c.points,
                     "description": c.explanation, "matched_text": c.matched_text or ""}
                    for c in cat.found_clauses
                ],
            }
            for cat in rubric
        ],
    }


# ═══════════════════════════════════════════════════════════════
# FUNCTION 1  —  run_lender_scorer
# ═══════════════════════════════════════════════════════════════

def run_lender_scorer(contract_text, rubric_path=None, report_out="lender_report.json"):
    """
    Score the contract from the lender's perspective.
    - If rubric_path is given, loads that JSON rubric.
    - Otherwise builds the default rubric and exports it to rubric.json.
    - Writes the scored report to report_out (lender_report.json).
    - Returns the report as a dict.
    """
    if rubric_path and os.path.exists(rubric_path):
        rubric = _load_lender_rubric(rubric_path)
    else:
        rubric = _build_lender_rubric()
        _export_lender_rubric(rubric, "rubric.json")

    rubric = _score_lender(contract_text, rubric)
    report = _lender_report_dict(rubric, "<contract>")

    with open(report_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("  Lender report saved        -> " + report_out)
    return report


# ═══════════════════════════════════════════════════════════════
# FUNCTION 2  —  run_borrower_scorer
# ═══════════════════════════════════════════════════════════════

def run_borrower_scorer(contract_text, report_out="borrower_report.json"):
    """
    Score the contract from the borrower's perspective.
    - Writes the scored report to report_out (borrower_report.json).
    - Returns the report as a dict.
    """
    rate   = _detect_rate(contract_text)
    rubric = _build_borrower_rubric()
    rubric = _score_borrower(contract_text, rubric)
    report = _borrower_report_dict(rubric, rate)

    with open(report_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("  Borrower report saved      -> " + report_out)
    return report


# ═══════════════════════════════════════════════════════════════
# FUNCTION 3  —  run_balanced_scorer
# ═══════════════════════════════════════════════════════════════

_FIXES = {
    "borrower consent required for assignment":
        "Replace consent-requirement with 30-day advance notice. Borrower retains all defences against assignee.",
    "extended cure":
        "Retain 30-day cure (borrower-protective) but allow immediate full acceleration once the period expires.",
    "early payoff penalty":
        "Define a 1-2% prepayment fee applicable only in the first 12 months, capped at 3 months interest.",
    "predatory interest rate":
        "Cap interest at 20% p.a. Add a usury savings clause for automatic adjustment if legal limits are exceeded.",
    "late fee":
        "Cap late fees at 5% of overdue instalment per occurrence, maximum 30 days accrual per missed cycle.",
    "acceleration clause":
        "Limit acceleration to written notice plus 30-day cure. Borrower must receive notice before balance is called.",
    "broad default":
        "Narrow default triggers to payment failure and material misrepresentation. Involuntary events require notice + cure.",
    "collateral seizure":
        "Extend seizure notice to 30 days minimum and require lender to follow applicable UCC enforcement procedures.",
    "collateral undefined":
        "Define collateral explicitly at signing. Both parties should jointly register the security interest.",
    "one-sided borrower release":
        "Replace with mutual prospective indemnity. Release applies only to pre-signing matters for both parties.",
    "release of claims":
        "Replace with mutual prospective indemnity. Release applies only to pre-signing matters for both parties.",
    "modification requires both-party":
        "Retain mutual-consent for routine changes; add a lender unilateral right only upon documented material breach.",
    "jurisdiction restricted":
        "Require mediation first. Litigation venue should be borrower's domicile state or mutually agreed neutral venue.",
}


def _fix_for(clause_name, high_side):
    nl = clause_name.lower()
    for key, fix in _FIXES.items():
        if key in nl:
            return fix
    return ("Revise this clause to reduce " + high_side.lower() + " exposure. "
            "Add mutual protections so neither party bears disproportionate risk.")


def run_balanced_scorer(lender_json, borrower_json, report_out="balanced_report.json"):
    """
    Equalise lender and borrower risk to a common midpoint.

    Lender  risk % = total_deductions / max_score  * 100
    Borrower risk % = total_score     / max_score  * 100
    midpoint = average of the two percentages

    The HIGHER side is reduced to the midpoint by listing the specific
    flagged clauses responsible for the excess (largest impact first).

    - Reads lender_json and borrower_json (dicts, already in memory).
    - Writes the balanced report to report_out (balanced_report.json).
    - Returns the result as a dict.
    """
    l_ded  = lender_json["summary"]["total_deductions"]
    l_max  = lender_json["summary"]["max_score"]
    l_risk = round(l_ded / l_max * 100, 1)

    b_score = borrower_json["total_score"]
    b_max   = borrower_json["max_score"]
    b_risk  = round(b_score / b_max * 100, 1)

    midpoint = round((l_risk + b_risk) / 2, 1)
    gap      = round(abs(l_risk - b_risk), 1)

    # Collect flagged clauses from whichever side is higher
    if l_risk >= b_risk:
        high_side   = "Lender"
        high_max    = l_max
        raw_flagged = [
            {"category": cat["name"], "clause": c["name"],
             "severity": c["severity"], "impact": c["deduction"],
             "snippet": c.get("matched_snippet") or ""}
            for cat in lender_json["categories"]
            for c in cat["clauses"]
            if c.get("found") and c["deduction"] > 0
        ]
    else:
        high_side   = "Borrower"
        high_max    = b_max
        raw_flagged = [
            {"category": cat["name"], "clause": c["keyword"],
             "severity": c["severity"], "impact": c["points"],
             "snippet": c.get("matched_text") or ""}
            for cat in borrower_json["categories"]
            for c in cat["flags"]
            if c["points"] > 0
        ]

    raw_flagged.sort(key=lambda x: x["impact"], reverse=True)

    pts_needed      = gap / 100 * high_max
    recommendations = []
    accumulated     = 0.0
    for item in raw_flagged:
        if accumulated >= pts_needed:
            break
        item["action"] = _fix_for(item["clause"], high_side)
        recommendations.append(item)
        accumulated += item["impact"]

    # Per-category balance grid
    l_by = {c["name"]: c for c in lender_json["categories"]}
    b_by = {c["name"]: c for c in borrower_json["categories"]}
    all_names = list(dict.fromkeys(list(l_by) + list(b_by)))

    category_balance = []
    for name in all_names:
        lc = l_by.get(name)
        bc = b_by.get(name)
        lr = round(lc["deducted"] / lc["max_points"] * 100, 1) if lc and lc["max_points"] else 0.0
        br = round(bc["scored"]   / bc["max_points"] * 100, 1) if bc and bc["max_points"] else 0.0
        diff = abs(lr - br)
        st = "Balanced" if diff < 8 else ("Lender disadvantaged" if lr > br else "Borrower disadvantaged")
        category_balance.append({"name": name, "lender_risk_pct": lr,
                                  "borrower_risk_pct": br,
                                  "midpoint": round((lr + br) / 2, 1),
                                  "status": st})

    if gap < 5:
        status   = "Already balanced"
        fairness = "Fair"
    elif l_risk > b_risk:
        status   = "Contract favours Borrower - Lender risk is " + str(gap) + "% higher"
        fairness = "Unfair to Lender"
    else:
        status   = "Contract favours Lender - Borrower risk is " + str(gap) + "% higher"
        fairness = "Unfair to Borrower"

    result = {
        "meta": {"generated_at": datetime.now().isoformat(timespec="seconds"),
                 "lender_report": "lender_report.json",
                 "borrower_report": "borrower_report.json"},
        "scores": {
            "lender_risk_pct":       l_risk,
            "borrower_risk_pct":     b_risk,
            "midpoint_pct":          midpoint,
            "gap_pct":               gap,
            "high_side":             high_side,
            "balanced_lender_pct":   midpoint if l_risk >= b_risk else l_risk,
            "balanced_borrower_pct": midpoint if b_risk > l_risk  else b_risk,
        },
        "verdict": {"overall_status": status, "fairness": fairness},
        "recommendations":  recommendations,
        "category_balance": category_balance,
    }

    with open(report_out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("  Balanced report saved      -> " + report_out)
    return result


# ═══════════════════════════════════════════════════════════════
# CONSOLE PRINTERS
# ═══════════════════════════════════════════════════════════════

def _pbar(v, mx, w=30):
    filled = round(v / mx * w) if mx else 0
    return "[" + "#" * filled + "." * (w - filled) + "]"


def print_lender_report(j):
    s = j["summary"]
    rp = round(s["total_deductions"] / s["max_score"] * 100, 1)
    print("\n" + "=" * 64)
    print("  OUTPUT SET 1 - LENDER RISK REPORT")
    print("  Source JSON : lender_report.json")
    print("=" * 64)
    print("  Overall score     : " + str(s["overall_score"]) + " / " + str(s["max_score"]))
    print("  Total deductions  : -" + str(s["total_deductions"]) + " pts")
    print("  Clauses flagged   : " + str(s["clauses_flagged"]))
    print("  Risk percentage   : " + str(rp) + "% (deductions as % of max)")
    print("  Risk level        : " + s["risk_level"])
    print("  " + _pbar(s["overall_score"], s["max_score"]))
    print()
    L_ICON = {"High": "[HIGH]", "Medium": "[MED] ", "Low": "[LOW] "}
    for cat in j["categories"]:
        print("-" * 64)
        print("  " + cat["name"].upper().ljust(36) + str(cat["score"]) + "/" + str(cat["max_points"]) + " pts  (-" + str(cat["deducted"]) + ")")
        flags = [c for c in cat["clauses"] if c.get("found")]
        if not flags:
            print("    -> No unfavourable terms detected.")
            continue
        for c in flags:
            print("\n  " + L_ICON.get(c["severity"], "[ ]  ") + " " + c["name"])
            print("     Severity  : " + c["severity"] + "  |  Deduction : -" + str(c["deduction"]) + " pts")
            print(textwrap.fill(c["explanation"], 56, initial_indent="     ", subsequent_indent="     "))
            if c.get("matched_snippet"):
                print('     Matched   : "' + textwrap.shorten(c["matched_snippet"], 72) + '"')
    print("\n" + "=" * 64)
    print("  CATEGORY SUMMARY - LENDER")
    print("=" * 64)
    for cat in j["categories"]:
        p = cat["score"] / cat["max_points"] if cat["max_points"] else 1
        flag = "[OK ]" if p >= 0.75 else ("[WARN]" if p >= 0.50 else "[RISK]")
        print("  " + flag + " " + cat["name"].ljust(32) + " " + _pbar(cat["score"], cat["max_points"], 16) + " " + str(cat["score"]) + "/" + str(cat["max_points"]))
    print("\n" + "=" * 64)
    print("  RECOMMENDED REDLINES - LENDER")
    print("=" * 64)
    recs = sorted(
        [(c["severity"], c["name"], c["explanation"])
         for cat in j["categories"]
         for c in cat["clauses"]
         if c.get("found") and c["severity"] in ("High", "Medium")],
        key=lambda x: {"High": 0, "Medium": 1}.get(x[0], 2)
    )
    if not recs:
        print("  No High/Medium severity issues found.")
    for i, (sev, name, expl) in enumerate(recs, 1):
        print("\n  " + str(i) + ". [" + sev + "] " + name)
        print(textwrap.fill("Fix: " + expl, 58, initial_indent="     ", subsequent_indent="     "))
    print("=" * 64 + "\n")


def print_borrower_report(j):
    rp = round(j["total_score"] / j["max_score"] * 100, 1) if j["max_score"] else 0
    print("\n" + "=" * 64)
    print("  OUTPUT SET 2 - BORROWER RISK REPORT")
    print("  Source JSON : borrower_report.json")
    print("=" * 64)
    print("  Overall score     : " + str(j["total_score"]) + " / " + str(j["max_score"]))
    rate = j.get("interest_rate_pct")
    if rate:
        print("  Interest rate     : " + str(int(rate)) + "% p.a.")
    print("  Risk percentage   : " + str(rp) + "% (risk pts as % of max)")
    print("  Risk level        : " + j["risk_level"])
    print("  " + _pbar(j["total_score"], j["max_score"]))
    print()
    B_ICON = {"Critical": "[CRIT]", "Significant": "[SIG] ", "Moderate": "[MOD] ", "Minor": "[MIN] "}
    for cat in j["categories"]:
        print("-" * 64)
        print("  " + cat["name"].upper().ljust(36) + str(cat["scored"]) + "/" + str(cat["max_points"]) + " pts")
        if not cat["flags"]:
            print("    -> No unfavourable terms detected.")
            continue
        for c in cat["flags"]:
            print("\n  " + B_ICON.get(c["severity"], "[ ]   ") + " " + c["keyword"])
            print("     Severity  : " + c["severity"] + "  |  Risk points : +" + str(c["points"]))
            print(textwrap.fill(c["description"], 56, initial_indent="     ", subsequent_indent="     "))
            if c.get("matched_text"):
                print('     Matched   : "' + textwrap.shorten(c["matched_text"], 72) + '"')
    print("\n" + "=" * 64)
    print("  CATEGORY SUMMARY - BORROWER")
    print("=" * 64)
    for cat in j["categories"]:
        p = cat["scored"] / cat["max_points"] if cat["max_points"] else 0
        flag = "[RISK]" if p >= 0.75 else ("[WARN]" if p >= 0.40 else "[OK  ]")
        print("  " + flag + " " + cat["name"].ljust(32) + " " + _pbar(cat["scored"], cat["max_points"], 16) + " " + str(cat["scored"]) + "/" + str(cat["max_points"]))
    print("\n" + "=" * 64)
    print("  RECOMMENDED REDLINES - BORROWER")
    print("=" * 64)
    reds = sorted(
        [(c["severity"], c["keyword"], c["description"])
         for cat in j["categories"]
         for c in cat["flags"]
         if c["severity"] in ("Critical", "Significant")],
        key=lambda x: {"Critical": 0, "Significant": 1}.get(x[0], 2)
    )
    if not reds:
        print("  No Critical/Significant issues found.")
    for i, (sev, name, desc) in enumerate(reds, 1):
        print("\n  " + str(i) + ". [" + sev + "] " + name)
        print(textwrap.fill("Fix: " + desc, 58, initial_indent="     ", subsequent_indent="     "))
    print("=" * 64 + "\n")


def print_balanced_report(r):
    sc = r["scores"]
    vd = r["verdict"]
    print("\n" + "=" * 64)
    print("  OUTPUT SET 3 - BALANCED REPORT")
    print("  Source JSON : lender_report.json + borrower_report.json")
    print("=" * 64)
    print("  Lender  risk      : " + str(sc["lender_risk_pct"]) + "%")
    print("  Borrower risk     : " + str(sc["borrower_risk_pct"]) + "%")
    print("  Midpoint target   : " + str(sc["midpoint_pct"]) + "%")
    print("  Gap to close      : " + str(sc["gap_pct"]) + "%  (reducing " + sc["high_side"] + " risk)")
    print("\n  Verdict           : " + vd["overall_status"])
    print("  Fairness          : " + vd["fairness"])
    print("\n  After balancing:")
    print("    Lender  risk  ->  " + str(sc["balanced_lender_pct"]) + "%")
    print("    Borrower risk ->  " + str(sc["balanced_borrower_pct"]) + "%")
    print("\n" + "=" * 64)
    print("  CATEGORY-LEVEL BALANCE  (from both JSON reports)")
    print("=" * 64)
    print("  " + "Category".ljust(28) + "Lender%".rjust(8) + "Borrower%".rjust(10) + "Mid".rjust(6) + "  Status")
    print("  " + "-" * 60)
    for cb in r["category_balance"]:
        icon = "[OK]" if cb["status"] == "Balanced" else "[!!]"
        print("  " + icon + " " + cb["name"].ljust(27)
              + str(cb["lender_risk_pct"]).rjust(7) + "%"
              + str(cb["borrower_risk_pct"]).rjust(9) + "%"
              + str(cb["midpoint"]).rjust(5) + "%  " + cb["status"])
    print("\n" + "=" * 64)
    print("  CLAUSES TO REVISE  (reduces " + sc["high_side"] + " risk to midpoint " + str(sc["midpoint_pct"]) + "%)")
    print("=" * 64)
    if not r["recommendations"]:
        print("  Contract is already balanced - no changes required.")
    else:
        for i, rec in enumerate(r["recommendations"], 1):
            print("\n  " + str(i) + ". [" + rec["severity"] + "]  " + rec["clause"])
            print("     Category : " + rec["category"] + "  |  Impact : " + str(rec["impact"]) + " pts")
            if rec.get("snippet"):
                print('     Matched  : "' + textwrap.shorten(rec["snippet"], 68) + '"')
            print(textwrap.fill("Action: " + rec["action"], 58,
                                initial_indent="     ", subsequent_indent="     "))
    print("=" * 64 + "\n")


# ═══════════════════════════════════════════════════════════════
# GRAPH GENERATORS
# ═══════════════════════════════════════════════════════════════

CL  = "#2a5caa"
CB  = "#c0392b"
CG  = "#1a6b3a"
CN  = "#dde0e8"
CBG = "#f9f8f5"
CPN = "#ffffff"
SC  = {"High": "#c0392b", "Critical": "#c0392b",
       "Medium": "#e67e22", "Significant": "#e67e22",
       "Low": "#f1c40f", "Moderate": "#f1c40f", "Minor": "#95a5a6"}


def _ax(ax, title="", xlabel="", ylabel="", grid="x"):
    ax.set_facecolor(CPN)
    for sp in ["top", "right"]:   ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]: ax.spines[sp].set_color("#cccccc")
    if title:  ax.set_title(title, fontsize=11, fontweight="bold", pad=8, color="#1a1917")
    if xlabel: ax.set_xlabel(xlabel, fontsize=9, color="#555555")
    if ylabel: ax.set_ylabel(ylabel, fontsize=9, color="#555555")
    if grid:
        ax.grid(axis=grid, linestyle="--", alpha=0.4, color="#c0c0c0")
        ax.set_axisbelow(True)
    ax.tick_params(colors="#555555", labelsize=8)


def plot_lender(j, path="graph_lender.png"):
    cats    = [c["name"]       for c in j["categories"]]
    scores  = [c["score"]      for c in j["categories"]]
    deducts = [c["deducted"]   for c in j["categories"]]
    maxpts  = [c["max_points"] for c in j["categories"]]
    rp      = [d / m * 100 if m else 0 for d, m in zip(deducts, maxpts)]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor=CBG)
    fig.suptitle("OUTPUT SET 1 - LENDER RISK REPORT  |  Source: lender_report.json",
                 fontsize=13, fontweight="bold", color="#1a1917", y=1.01)
    y = np.arange(len(cats))

    ax = axes[0]
    ax.barh(y, scores,  color=CL, alpha=0.85, height=0.55, label="Score retained")
    ax.barh(y, deducts, left=scores, color=CB, alpha=0.70, height=0.55, label="Deducted")
    ax.set_yticks(y)
    ax.set_yticklabels([textwrap.fill(c, 18) for c in cats], fontsize=7.5)
    for i, (sc_, de) in enumerate(zip(scores, deducts)):
        ax.text(sc_ + de + 0.3, i, str(sc_) + "/" + str(sc_ + de), va="center", fontsize=7.5)
    ax.legend(fontsize=8, loc="lower right")
    _ax(ax, "Category Scores", "Points")

    ax = axes[1]
    colors = [SC["High"] if p >= 60 else (SC["Medium"] if p >= 30 else SC["Low"]) for p in rp]
    bars = ax.barh(y, rp, color=colors, alpha=0.85, height=0.55)
    ax.set_yticks(y)
    ax.set_yticklabels([textwrap.fill(c, 18) for c in cats], fontsize=7.5)
    overall = j["summary"]["total_deductions"] / j["summary"]["max_score"] * 100
    ax.axvline(overall, color=CL, linestyle="--", lw=1.8, label="Overall " + str(round(overall, 1)) + "%")
    ax.set_xlim(0, 110)
    for b_, p in zip(bars, rp):
        ax.text(p + 1, b_.get_y() + b_.get_height() / 2, str(round(p)) + "%", va="center", fontsize=7.5)
    ax.legend(fontsize=8)
    _ax(ax, "Risk % by Category", "Risk %")

    ax = axes[2]
    sev = {}
    for cat in j["categories"]:
        for c in cat["clauses"]:
            if c.get("found"):
                sev[c["severity"]] = sev.get(c["severity"], 0) + 1
    if sev:
        lbs = list(sev.keys()); szs = list(sev.values())
        cols = [SC.get(s, "#aaa") for s in lbs]
        _, tp, atp = ax.pie(szs, labels=lbs, colors=cols, autopct="%1.0f%%",
                            startangle=140, pctdistance=0.75,
                            wedgeprops={"edgecolor": "white", "linewidth": 1.5})
        for t in tp + atp: t.set_fontsize(8)
    else:
        ax.text(0.5, 0.5, "No clauses flagged", ha="center", va="center",
                fontsize=10, color="#aaa", transform=ax.transAxes)
        ax.axis("off")
    ax.set_title("Flagged Clauses by Severity", fontsize=11, fontweight="bold", pad=8, color="#1a1917")

    fig.text(0.5, -0.04, "Overall Lender Risk: " + str(round(overall, 1)) + "%  |  " + j["summary"]["risk_level"],
             ha="center", fontsize=12, fontweight="bold",
             color=CL if overall < 40 else CB,
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#e8eef8", edgecolor=CL))
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=CBG)
    plt.close()
    print("  Graph 1 (Lender)   saved -> " + path)


def plot_borrower(j, path="graph_borrower.png"):
    cats   = [c["name"]       for c in j["categories"]]
    scored = [c["scored"]     for c in j["categories"]]
    maxpts = [c["max_points"] for c in j["categories"]]
    remain = [m - s for m, s in zip(maxpts, scored)]
    rp     = [s / m * 100 if m else 0 for s, m in zip(scored, maxpts)]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor=CBG)
    fig.suptitle("OUTPUT SET 2 - BORROWER RISK REPORT  |  Source: borrower_report.json",
                 fontsize=13, fontweight="bold", color="#1a1917", y=1.01)
    y = np.arange(len(cats))

    ax = axes[0]
    ax.barh(y, scored, color=CB, alpha=0.85, height=0.55, label="Risk pts scored")
    ax.barh(y, remain, left=scored, color=CN, alpha=0.9, height=0.55, label="Remaining headroom")
    ax.set_yticks(y)
    ax.set_yticklabels([textwrap.fill(c, 18) for c in cats], fontsize=7.5)
    for i, (s_, m_) in enumerate(zip(scored, maxpts)):
        ax.text(m_ + 0.3, i, str(s_) + "/" + str(m_), va="center", fontsize=7.5)
    ax.legend(fontsize=8, loc="lower right")
    _ax(ax, "Risk Points by Category", "Points")

    ax = axes[1]
    colors = [SC["Critical"] if p >= 60 else (SC["Significant"] if p >= 30 else SC["Low"]) for p in rp]
    bars = ax.barh(y, rp, color=colors, alpha=0.85, height=0.55)
    ax.set_yticks(y)
    ax.set_yticklabels([textwrap.fill(c, 18) for c in cats], fontsize=7.5)
    overall = j["total_score"] / j["max_score"] * 100 if j["max_score"] else 0
    ax.axvline(overall, color=CB, linestyle="--", lw=1.8, label="Overall " + str(round(overall, 1)) + "%")
    ax.set_xlim(0, 110)
    for b_, p in zip(bars, rp):
        ax.text(p + 1, b_.get_y() + b_.get_height() / 2, str(round(p)) + "%", va="center", fontsize=7.5)
    ax.legend(fontsize=8)
    _ax(ax, "Risk % by Category", "Risk %")

    ax = axes[2]
    sev = {}
    for cat in j["categories"]:
        for c in cat["flags"]:
            sev[c["severity"]] = sev.get(c["severity"], 0) + 1
    if sev:
        lbs = list(sev.keys()); szs = list(sev.values())
        cols = [SC.get(s, "#aaa") for s in lbs]
        _, tp, atp = ax.pie(szs, labels=lbs, colors=cols, autopct="%1.0f%%",
                            startangle=140, pctdistance=0.75,
                            wedgeprops={"edgecolor": "white", "linewidth": 1.5})
        for t in tp + atp: t.set_fontsize(8)
    else:
        ax.text(0.5, 0.5, "No clauses flagged", ha="center", va="center",
                fontsize=10, color="#aaa", transform=ax.transAxes)
        ax.axis("off")
    ax.set_title("Flagged Clauses by Severity", fontsize=11, fontweight="bold", pad=8, color="#1a1917")

    fig.text(0.5, -0.04, "Overall Borrower Risk: " + str(round(overall, 1)) + "%  |  " + j["risk_level"],
             ha="center", fontsize=12, fontweight="bold",
             color=CB if overall >= 40 else CG,
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#fdecea", edgecolor=CB))
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=CBG)
    plt.close()
    print("  Graph 2 (Borrower) saved -> " + path)


def plot_balanced(r, path="graph_balanced.png"):
    sc = r["scores"]
    cb = r["category_balance"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor=CBG)
    fig.suptitle("OUTPUT SET 3 - BALANCED REPORT  |  Source: lender_report.json + borrower_report.json",
                 fontsize=13, fontweight="bold", color="#1a1917", y=1.01)

    ax = axes[0]
    x  = np.arange(2); w = 0.3
    before = [sc["lender_risk_pct"], sc["borrower_risk_pct"]]
    after  = [sc["balanced_lender_pct"], sc["balanced_borrower_pct"]]
    b1 = ax.bar(x - w / 2, before, w, color=[CL, CB], alpha=0.50, edgecolor="white", label="Before")
    b2 = ax.bar(x + w / 2, after,  w, color=[CL, CB], alpha=1.00, edgecolor="white", label="After")
    ax.axhline(sc["midpoint_pct"], color=CG, linestyle="--", lw=1.8,
               label="Midpoint " + str(sc["midpoint_pct"]) + "%")
    for b_ in list(b1) + list(b2):
        h = b_.get_height()
        ax.text(b_.get_x() + b_.get_width() / 2, h + 0.6, str(round(h, 1)) + "%",
                ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(["Lender", "Borrower"], fontsize=10)
    ax.set_ylim(0, max(before + [sc["midpoint_pct"]]) * 1.28)
    ax.legend(fontsize=8)
    _ax(ax, "Risk % Before vs After Balancing", "Party", "Risk %", "y")

    ax = axes[1]
    cats = [c["name"] for c in cb]
    lrs  = [c["lender_risk_pct"]   for c in cb]
    brs  = [c["borrower_risk_pct"] for c in cb]
    mids = [c["midpoint"]           for c in cb]
    y = np.arange(len(cats)); w2 = 0.3
    ax.barh(y - w2 / 2, lrs, w2, color=CL, alpha=0.85, label="Lender risk %")
    ax.barh(y + w2 / 2, brs, w2, color=CB, alpha=0.85, label="Borrower risk %")
    ax.plot(mids, y, "D", color=CG, markersize=7, label="Midpoint", zorder=5)
    ax.set_yticks(y)
    ax.set_yticklabels([textwrap.fill(c, 16) for c in cats], fontsize=7.5)
    ax.set_xlim(0, 115); ax.legend(fontsize=8, loc="lower right")
    _ax(ax, "Category Balance (Lender vs Borrower)", "Risk %")

    ax = axes[2]; ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Fairness Gauge", fontsize=11, fontweight="bold", pad=8, color="#1a1917")
    zone_c = ["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c"]
    zones  = [0, 0.25, 0.5, 0.75, 1.0]
    for i in range(4):
        t0 = np.pi * (1 - zones[i + 1]); t1 = np.pi * (1 - zones[i])
        t  = np.linspace(t1, t0, 80)
        xs = np.concatenate([np.cos(t), 0.55 * np.cos(t[::-1])])
        ys = np.concatenate([np.sin(t), 0.55 * np.sin(t[::-1])])
        ax.fill(xs, ys, color=zone_c[i], alpha=0.85, zorder=1)
    imbalance = abs(sc["lender_risk_pct"] - sc["borrower_risk_pct"])
    needle    = min(imbalance / 80, 1.0)
    angle     = np.pi * (1 - needle)
    ax.annotate("", xy=(0.78 * np.cos(angle), 0.78 * np.sin(angle)), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="#1a1917", lw=2.5, mutation_scale=18))
    ax.add_patch(plt.Circle((0, 0), 0.07, color="#1a1917", zorder=6))
    ax.text(-1.08, -0.14, "Balanced",  ha="center", fontsize=7.5, color="#2ecc71", fontweight="bold")
    ax.text( 0.00, -0.14, "Moderate",  ha="center", fontsize=7.5, color="#e67e22", fontweight="bold")
    ax.text( 1.08, -0.14, "Severe",    ha="center", fontsize=7.5, color="#e74c3c", fontweight="bold")
    nc = "#e74c3c" if imbalance > 30 else ("#e67e22" if imbalance > 10 else "#2ecc71")
    ax.text(0, -0.36, "Imbalance: " + str(round(imbalance, 1)) + "%",
            ha="center", fontsize=11, fontweight="bold", color=nc)
    ax.text(0, -0.52, r["verdict"]["fairness"], ha="center", fontsize=9, color="#555555")
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-0.75, 1.15)

    fig.text(0.5, -0.04,
             "Lender " + str(sc["lender_risk_pct"]) + "%  ->  Midpoint " + str(sc["midpoint_pct"])
             + "%  <-  Borrower " + str(sc["borrower_risk_pct"]) + "%   |   " + r["verdict"]["overall_status"],
             ha="center", fontsize=10, fontweight="bold", color="#1a1917",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#e8f5ee", edgecolor=CG))
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=CBG)
    plt.close()
    print("  Graph 3 (Balanced) saved -> " + path)


# ═══════════════════════════════════════════════════════════════
# FILE LOADER
# ═══════════════════════════════════════════════════════════════

def _load_contract(path):
    if path.lower().endswith(".pdf"):
        try:
            from pdfminer.high_level import extract_text
            return extract_text(path)
        except ImportError:
            pass
        try:
            from pypdf import PdfReader
            return "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
        except ImportError:
            print("No PDF library found. Run: pip install pdfminer.six")
            sys.exit(1)
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Balanced Loan Scorer - fully self-contained, no other modules required."
    )
    parser.add_argument("contract", nargs="?", default=None,
                        help="Path to .txt or .pdf contract. Omit to use built-in sample.")
    parser.add_argument("--rubric", metavar="FILE", default=None,
                        help="Custom rubric JSON for the lender scorer (optional).")
    args = parser.parse_args()

    if args.contract:
        contract_text = _load_contract(args.contract)
        print("\nLoaded contract : " + args.contract)
    else:
        contract_text = SAMPLE_CONTRACT
        print("\nUsing built-in sample contract (Alabama Loan Agreement)")

    print("=" * 64)
    print("  JSON files written during this run:")
    print("    rubric.json           <- lender rubric (export for customisation)")
    print("    lender_report.json    <- OUTPUT of run_lender_scorer()")
    print("    borrower_report.json  <- OUTPUT of run_borrower_scorer()")
    print("    balanced_report.json  <- OUTPUT of run_balanced_scorer()")
    print("=" * 64)

    # ─── CALL 1 ──────────────────────────────────────────────────────────
    print("\n[1/3] Running lender scorer ...")
    lender_json = run_lender_scorer(
        contract_text,
        rubric_path=args.rubric,
        report_out="lender_report.json",
    )

    # ─── CALL 2 ──────────────────────────────────────────────────────────
    print("[2/3] Running borrower scorer ...")
    borrower_json = run_borrower_scorer(
        contract_text,
        report_out="borrower_report.json",
    )

    # ─── CALL 3 ──────────────────────────────────────────────────────────
    print("[3/3] Running balanced scorer ...")
    balanced_result = run_balanced_scorer(
        lender_json,
        borrower_json,
        report_out="balanced_report.json",
    )

    # ─── PRINT all three output sets ─────────────────────────────────────
    print_lender_report(lender_json)
    print_borrower_report(borrower_json)
    print_balanced_report(balanced_result)

    # ─── GRAPHS ──────────────────────────────────────────────────────────
    print("=" * 64)
    print("  Generating graphs ...")
    print("=" * 64)
    plot_lender  (lender_json,     path="graph_lender.png")
    plot_borrower(borrower_json,   path="graph_borrower.png")
    plot_balanced(balanced_result, path="graph_balanced.png")

    # ─── FINAL SUMMARY ───────────────────────────────────────────────────
    sc = balanced_result["scores"]
    vd = balanced_result["verdict"]
    print("\n" + "=" * 64)
    print("  FINAL SUMMARY")
    print("=" * 64)
    print("  Lender  risk  : " + str(sc["lender_risk_pct"]) + "%  -  " + lender_json["summary"]["risk_level"])
    print("  Borrower risk : " + str(sc["borrower_risk_pct"]) + "%  -  " + borrower_json["risk_level"])
    print("  Midpoint      : " + str(sc["midpoint_pct"]) + "%")
    print("  Verdict       : " + vd["overall_status"])
    print("  Fairness      : " + vd["fairness"])
    print()
    print("  JSON  : rubric.json | lender_report.json | borrower_report.json | balanced_report.json")
    print("  Graphs: graph_lender.png | graph_borrower.png | graph_balanced.png")
    print("=" * 64 + "\n")


if __name__ == "__main__":
    main()
