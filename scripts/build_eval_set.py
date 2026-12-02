"""Build ``data/eval/qa.jsonl``: hand-written questions for the sample corpus.

Each question lists ``evidence``: sentences that must be present *verbatim* in
the corpus. A retrieved chunk counts as relevant when it contains an evidence
sentence, so the same labels work for every chunking strategy. Questions without
evidence are deliberately unanswerable and are used to test abstention.

Types:
    keyword     the question reuses rare terms from the document (BM25-friendly)
    paraphrase  the question uses different words from the document
    multi_part  needs several facts, often from different sections or documents
    comparative asks how two things differ
    no_answer   the corpus does not contain the answer

Usage:
    python scripts/build_eval_set.py
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "eval" / "qa.jsonl"

L1 = "Employees in their first year of service receive 15 days of annual leave per calendar year, accrued at 1.25 days per month."
L2 = "Employees who have completed one year of service receive 20 days of annual leave per calendar year."
CO1 = "Employees with less than one year of service may carry over a maximum of 3 unused days into the next calendar year."
CO2 = "Employees who have completed one year of service may carry over up to 10 unused days."
ENC1 = "Employees who have completed one year of service may encash up to 5 unused leave days each December."
ENC0 = "Employees in their first year of service are not eligible for leave encashment."

QA = [
    (
        "keyword",
        "What does POL-HR-014 say about leave encashment?",
        [ENC1, ENC0],
        "Employees with at least one year of service may encash up to 5 unused leave days each December. First-year employees are not eligible.",
    ),
    (
        "paraphrase",
        "How many vacation days do brand-new employees get?",
        [L1],
        "Employees in their first year receive 15 days of annual leave per calendar year, accrued at 1.25 days per month.",
    ),
    (
        "comparative",
        "What is the company's leave policy, and how does it differ for employees who have completed one year?",
        [L1, L2, CO1, CO2, ENC0],
        "First-year employees get 15 days of annual leave, may carry over 3 days and cannot encash leave. After one year, employees get 20 days, may carry over up to 10 days and may encash up to 5 days.",
    ),
    (
        "paraphrase",
        "Can I get paid for holiday days I did not use during my first year?",
        [ENC0],
        "No. Employees in their first year of service are not eligible for leave encashment.",
    ),
    (
        "keyword",
        "How many days of sick leave are included each year?",
        ["All employees receive 10 days of paid sick leave per year."],
        "All employees receive 10 days of paid sick leave per year.",
    ),
    (
        "paraphrase",
        "When do I need a doctor's note for being off sick?",
        ["A medical certificate is required for absences longer than 3 consecutive days."],
        "A medical certificate is required for absences longer than 3 consecutive days.",
    ),
    (
        "keyword",
        "How long is parental leave for the primary caregiver?",
        ["Primary caregivers receive 18 weeks of fully paid parental leave."],
        "Primary caregivers receive 18 weeks of fully paid parental leave.",
    ),
    (
        "comparative",
        "How does parental leave differ between primary and secondary caregivers?",
        [
            "Primary caregivers receive 18 weeks of fully paid parental leave.",
            "Secondary caregivers receive 6 weeks of fully paid parental leave.",
        ],
        "Primary caregivers receive 18 weeks and secondary caregivers receive 6 weeks, both fully paid.",
    ),
    (
        "paraphrase",
        "How many days a week can I work from home?",
        [
            "Employees may work remotely up to 3 days per week after they complete the 90-day probation period."
        ],
        "Up to 3 days per week, after the 90-day probation period.",
    ),
    (
        "paraphrase",
        "How much money do I get to set up my home office?",
        ["A one-time home office stipend of $600 is available after probation."],
        "A one-time home office stipend of $600 is available after probation.",
    ),
    (
        "paraphrase",
        "Can I work from another country, and for how long?",
        ["Working from another country is limited to 20 days per calendar year."],
        "Yes, up to 20 days per calendar year, with approval from People Operations and Finance.",
    ),
    (
        "keyword",
        "Which policy defines password rules for remote workers?",
        ["Device and password rules are defined in POL-IT-003."],
        "Device and password rules are defined in POL-IT-003.",
    ),
    (
        "paraphrase",
        "Who needs to approve a $1,500 purchase?",
        ["Expenses between $250 and $2,000 require department head approval."],
        "Expenses between $250 and $2,000 require department head approval.",
    ),
    (
        "keyword",
        "What is the rule for booking business class flights?",
        ["Business class may be booked for flights of 6 hours or longer with director approval."],
        "Business class may be booked for flights of 6 hours or longer with director approval.",
    ),
    (
        "paraphrase",
        "What is the daily food allowance in a Tier 1 city?",
        ["The daily meal allowance is $60 in Tier 1 cities and $40 elsewhere."],
        "The daily meal allowance is $60 in Tier 1 cities.",
    ),
    (
        "multi_part",
        "How long do I have to file an expense report and how fast will I be paid back?",
        [
            "Expense reports must be submitted within 30 days of the expense date.",
            "Approved reports are reimbursed within 10 business days.",
        ],
        "Reports must be submitted within 30 days of the expense date and approved reports are reimbursed within 10 business days.",
    ),
    (
        "keyword",
        "How long must passwords be?",
        ["Passwords must be at least 14 characters long."],
        "Passwords must be at least 14 characters long.",
    ),
    (
        "paraphrase",
        "What should I do if my laptop is stolen?",
        ["A lost or stolen device must be reported to the Security Desk within 2 hours."],
        "Report it to the Security Desk within 2 hours.",
    ),
    (
        "paraphrase",
        "How quickly do I have to report a suspicious email?",
        ["Suspected phishing must be reported with the Report Phish button within 1 hour of discovery."],
        "Within 1 hour of discovery, using the Report Phish button.",
    ),
    (
        "paraphrase",
        "What do I need for production access authentication?",
        ["Hardware security keys are required for production access."],
        "Hardware security keys are required for production access.",
    ),
    (
        "keyword",
        "What does error code FLW-4290 mean?",
        ["Error code FLW-4290 indicates that the rate limit was exceeded."],
        "FLW-4290 indicates that the rate limit was exceeded.",
    ),
    (
        "paraphrase",
        "How many API calls per minute does the Enterprise plan allow?",
        ["The Enterprise plan allows 6,000 requests per minute."],
        "The Enterprise plan allows 6,000 requests per minute.",
    ),
    (
        "comparative",
        "How do the Standard and Enterprise plans differ in rate limits and audit log retention?",
        [
            "The Standard plan allows 600 requests per minute.",
            "The Enterprise plan allows 6,000 requests per minute.",
            "Audit logs are retained for 90 days on the Standard plan.",
            "Audit logs are retained for 400 days on the Enterprise plan.",
        ],
        "Standard allows 600 requests per minute and keeps audit logs for 90 days; Enterprise allows 6,000 requests per minute and keeps them for 400 days.",
    ),
    (
        "paraphrase",
        "How long does an access token stay valid?",
        ["Access tokens expire after 60 minutes and must be refreshed with the refresh endpoint."],
        "Access tokens expire after 60 minutes.",
    ),
    (
        "paraphrase",
        "How are webhook payloads verified?",
        ["Webhook payloads are signed with HMAC-SHA256 in the X-Flow-Signature header."],
        "They are signed with HMAC-SHA256 in the X-Flow-Signature header.",
    ),
    (
        "paraphrase",
        "Which plans support SAML single sign-on?",
        ["SAML 2.0 and OIDC single sign-on are available on the Enterprise plan only."],
        "Only the Enterprise plan.",
    ),
    (
        "keyword",
        "What is the price per seat for the Standard plan?",
        ["The Standard plan costs $12 per seat per month."],
        "The Standard plan costs $12 per seat per month.",
    ),
    (
        "multi_part",
        "How often are workspaces backed up and what is the recovery time target?",
        [
            "Workspace data is backed up daily and backups are kept for 35 days.",
            "The recovery point objective is 24 hours and the recovery time objective is 4 hours.",
        ],
        "Backups run daily and are kept for 35 days; the recovery time objective is 4 hours.",
    ),
    (
        "paraphrase",
        "How fast must on-call respond to a full outage?",
        ["SEV1 is a full outage affecting all customers and must be acknowledged within 5 minutes."],
        "A SEV1 must be acknowledged within 5 minutes.",
    ),
    (
        "paraphrase",
        "Can we ship to production on Fridays?",
        ["Friday deployments need approval from the VP of Engineering."],
        "Only with approval from the VP of Engineering.",
    ),
    (
        "paraphrase",
        "When should a release be rolled back?",
        ["Roll back a release if the error rate stays above 2% for 5 minutes after deployment."],
        "If the error rate stays above 2% for 5 minutes after deployment.",
    ),
    (
        "comparative",
        "How did revenue and headcount change between Q2 and Q3 2026?",
        [
            "Revenue for the second quarter of 2026 was $41.2 million.",
            "Revenue for the third quarter of 2026 was $46.8 million, up 13.6% from the second quarter.",
            "Headcount at the end of Q2 was 598 employees.",
            "Headcount at the end of Q3 was 640 employees, a net addition of 42 people during the quarter.",
        ],
        "Revenue grew from $41.2 million in Q2 to $46.8 million in Q3 (up 13.6%) and headcount grew from 598 to 640 employees (net addition of 42).",
    ),
    (
        "keyword",
        "What was the ARR at the end of Q3?",
        ["Annual recurring revenue (ARR) closed the quarter at $185 million."],
        "ARR closed Q3 at $185 million.",
    ),
    (
        "paraphrase",
        "What is the revenue forecast for the fourth quarter?",
        ["Revenue guidance for the fourth quarter is $50 million to $52 million."],
        "Revenue guidance for Q4 is $50 million to $52 million.",
    ),
    (
        "comparative",
        "What share of revenue came from enterprise customers in Q2 versus Q3?",
        [
            "Enterprise customers contributed 55% of revenue.",
            "Enterprise customers contributed 58% of revenue.",
        ],
        "Enterprise customers contributed 55% of revenue in Q2 and 58% in Q3.",
    ),
    (
        "paraphrase",
        "How much does the company contribute to health insurance for dependents?",
        ["The company pays 90% of health insurance premiums for employees and 70% for dependents."],
        "The company pays 70% of premiums for dependents.",
    ),
    (
        "paraphrase",
        "How large is the yearly training budget?",
        ["Each employee has an annual learning budget of $1,500 for courses, books and conferences."],
        "Each employee has an annual learning budget of $1,500.",
    ),
    (
        "paraphrase",
        "When do new hires need to finish security training?",
        ["Mandatory security awareness training must be completed within 7 days of joining."],
        "Within 7 days of joining.",
    ),
    (
        "paraphrase",
        "How long is customer data kept after a contract ends?",
        ["Customer data is deleted within 30 days of contract termination."],
        "Customer data is deleted within 30 days of contract termination.",
    ),
    (
        "paraphrase",
        "How long do we keep employee records after someone leaves?",
        ["Employee records are retained for 7 years after employment ends."],
        "Employee records are retained for 7 years after employment ends.",
    ),
    (
        "multi_part",
        "What do I need to do before taking more than ten days off in a row, and how far ahead must I ask?",
        ["Requests longer than 10 consecutive days require director approval and 30 days' notice."],
        "Get director approval and give 30 days' notice.",
    ),
    (
        "multi_part",
        "How does the probation period affect leave and remote work?",
        [
            "Annual leave taken during probation requires explicit manager approval.",
            "Employees may work remotely up to 3 days per week after they complete the 90-day probation period.",
        ],
        "Leave during probation needs explicit manager approval, and remote work is only available after the 90-day probation period.",
    ),
    (
        "paraphrase",
        "What happens to unused leave carried over from last year?",
        ["Carried-over days expire on 31 March."],
        "Carried-over days expire on 31 March.",
    ),
    ("no_answer", "What is the company's policy on pets in the office?", [], ""),
    ("no_answer", "What was Meridian's revenue in the first quarter of 2026?", [], ""),
    ("no_answer", "Who is the chief executive officer of Meridian Systems?", [], ""),
]


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        for i, (qtype, question, evidence, answer) in enumerate(QA, start=1):
            row = {
                "id": f"q{i:02d}",
                "type": qtype,
                "question": question,
                "evidence": evidence,
                "reference_answer": answer,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(QA)} questions to {OUT}")


if __name__ == "__main__":
    main()
