"""Build the fictional "Meridian Systems" sample corpus (TXT, MD, DOCX and PDF).

Everything here is synthetic. Meridian Systems does not exist and none of the
numbers are real. The corpus exists so the ingestion code, the retrieval
experiments and the tests have realistic multi-format enterprise documents that
can live in the repository.

`CORPUS` is the single source of truth: the files in ``data/sample_corpus`` are
generated from it, and ``tests/test_eval_dataset.py`` checks that every evidence
string in ``data/eval/qa.jsonl`` appears in it verbatim.

Usage:
    python scripts/build_sample_corpus.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "sample_corpus"

# name -> (format, title, [(heading, text), ...])
CORPUS: dict[str, tuple[str, str, list[tuple[str, str]]]] = {
    "employee_handbook": (
        "md",
        "Meridian Systems Employee Handbook",
        [
            (
                "Welcome",
                "Meridian Systems is a 640-person software company with offices in Pune, Austin and Lisbon. "
                "This handbook summarises the rules that apply to every employee. "
                "Detailed policies are referenced by number, for example POL-HR-014 for leave management.",
            ),
            (
                "Working hours",
                "Core working hours are 10:00 to 16:00 in the employee's local time zone. "
                "Outside core hours, employees may schedule their day flexibly with their manager's agreement.",
            ),
            (
                "Annual leave",
                "Employees in their first year of service receive 15 days of annual leave per calendar year, accrued at 1.25 days per month. "
                "Employees who have completed one year of service receive 20 days of annual leave per calendar year. "
                "Employees who have completed five years of service receive 25 days of annual leave per calendar year. "
                "Leave must be requested through the People Portal.",
            ),
            (
                "Sick leave",
                "All employees receive 10 days of paid sick leave per year. "
                "A medical certificate is required for absences longer than 3 consecutive days.",
            ),
            (
                "Parental leave",
                "Primary caregivers receive 18 weeks of fully paid parental leave. "
                "Secondary caregivers receive 6 weeks of fully paid parental leave. "
                "Leave may be taken in up to two blocks within 12 months of the birth or adoption.",
            ),
            (
                "Public holidays",
                "Each office observes 12 public holidays per year. "
                "The holiday calendar for the following year is published every December.",
            ),
            (
                "Probation",
                "New employees complete a 90-day probation period. "
                "Annual leave taken during probation requires explicit manager approval.",
            ),
            (
                "Raising concerns",
                "Employees should report harassment or discrimination to People Operations or to the confidential ethics hotline. "
                "Retaliation against anyone who raises a concern in good faith is a disciplinary offence.",
            ),
        ],
    ),
    "leave_management_policy": (
        "docx",
        "POL-HR-014 Leave Management Policy",
        [
            (
                "Purpose and scope",
                "This policy (POL-HR-014) defines how annual leave accrues, carries over and is approved at Meridian Systems. "
                "It applies to all full-time and part-time employees.",
            ),
            (
                "Accrual",
                "Annual leave accrues monthly from the first day of employment. "
                "Part-time employees accrue leave pro rata to their contracted hours.",
            ),
            (
                "Carry-over",
                "Employees with less than one year of service may carry over a maximum of 3 unused days into the next calendar year. "
                "Employees who have completed one year of service may carry over up to 10 unused days. "
                "Carried-over days expire on 31 March.",
            ),
            (
                "Leave encashment",
                "Employees who have completed one year of service may encash up to 5 unused leave days each December. "
                "Employees in their first year of service are not eligible for leave encashment.",
            ),
            (
                "Approval",
                "Requests of up to 3 days require line manager approval at least 5 working days in advance. "
                "Requests longer than 10 consecutive days require director approval and 30 days' notice.",
            ),
            (
                "Unpaid leave",
                "Unpaid leave of up to 60 days may be granted to employees who have completed one year of service. "
                "Benefits continue during unpaid leave for the first 30 days only.",
            ),
            (
                "Bereavement leave",
                "Employees receive 5 days of paid bereavement leave on the death of an immediate family member. "
                "They receive 2 days of paid bereavement leave for extended family.",
            ),
            (
                "Notice period",
                "Annual leave cannot be taken during a notice period without written approval from People Operations.",
            ),
        ],
    ),
    "remote_work_policy": (
        "txt",
        "POL-HR-021 Remote Work Policy",
        [
            (
                "Eligibility",
                "Employees may work remotely up to 3 days per week after they complete the 90-day probation period. "
                "Roles that require on-site hardware are excluded and are listed in the People Portal.",
            ),
            (
                "Home office stipend",
                "A one-time home office stipend of $600 is available after probation. "
                "Meridian also reimburses internet costs of up to $40 per month.",
            ),
            (
                "Working from abroad",
                "Working from another country is limited to 20 days per calendar year. "
                "Each request must be approved by People Operations and Finance because of tax and legal exposure.",
            ),
            (
                "Security requirements",
                "Remote workers must connect through the corporate VPN and use a company-managed laptop. "
                "Device and password rules are defined in POL-IT-003.",
            ),
            (
                "Collaboration",
                "Teams agree on at least two shared on-site days each week. "
                "Meetings should be scheduled inside core hours so that remote colleagues can attend.",
            ),
        ],
    ),
    "expense_policy": (
        "pdf",
        "POL-FIN-007 Travel and Expense Policy",
        [
            (
                "Approval thresholds",
                "Expenses up to $250 require line manager approval. "
                "Expenses between $250 and $2,000 require department head approval. "
                "Expenses above $2,000 require CFO approval.",
            ),
            (
                "Air travel",
                "Economy class is required for flights shorter than 6 hours. "
                "Business class may be booked for flights of 6 hours or longer with director approval.",
            ),
            (
                "Meals and per diem",
                "The daily meal allowance is $60 in Tier 1 cities and $40 elsewhere. "
                "Alcohol is not reimbursable.",
            ),
            (
                "Receipts and deadlines",
                "Receipts are required for every expense above $25. "
                "Expense reports must be submitted within 30 days of the expense date. "
                "Approved reports are reimbursed within 10 business days.",
            ),
            (
                "Corporate cards",
                "Corporate cards must not be used for personal purchases. "
                "A lost card must be reported to Finance immediately.",
            ),
            (
                "Client entertainment",
                "Client entertainment is limited to $120 per person per event. "
                "Events above this limit need prior approval from the department head.",
            ),
        ],
    ),
    "it_security_policy": (
        "md",
        "POL-IT-003 Information Security Policy",
        [
            (
                "Passwords",
                "Passwords must be at least 14 characters long. "
                "Passwords are rotated only when compromise is suspected, not on a fixed schedule.",
            ),
            (
                "Multi-factor authentication",
                "Multi-factor authentication is mandatory for all corporate systems. "
                "Hardware security keys are required for production access.",
            ),
            (
                "Devices",
                "All laptops use full-disk encryption. "
                "A lost or stolen device must be reported to the Security Desk within 2 hours.",
            ),
            (
                "Phishing and incidents",
                "Suspected phishing must be reported with the Report Phish button within 1 hour of discovery. "
                "Confirmed data incidents are escalated to the Security Desk, which notifies Legal.",
            ),
            (
                "Data classification",
                "Data is classified as Public, Internal, Confidential or Restricted. "
                "Restricted data, such as customer credentials, may only be stored in approved encrypted systems.",
            ),
            (
                "Software installation",
                "Only software from the approved catalogue may be installed on company devices. "
                "New software is requested through the IT portal and reviewed within 5 business days.",
            ),
        ],
    ),
    "flow_api_reference": (
        "md",
        "Meridian Flow API Reference",
        [
            (
                "Authentication",
                "Requests are authenticated with bearer tokens. "
                "Access tokens expire after 60 minutes and must be refreshed with the refresh endpoint.",
            ),
            (
                "Rate limits",
                "The Standard plan allows 600 requests per minute. "
                "The Enterprise plan allows 6,000 requests per minute. "
                "Exceeding the limit returns HTTP 429 with a Retry-After header.",
            ),
            (
                "Pagination",
                "List endpoints use cursor-based pagination. The maximum page size is 200 items.",
            ),
            (
                "Webhooks",
                "Webhook payloads are signed with HMAC-SHA256 in the X-Flow-Signature header. "
                "Failed deliveries are retried up to 5 times with exponential backoff.",
            ),
            (
                "Error codes",
                "Error code FLW-4031 indicates an expired token. "
                "Error code FLW-4290 indicates that the rate limit was exceeded. "
                "Error code FLW-5003 indicates an upstream timeout.",
            ),
            (
                "Idempotency",
                "Send an Idempotency-Key header on POST requests to make retries safe. "
                "Keys are remembered for 24 hours.",
            ),
            (
                "Versioning",
                "Each API version is supported for 18 months after its deprecation is announced.",
            ),
        ],
    ),
    "flow_admin_guide": (
        "md",
        "Meridian Flow Administrator Guide",
        [
            (
                "Plans and pricing",
                "The Standard plan costs $12 per seat per month. "
                "The Enterprise plan costs $28 per seat per month.",
            ),
            (
                "Single sign-on",
                "SAML 2.0 and OIDC single sign-on are available on the Enterprise plan only.",
            ),
            (
                "User provisioning",
                "SCIM provisioning synchronises users and groups every 40 minutes. "
                "Deprovisioned users lose access immediately and their tasks are reassigned to the workspace owner.",
            ),
            (
                "Audit logs",
                "Audit logs are retained for 90 days on the Standard plan. "
                "Audit logs are retained for 400 days on the Enterprise plan.",
            ),
            (
                "Roles",
                "Workspaces have four roles: Owner, Admin, Member and Viewer. "
                "Only Owners and Admins can manage integrations and billing.",
            ),
            (
                "Backups and recovery",
                "Workspace data is backed up daily and backups are kept for 35 days. "
                "The recovery point objective is 24 hours and the recovery time objective is 4 hours.",
            ),
            (
                "Data residency",
                "Customers can choose between the EU region in Frankfurt and the US region in Virginia when the workspace is created. "
                "The region cannot be changed afterwards.",
            ),
        ],
    ),
    "engineering_runbook": (
        "md",
        "Engineering Incident and Deployment Runbook",
        [
            (
                "Severity levels",
                "SEV1 is a full outage affecting all customers and must be acknowledged within 5 minutes. "
                "SEV2 is a major degradation of a core feature and must be acknowledged within 15 minutes. "
                "SEV3 is a minor issue with a workaround and must be acknowledged within 4 hours.",
            ),
            (
                "On-call rotation",
                "Engineers rotate on-call duty weekly. The handoff happens every Monday at 10:00 UTC.",
            ),
            (
                "Deployment windows",
                "Production deployments are allowed Monday to Thursday between 09:00 and 16:00 UTC. "
                "Friday deployments need approval from the VP of Engineering.",
            ),
            (
                "Rollback criteria",
                "Roll back a release if the error rate stays above 2% for 5 minutes after deployment. "
                "Rollbacks do not need approval.",
            ),
            (
                "Postmortems",
                "A blameless postmortem is published within 5 business days of every SEV1 or SEV2 incident. "
                "Each postmortem lists owners and due dates for follow-up actions.",
            ),
            (
                "Database migrations",
                "Schema migrations must be backwards compatible with the previous release. "
                "Destructive migrations are split across two releases.",
            ),
        ],
    ),
    "financial_report_q2_2026": (
        "pdf",
        "Meridian Systems Q2 2026 Financial Report",
        [
            (
                "Highlights",
                "Revenue for the second quarter of 2026 was $41.2 million. "
                "Gross margin was 71% and operating income was $5.1 million.",
            ),
            (
                "Recurring revenue",
                "Annual recurring revenue (ARR) closed the quarter at $168 million. "
                "Net revenue retention was 108%.",
            ),
            (
                "Headcount",
                "Headcount at the end of Q2 was 598 employees. Engineering accounted for 44% of headcount.",
            ),
            (
                "Customers",
                "The company ended Q2 with 2,310 paying customers. "
                "Enterprise customers contributed 55% of revenue.",
            ),
            (
                "Risks",
                "The main risks identified for the second half are foreign-exchange exposure on euro contracts and slower enterprise sales cycles.",
            ),
        ],
    ),
    "financial_report_q3_2026": (
        "pdf",
        "Meridian Systems Q3 2026 Financial Report",
        [
            (
                "Highlights",
                "Revenue for the third quarter of 2026 was $46.8 million, up 13.6% from the second quarter. "
                "Gross margin improved to 73% and operating income rose to $7.4 million.",
            ),
            (
                "Recurring revenue",
                "Annual recurring revenue (ARR) closed the quarter at $185 million. "
                "Net revenue retention was 111%.",
            ),
            (
                "Headcount",
                "Headcount at the end of Q3 was 640 employees, a net addition of 42 people during the quarter. "
                "Engineering accounted for 45% of headcount.",
            ),
            (
                "Customers",
                "The company ended Q3 with 2,545 paying customers. "
                "Enterprise customers contributed 58% of revenue.",
            ),
            (
                "Outlook",
                "Revenue guidance for the fourth quarter is $50 million to $52 million. "
                "Management expects gross margin to remain between 72% and 74%.",
            ),
        ],
    ),
    "benefits_guide": (
        "docx",
        "Meridian Systems Benefits Guide",
        [
            (
                "Health insurance",
                "The company pays 90% of health insurance premiums for employees and 70% for dependents. "
                "Coverage starts on the first day of employment.",
            ),
            (
                "Retirement",
                "The company matches 401(k) contributions dollar for dollar up to 4% of base salary for employees in the United States. "
                "Employees in India contribute to the provident fund at 12% of basic salary.",
            ),
            (
                "Learning budget",
                "Each employee has an annual learning budget of $1,500 for courses, books and conferences. "
                "Unused budget does not roll over.",
            ),
            (
                "Wellness",
                "A wellness stipend of $40 per month covers gym memberships or fitness apps. "
                "The employee assistance programme provides 8 free counselling sessions per year.",
            ),
            (
                "Referral bonus",
                "Employees receive a $3,000 referral bonus when a referred candidate is hired and is still employed after 6 months.",
            ),
        ],
    ),
    "onboarding_guide": (
        "txt",
        "New Hire Onboarding Guide",
        [
            (
                "Before day one",
                "Laptops are shipped to new hires 5 days before the start date. "
                "New hires receive a welcome email with their buddy's contact details.",
            ),
            (
                "Day one",
                "Orientation starts at 09:30 on the first day. "
                "New hires receive their laptop credentials and are enrolled in the benefits portal.",
            ),
            (
                "First week",
                "Mandatory security awareness training must be completed within 7 days of joining. "
                "New hires also meet their manager to agree a 30-60-90 day plan.",
            ),
            (
                "Access requests",
                "Access to tools is requested through the IT portal. "
                "Requests are processed within 2 business days.",
            ),
            (
                "Buddy programme",
                "Every new hire is paired with a buddy for their first 90 days. "
                "Buddies hold a weekly 30-minute check-in.",
            ),
        ],
    ),
    "data_retention_policy": (
        "md",
        "POL-LEG-002 Data Retention Policy",
        [
            (
                "Customer data",
                "Customer data is deleted within 30 days of contract termination. "
                "Backups containing customer data expire after a further 35 days.",
            ),
            (
                "Employee records",
                "Employee records are retained for 7 years after employment ends.",
            ),
            (
                "Financial records",
                "Financial records and invoices are retained for 8 years to meet audit requirements.",
            ),
            (
                "Email",
                "Corporate email is retained for 3 years and then permanently deleted.",
            ),
            (
                "Legal hold",
                "A legal hold issued by the Legal team suspends all scheduled deletion for the data in scope.",
            ),
            (
                "Data subject requests",
                "Requests to access or delete personal data under GDPR must be answered within 30 days.",
            ),
        ],
    ),
}


def write_txt(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    lines = [title.upper(), ""]
    for i, (heading, text) in enumerate(sections, start=1):
        lines += [f"{i}. {heading}", text, ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_md(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    lines = [f"# {title}", ""]
    for heading, text in sections:
        lines += [f"## {heading}", "", text, ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_docx(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    from docx import Document

    doc = Document()
    doc.add_heading(title, level=0)
    for heading, text in sections:
        doc.add_heading(heading, level=1)
        doc.add_paragraph(text)
    doc.save(str(path))


def write_pdf(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

    styles = getSampleStyleSheet()
    story = [Paragraph(title, styles["Title"]), Spacer(1, 12)]
    for i, (heading, text) in enumerate(sections, start=1):
        story += [Paragraph(f"{i}. {heading}", styles["Heading2"]), Paragraph(text, styles["BodyText"])]
        # Two sections per page so that page numbers are meaningful in citations.
        if i % 2 == 0 and i != len(sections):
            story.append(PageBreak())
    SimpleDocTemplate(str(path), pagesize=A4, title=title, author="Meridian Systems (fictional)").build(story)


WRITERS = {"txt": write_txt, "md": write_md, "docx": write_docx, "pdf": write_pdf}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (fmt, title, sections) in CORPUS.items():
        WRITERS[fmt](OUT / f"{name}.{fmt}", title, sections)
        print(f"wrote {name}.{fmt} ({len(sections)} sections)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
