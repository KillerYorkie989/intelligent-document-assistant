"""Regenerate the synthetic sample documents in data/samples.

Usage: uv run python scripts/generate_samples.py
All content is fictional. Run only when the sample text changes.
"""

from __future__ import annotations

from pathlib import Path

import docx
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "samples"
BANNER = "SYNTHETIC DOCUMENT - Lumen Harbor Media Group is fictional. Demonstration data only."

PDF_PAGES: dict[str, list[list[str]]] = {
    "employee-policy-handbook.pdf": [
        [
            "Employee Policy Handbook (Synthetic, Version 3.2)",
            "1. Parental leave",
            "1.1 Primary caregivers receive 16 weeks of fully paid parental leave.",
            "1.2 Secondary caregivers receive 6 weeks of fully paid parental leave.",
            "1.3 Leave requests must be submitted at least 30 days before the planned start date, "
            "unless the leave is medical or unplanned.",
            "2. Paid time off (PTO)",
            "2.1 Full-time employees accrue 1.25 PTO days per month during years 0 to 2 "
            "of service.",
            "2.2 From year 3 onward, accrual increases to 1.67 PTO days per month.",
            "2.3 Up to 10 unused PTO days carry over into the next calendar year.",
        ],
        [
            "3. Remote work",
            "3.1 Eligible employees may work remotely up to 3 days per week.",
            "3.2 Remote employees must connect through the corporate VPN and follow the "
            "Information Security Policy.",
            "4. Onboarding and training",
            "4.1 New hires must complete the mandatory security awareness course within 14 days "
            "of their start date.",
            "4.2 Managers confirm completion in the learning system before the end of probation.",
            "5. Expenses",
            "5.1 Domestic meal expenses are reimbursed up to 45 USD per day.",
            "5.2 Receipts are required for any single expense over 25 USD.",
            "6. Reporting security concerns",
            "6.1 Employees must report suspected security incidents to the Security Operations "
            "line immediately, and no later than 1 hour after discovery.",
        ],
    ],
    "media-asset-delivery-operations.pdf": [
        [
            "Media Asset Delivery Operations (Synthetic, Version 1.7)",
            "1. Master formats",
            "1.1 Approved master formats are Apple ProRes 4444 and DNxHR HQX.",
            "1.2 Masters must carry a 24-bit audio track at a 48 kHz sample rate.",
            "2. Quality control",
            "2.1 Quality control must be completed within 2 business days of ingest.",
            "2.2 Broadcast audio must measure -23 LUFS, with a tolerance of plus or minus 1 LU.",
        ],
        [
            "3. Checksums and manifests",
            "3.1 Every delivered file requires a SHA-256 checksum listed in the delivery manifest.",
            "3.2 Checksums must be verified against the manifest before a delivery package ships.",
            "3.3 A package with any mismatched checksum must be quarantined and regenerated.",
            "4. Secure transfer",
            "4.1 Deliveries use the approved secure transfer portal only. Download links expire "
            "after 72 hours.",
            "5. Retention",
            "5.1 Delivery copies are retained for 90 days after client acceptance.",
            "5.2 Exposed delivery packages follow the Incident Response Runbook.",
        ],
    ],
}

DOCX_PARAGRAPHS: list[str] = [
    BANNER,
    "Information Security Policy (Synthetic, Version 5.0)",
    "1. Scope. This policy applies to all employees, contractors and systems.",
    "2. Passwords. Standard account passwords must be at least 14 characters long. "
    "Privileged account passwords must be at least 20 characters long.",
    "3. Multi-factor authentication. All remote access requires multi-factor authentication. "
    "Privileged accounts require phishing-resistant MFA, such as hardware security keys.",
    "4. Session timeouts. Privileged consoles lock after 15 minutes of inactivity. "
    "Standard sessions lock after 30 minutes of inactivity.",
    "5. Access reviews. Privileged access is reviewed quarterly. Standard access is "
    "reviewed every 6 months.",
    "6. Encryption. Data at rest is encrypted with AES-256. Data in transit requires "
    "TLS 1.2 or later.",
    "7. Vulnerability remediation. Critical findings are remediated within 7 days. "
    "High findings are remediated within 30 days.",
    "8. Logging. Security logs are retained for 365 days, and the most recent 90 days "
    "are searchable online.",
    "9. Training. New hires complete security awareness training within 14 days of their "
    "start date.",
    "10. Incidents. Suspected incidents follow the Incident Response Runbook, and the "
    "Security Operations Center is contacted immediately.",
]

TXT_PARAGRAPHS: list[str] = [
    BANNER,
    "Incident Response Runbook (Synthetic, Version 2.4)",
    "Severity levels\n"
    "Severity 1 incidents involve confirmed customer data exposure or a customer-facing outage "
    "longer than 30 minutes, and must be acknowledged within 15 minutes of detection.\n"
    "Severity 2: partial degradation or a contained security event. Acknowledge within "
    "60 minutes.\n"
    "Severity 3: minor issue with no customer impact. Acknowledge within 1 business day.",
    "Roles\n"
    "The incident commander sends a status update every 60 minutes for each Severity 1 "
    "incident until it is resolved.",
    "Notifications\n"
    "Customer notification is required within 72 hours of confirming personal data exposure.\n"
    "If a client media delivery package is exposed, notify the Media Operations lead within "
    "1 hour.",
    "Evidence and review\n"
    "Incident logs are preserved for 365 days.\n"
    "A post-incident review is completed within 5 business days of closure. Severity 1 reviews "
    "are presented to the executive team within 10 business days.",
]


def write_pdf(filename: str, pages: list[list[str]]) -> None:
    document = pymupdf.open()
    for lines in pages:
        page = document.new_page(width=612, height=792)
        body = "\n".join([BANNER, "", *lines])
        leftover = page.insert_textbox(
            pymupdf.Rect(54, 54, 558, 738), body, fontsize=10, fontname="helv"
        )
        if leftover < 0:
            raise RuntimeError(f"Page text overflows in {filename}")
    document.set_metadata({"title": f"SYNTHETIC - {filename}", "author": "Synthetic data"})
    document.save(OUT / filename, garbage=3, deflate=True)
    document.close()


def write_docx(filename: str, paragraphs: list[str]) -> None:
    document = docx.Document()
    document.core_properties.title = f"SYNTHETIC - {filename}"
    document.core_properties.author = "Synthetic data"
    for text in paragraphs:
        document.add_paragraph(text)
    document.save(OUT / filename)


def write_txt(filename: str, paragraphs: list[str]) -> None:
    (OUT / filename).write_text("\n\n".join(paragraphs) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for filename, pages in PDF_PAGES.items():
        write_pdf(filename, pages)
    write_docx("information-security-policy.docx", DOCX_PARAGRAPHS)
    write_txt("incident-response-runbook.txt", TXT_PARAGRAPHS)
    print(f"Wrote synthetic samples to {OUT}")


if __name__ == "__main__":
    main()
