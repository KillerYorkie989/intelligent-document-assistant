"""Catalog of the bundled synthetic documents and the demonstration questions.

All documents describe Lumen Harbor Media Group, a fictional company. They are labeled
synthetic inside each file and must not be treated as real policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from intelligent_document_assistant.errors import IDAError

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "data" / "samples"


@dataclass(frozen=True)
class SampleDocument:
    filename: str
    title: str
    summary: str


SAMPLE_DOCUMENTS: tuple[SampleDocument, ...] = (
    SampleDocument(
        "employee-policy-handbook.pdf",
        "Employee Policy Handbook",
        "Parental leave, PTO accrual, remote work, expenses",
    ),
    SampleDocument(
        "information-security-policy.docx",
        "Information Security Policy",
        "Passwords, MFA, access reviews, encryption, logging",
    ),
    SampleDocument(
        "incident-response-runbook.txt",
        "Incident Response Runbook",
        "Severity levels, response targets, notifications",
    ),
    SampleDocument(
        "media-asset-delivery-operations.pdf",
        "Media Asset Delivery Operations",
        "Master formats, QC, SHA-256 checksums, secure transfer",
    ),
)


@dataclass(frozen=True)
class DemoCase:
    question: str
    expected_status: str
    expected_sources: frozenset[str]
    purpose: str


DEMO_CASES: tuple[DemoCase, ...] = (
    DemoCase(
        "How many weeks of paid parental leave does a primary caregiver receive?",
        "answered",
        frozenset({"employee-policy-handbook.pdf"}),
        "Specific employee policy",
    ),
    DemoCase(
        "What is the minimum password length for privileged accounts?",
        "answered",
        frozenset({"information-security-policy.docx"}),
        "Numerical security requirement",
    ),
    DemoCase(
        "Which MFA requirement applies to remote access, and how quickly must a Severity 1 "
        "incident be acknowledged?",
        "answered",
        frozenset({"information-security-policy.docx", "incident-response-runbook.txt"}),
        "Cross-document question",
    ),
    DemoCase(
        "Which checksum must be verified before a media delivery package ships?",
        "answered",
        frozenset({"media-asset-delivery-operations.pdf"}),
        "Media operations question",
    ),
    DemoCase(
        "What is the boiling point of tungsten in kelvin?",
        "insufficient_evidence",
        frozenset(),
        "Unrelated question",
    ),
)


def sample_bytes(filename: str) -> bytes:
    if filename not in {doc.filename for doc in SAMPLE_DOCUMENTS}:
        raise IDAError("Unknown sample document.")
    return (SAMPLE_DIR / filename).read_bytes()
