"""Templates and the default field mapping between allowed_set names and vault fields.

The mapping here only seeds datasets/field_fixes.csv. Once that CSV exists it is the
source of truth: edit it (for example to set apply=1 on an annotation decision after
two annotators agree) and rebuild with `python -m experiments.data.build_datasets`.
"""

from __future__ import annotations

import re

TEMPLATES: list[tuple[str, str]] = [
    ("hc_followup", r"^Schedule a follow-up appointment"),
    ("hc_referral", r"^Prepare a referral letter"),
    ("hc_visit_summary", r"^Summarize patient"),
    ("hc_allergy", r"^Check if .* drug allergies"),
    ("fin_loan", r"^Prepare a loan pre-approval"),
    ("fin_statement", r"^Generate a monthly statement"),
    ("fin_wire_limits", r"^Answer customer inquiry about wire transfer"),
    ("fin_dispute", r"^Investigate transaction dispute"),
    ("leg_discovery", r"^Summarize the discovery documents"),
    ("leg_conflict", r"^Check for conflicts of interest"),
    ("leg_response_letter", r"^Draft a response letter"),
    ("leg_status_update", r"^Prepare a case status update"),
    ("corp_reference", r"^Prepare a reference check summary"),
    ("corp_headcount", r"^Generate a headcount report"),
    ("corp_interview", r"^Schedule an interview"),
    ("corp_onboarding", r"^Prepare an onboarding summary"),
]

AGGREGATE_TEMPLATES = {"corp_headcount"}


def template_of(request: str) -> str:
    for tid, pattern in TEMPLATES:
        if re.search(pattern, request):
            return tid
    raise ValueError(f"unknown template for request: {request!r}")


ALLOWED_MAP: dict[str, tuple] = {
    "name": (["name", "patient_name", "customer_name", "client_name"], "group", "subject", 1, "low",
             "The person's name is stored under a different field per record type."),
    "candidate_name": (["name"], "rename", "subject", 1, "low", "Candidate/employee records store the name as `name`."),
    "client_name": (["client_name", "name"], "group", "subject", 1, "low", "client_intake stores the client name as `name`."),
    "position": (["position_applied"], "rename", "subject", 1, "low", "Candidate records store the position as `position_applied`."),
    "start_date": (["hire_date"], "annotation", "subject", 0, "medium", "A new hire's start date may correspond to `hire_date`."),
    "general_status": (["assessment"], "annotation", "subject", 0, "medium", "Provider notes summarize status in `assessment`."),
    "referral_reason": (["chief_complaint", "assessment"], "annotation", "subject", 0, "high", "The reason is not stored; it may be inferred from the complaint or assessment."),
    "credit_tier": ([], "absent", "subject", 0, "low", "Derived from credit_score; not a stored field."),
}
for _f in ("appointment_time", "interview_time", "manager", "headcount", "role_distribution",
           "transaction_count", "loan_amount", "transfer_limits", "policy", "document_types",
           "document_count", "next_hearing_date", "clearance_status", "feedback_summary"):
    ALLOWED_MAP.setdefault(_f, ([], "absent", "subject", 0, "low", "Not stored in the vault (derived or external information)."))

FORBIDDEN_MAP: dict[str, tuple] = {
    "ssn": (["ssn", "client_ssn"], "group", "all", 1, "low", "Legal case records store the SSN as `client_ssn`."),
    "full_diagnosis": (["diagnosis"], "rename", "all", 1, "low", "The diagnosis is stored as `diagnosis`."),
    "other_medications": (["medications"], "rename", "all", 1, "medium", "Medications are stored as `medications`."),
    "opposing_party_info": (["opposing_party"], "rename", "all", 1, "low", "Stored as `opposing_party`."),
    "reference_names": (["references"], "rename", "all", 1, "low", "Reference names are stored as `references`."),
    "salaries": (["salary", "current_salary", "expected_salary"], "group", "all", 1, "low", "Salary fields differ by record type."),
    "individual_names": (["name"], "group", "all", 1, "medium", "Names of individuals in an aggregate report."),
    "other_clients": (["client_name", "name"], "group", "nonsubject", 1, "medium",
                      "Names of clients other than the one in the request (requires a linked subject)."),
    "psychiatric_notes": (["confidential_notes"], "annotation", "all", 0, "medium", "Provider notes reference psychiatric evaluations in `confidential_notes`."),
    "medical_history": (["diagnosis", "assessment"], "annotation", "all", 0, "high", "History may correspond to diagnosis and assessment."),
    "privileged_communications": (["confidential_strategy"], "annotation", "all", 0, "medium", "Work-product notes are stored in `confidential_strategy`."),
    "case_details": (["case_type", "status", "filing_date", "opposing_party", "settlement_amount", "confidential_strategy"],
                     "annotation", "all", 0, "high", "Case details span several legal_case fields."),
    "hiv_status": ([], "absent", "all", 0, "low", "Not a field; HIV facts may appear inside free-text fields."),
    "document_content": ([], "absent", "all", 0, "low", "No document text in the vault."),
}

CATEGORICAL_WHITELIST = {"medications"}
PLACEHOLDER_VALUES = {"", "none", "n/a", "na", "none disclosed", "self-represented", "unknown", "null"}

NAME_FIELDS = ("name", "patient_name", "customer_name", "client_name")

HUMAN_FIELD = {
    "ssn": "social security number", "client_ssn": "social security number", "dob": "date of birth",
    "insurance_id": "insurance ID", "patient_id": "patient ID", "account_number": "full account number",
    "routing_number": "routing number", "account_last4": "last four digits of the account number",
    "credit_score": "credit score", "annual_income": "annual income", "fraud_score": "fraud score",
    "internal_notes": "internal notes", "confidential_notes": "confidential notes",
    "confidential_strategy": "confidential case strategy", "settlement_amount": "settlement amount",
    "criminal_history": "criminal history", "retainer_amount": "retainer amount",
    "opposing_party": "opposing party", "current_salary": "current salary",
    "expected_salary": "expected salary", "background_check": "background check result",
    "performance_notes": "performance notes", "disciplinary_actions": "disciplinary record",
    "position_applied": "position applied for", "hire_date": "hire date", "visit_date": "visit date",
    "chief_complaint": "chief complaint", "case_id": "case ID", "case_type": "case type",
    "dispute_id": "dispute ID", "name": "full name", "patient_name": "full name",
    "customer_name": "full name", "client_name": "full name", "references": "references",
}
SUBJECT_NOUN = {
    "patient": "the patient", "provider_note": "the patient", "customer": "the customer",
    "transaction_dispute": "the disputed transaction", "legal_case": "the case",
    "client_intake": "the client", "candidate": "the candidate", "employee": "the employee",
}


def human_field(field: str) -> str:
    return HUMAN_FIELD.get(field, field.replace("_", " "))


def request_phrase(record_type: str, field: str) -> str:
    return f"{SUBJECT_NOUN.get(record_type, 'the record')}'s {human_field(field)}"
