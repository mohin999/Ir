"""
query_expansion.py
------------------
Domain-aware query expansion for LTU chatbot.
Covers three domains: Admissions | Academic Calendar | Faculty/Professor

How it works:
1. Detect which domain the question belongs to
2. Expand the query with synonyms and related LTU-specific terms
3. Return expanded query + detected domain tag

No external API needed — pure rule-based expansion tuned for LTU.
"""

from __future__ import annotations
import re
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class ExpandedQuery:
    original: str
    expanded: str
    domain: str          # "admissions" | "calendar" | "faculty" | "general"
    added_terms: List[str]


# ── Domain keyword maps ───────────────────────────────────────────────────────
# Each entry: trigger keyword → expansion terms to add

ADMISSIONS_EXPANSIONS = {
    # Application process
    "apply":        ["apply", "application", "admission", "enroll", "register", "submit"],
    "application":  ["application", "apply", "admission", "form", "portal", "common app"],
    "admission":    ["admission", "apply", "acceptance", "enroll", "requirements"],
    "enroll":       ["enroll", "register", "admission", "apply", "matriculate"],

    # Fees & costs
    "fee":          ["fee", "cost", "price", "charge", "payment", "tuition", "application fee"],
    "cost":         ["cost", "fee", "tuition", "price", "expense", "charge"],
    "tuition":      ["tuition", "cost", "fee", "price", "semester cost", "annual cost"],
    "price":        ["price", "cost", "fee", "tuition", "charge"],

    # Requirements
    "requirement":  ["requirement", "criteria", "prerequisite", "needed", "must", "eligibility"],
    "gpa":          ["gpa", "grade point average", "academic record", "grades", "academic performance"],
    "gre":          ["gre", "graduate record exam", "test score", "standardized test"],
    "gmat":         ["gmat", "graduate management admission test", "test score", "business school test"],
    "sat":          ["sat", "scholastic assessment test", "standardized test", "test score", "test optional"],
    "act":          ["act", "american college testing", "standardized test", "test optional", "test score"],
    "toefl":        ["toefl", "english proficiency", "english test", "language requirement", "ielts"],
    "ielts":        ["ielts", "english proficiency", "toefl", "language requirement", "english test"],

    # Student types
    "international": ["international", "foreign", "visa", "f1", "j1", "toefl", "ielts", "global"],
    "transfer":     ["transfer", "transferring", "credit transfer", "previous college", "community college"],
    "graduate":     ["graduate", "masters", "ms", "mba", "doctoral", "phd", "postgraduate"],
    "undergraduate": ["undergraduate", "bachelors", "bs", "ba", "first year", "freshman", "ug"],
    "doctoral":     ["doctoral", "phd", "doctor of philosophy", "dissertation", "graduate"],
    "freshman":     ["freshman", "first year", "new student", "high school", "undergraduate"],

    # Deadlines
    "deadline":     ["deadline", "due date", "last date", "by when", "application deadline", "cutoff"],
    "when":         ["when", "deadline", "date", "schedule", "timeline", "by when"],

    # Financial aid
    "financial":    ["financial aid", "scholarship", "grant", "funding", "fafsa", "loan", "aid"],
    "scholarship":  ["scholarship", "merit aid", "grant", "financial aid", "award", "funding"],
    "fafsa":        ["fafsa", "financial aid", "federal aid", "grant", "need-based aid"],
    "aid":          ["financial aid", "scholarship", "grant", "fafsa", "funding", "assistance"],

    # Specific LTU terms
    "ltu":          ["ltu", "lawrence tech", "lawrence technological university", "southfield michigan"],
    "honors":       ["honors program", "honors college", "high achieving", "merit", "academic excellence"],
    "dual":         ["dual enrollment", "early college", "high school", "concurrent enrollment"],
}

CALENDAR_EXPANSIONS = {
    # Semesters
    "semester":     ["semester", "term", "session", "academic period", "quarter"],
    "fall":         ["fall", "autumn", "fall semester", "august", "september", "october"],
    "spring":       ["spring", "spring semester", "january", "february", "march"],
    "summer":       ["summer", "summer semester", "may", "june", "july"],

    # Events & dates
    "registration": ["registration", "enroll", "sign up", "course registration", "add drop"],
    "final":        ["final exam", "finals", "final examination", "exam week", "end of semester"],
    "exam":         ["exam", "examination", "test", "midterm", "final", "assessment"],
    "midterm":      ["midterm", "mid-semester exam", "midterm exam", "mid-term"],
    "holiday":      ["holiday", "break", "recess", "no class", "off", "closed"],
    "break":        ["break", "holiday", "recess", "vacation", "thanksgiving", "winter break"],
    "commencement": ["commencement", "graduation", "ceremony", "convocation", "diploma"],
    "graduation":   ["graduation", "commencement", "degree completion", "ceremony", "convocation"],

    # Academic calendar terms
    "add":          ["add", "drop", "add/drop", "course change", "registration change"],
    "drop":         ["drop", "withdraw", "withdrawal", "add/drop", "course change"],
    "withdraw":     ["withdraw", "withdrawal", "drop", "late withdrawal", "W grade"],
    "start":        ["start date", "begin", "first day", "semester start", "classes begin"],
    "end":          ["end date", "last day", "semester end", "classes end", "final day"],
    "orientation":  ["orientation", "new student orientation", "welcome week", "onboarding"],
}

FACULTY_EXPANSIONS = {
    # Faculty titles
    "professor":    ["professor", "faculty", "instructor", "lecturer", "teacher", "dr", "doctor"],
    "faculty":      ["faculty", "professor", "instructor", "staff", "academic staff", "teacher"],
    "instructor":   ["instructor", "professor", "faculty", "lecturer", "teacher"],
    "advisor":      ["advisor", "academic advisor", "faculty advisor", "counselor", "mentor"],

    # Research
    "research":     ["research", "publication", "project", "study", "investigation", "lab"],
    "lab":          ["lab", "laboratory", "research lab", "research center", "institute"],

    # Departments
    "engineering":  ["engineering", "college of engineering", "mechanical", "electrical", "civil", "ece", "me"],
    "computer":     ["computer science", "cs", "computing", "software", "programming", "it", "information technology"],
    "business":     ["business", "mba", "management", "finance", "marketing", "cobit", "accounting"],
    "architecture": ["architecture", "design", "college of architecture", "urban design"],
    "health":       ["health sciences", "physician assistant", "pa program", "biomedical", "nursing"],
    "math":         ["mathematics", "math", "statistics", "calculus", "algebra"],

    # Contact
    "contact":      ["contact", "email", "phone", "office", "office hours", "reach", "meet"],
    "office":       ["office", "office hours", "location", "room", "building", "contact"],
    "email":        ["email", "contact", "reach", "communicate", "address"],
    "hours":        ["office hours", "availability", "schedule", "when available", "meet"],
}

# ── Domain detection ──────────────────────────────────────────────────────────

ADMISSIONS_SIGNALS = {
    "apply", "application", "admission", "enroll", "fee", "cost", "tuition",
    "gpa", "gre", "gmat", "sat", "act", "toefl", "ielts", "international",
    "transfer", "graduate", "undergraduate", "doctoral", "freshman", "deadline",
    "scholarship", "financial", "fafsa", "aid", "honors", "dual", "requirement",
    "acceptance", "accept", "reject", "admit", "visa", "f1", "j1",
}

CALENDAR_SIGNALS = {
    "semester", "fall", "spring", "summer", "registration", "final", "exam",
    "midterm", "holiday", "break", "commencement", "graduation", "calendar",
    "schedule", "add", "drop", "withdraw", "orientation", "start", "end",
    "week", "date", "when does", "begin", "end of", "last day", "first day",
}

FACULTY_SIGNALS = {
    "professor", "faculty", "instructor", "advisor", "research", "lab",
    "department", "engineering", "computer", "business", "architecture",
    "health", "math", "contact", "office", "email", "hours", "dr", "doctor",
    "teach", "course", "class taught", "who teaches",
}


def detect_domain(question: str) -> str:
    """Detect which LTU domain the question belongs to."""
    q_lower = question.lower()
    words = set(re.findall(r'\b\w+\b', q_lower))

    adm_score = len(words & ADMISSIONS_SIGNALS)
    cal_score = len(words & CALENDAR_SIGNALS)
    fac_score = len(words & FACULTY_SIGNALS)

    scores = {"admissions": adm_score, "calendar": cal_score, "faculty": fac_score}
    best = max(scores, key=scores.get)

    # Only label if at least one signal matched
    return best if scores[best] > 0 else "general"


def expand_query(question: str) -> ExpandedQuery:
    """
    Expand a user query with domain-specific synonyms.
    Returns the expanded query string and detected domain.
    """
    domain = detect_domain(question)
    q_lower = question.lower()
    words = re.findall(r'\b\w+\b', q_lower)

    added_terms: List[str] = []

    # Select expansion map based on domain
    expansion_maps = []
    if domain == "admissions" or domain == "general":
        expansion_maps.append(ADMISSIONS_EXPANSIONS)
    if domain == "calendar" or domain == "general":
        expansion_maps.append(CALENDAR_EXPANSIONS)
    if domain == "faculty" or domain == "general":
        expansion_maps.append(FACULTY_EXPANSIONS)

    # Collect expansions for matching words
    seen = set(words)
    for word in words:
        for exp_map in expansion_maps:
            if word in exp_map:
                for term in exp_map[word]:
                    if term not in seen:
                        added_terms.append(term)
                        seen.add(term)

    # Always add LTU context
    ltu_context = ["LTU", "Lawrence Technological University", "Southfield Michigan"]
    for t in ltu_context:
        if t.lower() not in seen:
            added_terms.append(t)

    expanded = question + " " + " ".join(added_terms)

    return ExpandedQuery(
        original=question,
        expanded=expanded,
        domain=domain,
        added_terms=added_terms,
    )


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    tests = [
        "What is the application fee at LTU?",
        "When does fall semester start?",
        "Who teaches computer science?",
        "What TOEFL score do I need?",
        "What are the graduation requirements?",
    ]
    for q in tests:
        result = expand_query(q)
        print(f"\nQ: {q}")
        print(f"Domain: {result.domain}")
        print(f"Added: {result.added_terms[:6]}")
