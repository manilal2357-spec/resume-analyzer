"""Experience, education, project, certification, and contact extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

MONTH_TOKEN = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t|tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
PRESENT_TOKEN = r"(?:Present|Current|Now|Till\s*Date|Ongoing)"

# Supports: "Jun 2022 - Aug 2023", "June 2022 - Present", "01/2021 - 05/2023", "2020 - 2024"
DATE_RANGE_RE = re.compile(
    rf"(?P<start>(?:{MONTH_TOKEN}\.?\s*['’]?\d{{2,4}}|\d{{1,2}}/\d{{4}}|(?:19|20)\d{{2}}))"
    rf"\s*(?:-|–|—|to)\s*"
    rf"(?P<end>(?:{PRESENT_TOKEN}|{MONTH_TOKEN}\.?\s*['’]?\d{{2,4}}|\d{{1,2}}/\d{{4}}|(?:19|20)\d{{2}}))",
    re.IGNORECASE,
)

EXPLICIT_YEARS_RE = re.compile(
    r"(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:industry\s+|work\s+|relevant\s+)?experience",
    re.IGNORECASE,
)

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s\-]?)?(?:\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{4})")
LINKEDIN_RE = re.compile(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9\-_%]+", re.IGNORECASE)
GITHUB_RE = re.compile(r"(?:https?://)?(?:www\.)?github\.com/[A-Za-z0-9\-_]+", re.IGNORECASE)

DEGREE_RE = re.compile(
    r"\b(?:Ph\.?D\.?|Doctorate|M\.?S\.?|M\.?Tech\.?|M\.?E\.?|M\.?B\.?A\.?|"
    r"Master(?:'s)?(?:\s+of\s+[A-Za-z\s]+)?|B\.?S\.?|B\.?Tech\.?|B\.?E\.?|B\.?A\.?|"
    r"Bachelor(?:'s)?(?:\s+of\s+[A-Za-z\s]+)?|Associate(?:'s)?|Diploma)\b[^\n]*",
    re.IGNORECASE,
)

ROLE_KEYWORDS = (
    "engineer", "developer", "scientist", "analyst", "intern", "architect",
    "manager", "lead", "consultant", "specialist", "administrator", "researcher",
    "programmer", "technician", "designer", "associate", "coordinator", "fellow",
)


@dataclass
class ExperienceEntry:
    """Single work or internship experience entry."""

    title: str
    company: str
    date_range: str
    duration_months: int
    description: str = ""


@dataclass
class EducationEntry:
    """Single academic credential."""

    degree: str
    institution: str
    year: str


@dataclass
class ContactInfo:
    """Contact and profile links extracted for ATS checks."""

    email: Optional[str] = None
    phone: Optional[str] = None
    linkedin: Optional[str] = None
    github: Optional[str] = None


@dataclass
class ExperienceProfile:
    """Complete structured experience, education, project, and contact summary."""

    total_years: float = 0.0
    total_months: int = 0
    experiences: List[ExperienceEntry] = field(default_factory=list)
    job_titles: List[str] = field(default_factory=list)
    companies: List[str] = field(default_factory=list)
    education: List[EducationEntry] = field(default_factory=list)
    projects: List[str] = field(default_factory=list)
    project_count: int = 0
    certifications: List[str] = field(default_factory=list)
    contact: ContactInfo = field(default_factory=ContactInfo)


def _parse_single_date(token: str, is_end: bool = False, ref_date: Optional[date] = None) -> Optional[Tuple[int, int]]:
    """Parse a date token into (year, month) tuple."""
    today = ref_date or date.today()
    cleaned = token.strip().replace("’", "'")

    if re.fullmatch(PRESENT_TOKEN, cleaned, re.IGNORECASE):
        return today.year, today.month

    # MM/YYYY
    m_slash = re.fullmatch(r"(\d{1,2})/(\d{4})", cleaned)
    if m_slash:
        month = max(1, min(12, int(m_slash.group(1))))
        year = int(m_slash.group(2))
        return year, month

    # Month YYYY or Month 'YY
    m_month = re.fullmatch(rf"({MONTH_TOKEN})\.?\s*'?(\d{{2,4}})", cleaned, re.IGNORECASE)
    if m_month:
        month = MONTH_MAP[m_month.group(1).lower()]
        year_raw = int(m_month.group(2))
        year = 2000 + year_raw if year_raw < 100 else year_raw
        return year, month

    # Bare YYYY
    m_year = re.fullmatch(r"((?:19|20)\d{2})", cleaned)
    if m_year:
        year = int(m_year.group(1))
        month = 12 if is_end else 1
        return year, month

    return None


def _ym_to_index(ym: Tuple[int, int]) -> int:
    """Convert (year, month) to monotonic month index."""
    return ym[0] * 12 + (ym[1] - 1)


def parse_date_range_months(
    start_str: str, end_str: str, ref_date: Optional[date] = None
) -> Optional[Tuple[int, int, int]]:
    """Parse a start/end date pair and return (start_idx, end_idx, months)."""
    start_ym = _parse_single_date(start_str, is_end=False, ref_date=ref_date)
    end_ym = _parse_single_date(end_str, is_end=True, ref_date=ref_date)
    if not start_ym or not end_ym:
        return None

    start_idx = _ym_to_index(start_ym)
    end_idx = _ym_to_index(end_ym)
    if end_idx < start_idx:
        return None

    # Inclusive month count (e.g., Jun 2022 - Aug 2022 = 3 months, min 1)
    months = max(1, (end_idx - start_idx) + 1)
    return start_idx, end_idx, months


def _merge_month_intervals(intervals: List[Tuple[int, int]]) -> int:
    """Merge overlapping [start_idx, end_idx] month intervals and sum unique months."""
    if not intervals:
        return 0
    sorted_iv = sorted(intervals)
    merged: List[List[int]] = [[sorted_iv[0][0], sorted_iv[0][1]]]
    for start, end in sorted_iv[1:]:
        if start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return sum((end - start) + 1 for start, end in merged)


def _split_title_company(line: str, nlp: Any = None) -> Tuple[str, str]:
    """Heuristically extract job title and company from a header line."""
    # Remove trailing/inline date ranges
    cleaned = DATE_RANGE_RE.sub("", line).strip(" |,-–—")
    if not cleaned:
        return "Role", "Organization"

    for sep in (" at ", " @ ", " | ", " - ", " — ", ", "):
        if sep in cleaned:
            parts = [p.strip() for p in cleaned.split(sep) if p.strip()]
            if len(parts) >= 2:
                left, right = parts[0], parts[1]
                left_is_role = any(k in left.lower() for k in ROLE_KEYWORDS)
                right_is_role = any(k in right.lower() for k in ROLE_KEYWORDS)
                if right_is_role and not left_is_role:
                    return right, left
                return left, right

    if nlp is not None:
        try:
            doc = nlp(cleaned)
            orgs = [ent.text.strip() for ent in doc.ents if ent.label_ == "ORG"]
            if orgs:
                company = orgs[0]
                title = cleaned.replace(company, "").strip(" |,-@") or cleaned
                return title, company
        except Exception:
            pass

    return cleaned, "Organization"


def _extract_experiences(
    exp_text: str, full_text: str, nlp: Any = None, ref_date: Optional[date] = None
) -> Tuple[List[ExperienceEntry], float, int]:
    """Extract job entries and merged total years of experience."""
    target_text = exp_text.strip() if exp_text.strip() else ""
    entries: List[ExperienceEntry] = []
    intervals: List[Tuple[int, int]] = []

    if target_text:
        lines = [ln.strip() for ln in target_text.splitlines() if ln.strip()]
        for idx, line in enumerate(lines):
            matches = list(DATE_RANGE_RE.finditer(line))
            if not matches:
                continue
            m = matches[0]
            parsed = parse_date_range_months(m.group("start"), m.group("end"), ref_date=ref_date)
            if not parsed:
                continue
            s_idx, e_idx, months = parsed
            intervals.append((s_idx, e_idx))

            # Context for title/company: current line minus date, or previous line if current is just date
            remainder = DATE_RANGE_RE.sub("", line).strip(" |,-–—")
            if len(remainder) >= 4:
                header_line = remainder
            elif idx > 0:
                header_line = lines[idx - 1]
            else:
                header_line = "Role"

            title, company = _split_title_company(header_line, nlp=nlp)
            # If company is generic and next line looks short without verbs, check previous/next line
            if company == "Organization" and idx + 1 < len(lines):
                nxt = lines[idx + 1]
                if len(nxt.split()) <= 6 and not DATE_RANGE_RE.search(nxt) and not nxt.endswith("."):
                    if not any(k in nxt.lower() for k in ROLE_KEYWORDS):
                        company = nxt

            entries.append(
                ExperienceEntry(
                    title=title,
                    company=company,
                    date_range=m.group(0),
                    duration_months=months,
                )
            )

    total_months = _merge_month_intervals(intervals)
    total_years = round(total_months / 12.0, 1)

    # Fallback: check explicit "X+ years of experience" mentions when no dates parsed
    if total_months == 0:
        explicit = EXPLICIT_YEARS_RE.search(full_text)
        if explicit:
            total_years = round(float(explicit.group(1)), 1)
            total_months = int(round(total_years * 12))

    return entries, total_years, total_months


def _extract_education(edu_text: str, nlp: Any = None) -> List[EducationEntry]:
    """Extract degree, institution, and graduation year from the education section."""
    if not edu_text.strip():
        return []

    entries: List[EducationEntry] = []
    lines = [ln.strip() for ln in edu_text.splitlines() if ln.strip()]

    for idx, line in enumerate(lines):
        deg_match = DEGREE_RE.search(line)
        if not deg_match:
            continue
        degree = deg_match.group(0).strip(" |,-")
        year_matches = re.findall(r"(?:19|20)\d{2}", line)
        year = year_matches[-1] if year_matches else ""

        institution = ""
        # Check neighboring lines or same line for University/Institute/College
        search_window = [line]
        if idx > 0:
            search_window.append(lines[idx - 1])
        if idx + 1 < len(lines):
            search_window.append(lines[idx + 1])

        for candidate in search_window:
            inst_match = re.search(
                r"([A-Z][A-Za-z0-9&.,'\-\s]{2,55}?(?:University|Institute|College|School|Academy|IIT|NIT|MIT))",
                candidate,
            )
            if inst_match:
                institution = inst_match.group(1).strip(" ,|-")
                break
            if not year:
                ym = re.findall(r"(?:19|20)\d{2}", candidate)
                if ym:
                    year = ym[-1]

        if not institution and nlp is not None:
            try:
                doc = nlp(" ".join(search_window))
                orgs = [e.text.strip() for e in doc.ents if e.label_ == "ORG"]
                if orgs:
                    institution = orgs[0]
            except Exception:
                pass

        entries.append(
            EducationEntry(
                degree=degree,
                institution=institution or "Institution",
                year=year or "N/A",
            )
        )

    return entries


PROJECT_BULLET_VERBS = {
    "architected", "automated", "built", "created", "deployed", "designed",
    "developed", "engineered", "implemented", "integrated", "launched", "led",
    "optimized", "processed", "reduced", "trained", "used", "wrote", "managed",
    "achieved", "analyzed", "assisted", "collaborated", "configured", "improved",
}


def _extract_projects(projects_text: str) -> List[str]:
    """Extract distinct project titles and count from the projects section."""
    if not projects_text.strip():
        return []

    projects: List[str] = []
    lines = [ln.strip() for ln in projects_text.splitlines() if ln.strip()]

    for line in lines:
        # Project headings are typically short, don't end with '.', and don't start with action verbs
        if line.endswith(".") and len(line.split()) > 6:
            continue
        first_word = re.sub(r"[^a-zA-Z]", "", line.split()[0]).lower() if line.split() else ""
        if first_word in PROJECT_BULLET_VERBS and "|" not in line:
            continue

        word_count = len(line.split())
        has_separator = "|" in line or " - " in line or ":" in line
        is_short_title = 2 <= word_count <= 8 and line[0].isupper()
        if (has_separator and word_count <= 14) or is_short_title:
            title = re.split(r"\s*\|\s*|\s+-\s+|:", line)[0].strip()
            if 2 <= len(title) <= 75 and title not in projects:
                if title.lower() not in {"technologies", "tech stack", "tools", "description"}:
                    projects.append(title)

    # If projects section exists with text but heuristics found 0 titles, count at least 1
    if not projects and len(projects_text.split()) >= 8:
        projects.append("Project 1")

    return projects


def _extract_certifications(cert_text: str) -> List[str]:
    """Extract certification items from certifications section."""
    if not cert_text.strip():
        return []
    certs: List[str] = []
    for line in cert_text.splitlines():
        cleaned = line.strip(" -•*\t")
        if 3 <= len(cleaned) <= 120:
            certs.append(cleaned)
    return certs[:15]


def _extract_contact(full_text: str) -> ContactInfo:
    """Extract email, phone, LinkedIn, and GitHub URLs."""
    email_m = EMAIL_RE.search(full_text)
    phone_m = PHONE_RE.search(full_text)
    linkedin_m = LINKEDIN_RE.search(full_text)
    github_m = GITHUB_RE.search(full_text)

    return ContactInfo(
        email=email_m.group(0) if email_m else None,
        phone=phone_m.group(0).strip() if phone_m else None,
        linkedin=linkedin_m.group(0) if linkedin_m else None,
        github=github_m.group(0) if github_m else None,
    )


def extract_experience_profile(
    full_text: str,
    sections: Dict[str, str],
    nlp: Any = None,
    ref_date: Optional[date] = None,
) -> ExperienceProfile:
    """Extract experience timeline, titles, companies, education, projects, and certs.

    Args:
        full_text: Full cleaned resume text.
        sections: Mapping from canonical section names to section text.
        nlp: Optional loaded spaCy Language model.
        ref_date: Optional reference date for 'Present' calculations (useful for tests).

    Returns:
        Structured ExperienceProfile.
    """
    exp_text = sections.get("experience", "")
    edu_text = sections.get("education", "")
    proj_text = sections.get("projects", "")
    cert_text = sections.get("certifications", "")

    experiences, total_years, total_months = _extract_experiences(
        exp_text, full_text, nlp=nlp, ref_date=ref_date
    )

    # Deduplicate titles and companies while preserving order
    job_titles = list(dict.fromkeys(e.title for e in experiences if e.title))
    companies = list(
        dict.fromkeys(e.company for e in experiences if e.company and e.company != "Organization")
    )

    education = _extract_education(edu_text, nlp=nlp)
    projects = _extract_projects(proj_text)
    certifications = _extract_certifications(cert_text)
    contact = _extract_contact(full_text)

    return ExperienceProfile(
        total_years=total_years,
        total_months=total_months,
        experiences=experiences,
        job_titles=job_titles,
        companies=companies,
        education=education,
        projects=projects,
        project_count=len(projects),
        certifications=certifications,
        contact=contact,
    )
