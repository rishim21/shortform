"""Field catalog.

Each `Spec` describes one kind of question that shows up on job applications:
the different ways it gets worded, which input types it appears as, the option
lists real forms use, and how to answer it from a profile. Labels are computed
by code, so every synthetic example has an exact gold answer.

The same `match_spec` / `pick` logic is reused by the labeling tool to suggest
answers for real scraped forms.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from .normalize import MONTHS, UNKNOWN, norm
from .profiles import PROGRAMMING_LANGUAGES, SPOKEN_LANGUAGES, COMPANIES

# Input kinds. "yesno" is shown to the model as a single select.
TEXT, TEXTAREA, NUMBER, DATE, SELECT, YESNO, MULTI = (
    "text", "textarea", "number", "date", "select", "yesno", "multiselect",
)
KIND_NAMES = {
    TEXT: "text", TEXTAREA: "long text", NUMBER: "number", DATE: "date",
    SELECT: "single select", YESNO: "single select", MULTI: "multi select",
}

DECLINE = (r"decline|don'?t wish|do not wish|not wish to|prefer not|do not want|don'?t want|"
           r"choose not|not to (answer|disclose|say|self-identify)|rather not")


# ---------------------------------------------------------------- profile access

def get(p: dict, path: str) -> Any:
    cur: Any = p
    for part in path.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
    return cur


def latest_edu(p: dict) -> dict | None:
    eds = p.get("education") or []
    return max(eds, key=lambda e: e["end"]) if eds else None


def current_job(p: dict) -> dict | None:
    for job in p.get("experience") or []:
        if job.get("end") == "present":
            return job
    return None


def recent_job(p: dict) -> dict | None:
    jobs = p.get("experience") or []
    return max(jobs, key=lambda j: j["start"]) if jobs else None


def degree_level(degree: str) -> str:
    d = degree.lower()
    if d.startswith(("bachelor", "b.")):
        return "Bachelor's"
    if d.startswith(("master", "m.")):
        return "Master's"
    return "Doctorate"


# ---------------------------------------------------------------- rendering

def fmt_date(value: str, fmt: str | None) -> str | None:
    parts = value.split("-")
    y, m = parts[0], parts[1]
    d = parts[2] if len(parts) > 2 else None
    if fmt is None:
        return value
    if fmt == "MM/YYYY":
        return f"{m}/{y}"
    if fmt == "YYYY-MM":
        return f"{y}-{m}"
    if fmt == "Month YYYY":
        return f"{MONTHS[int(m) - 1].capitalize()} {y}"
    if d is None:
        return None  # a day-level format can't be filled from a month
    if fmt == "MM/DD/YYYY":
        return f"{m}/{d}/{y}"
    if fmt == "YYYY-MM-DD":
        return value
    raise ValueError(fmt)


def fmt_phone(raw: str, fmt: str | None) -> str | None:
    if fmt is None:
        return raw
    digits = re.sub(r"\D", "", raw)
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    if len(digits) != 10 or raw.strip().startswith(("+4", "+9")):
        return None  # only US numbers get reformatted
    a, b, c = digits[:3], digits[3:6], digits[6:]
    return {
        "XXX-XXX-XXXX": f"{a}-{b}-{c}",
        "(XXX) XXX-XXXX": f"({a}) {b}-{c}",
        "+1 XXX XXX XXXX": f"+1 {a} {b} {c}",
        "digits only": digits,
    }[fmt]


def text_render(value: Any, kind: str, fmt: str | None) -> str | None:
    return str(value)


# ---------------------------------------------------------------- option picking

def pick_regex(table: dict[Any, str]) -> Callable[[Any, list[str]], str | None]:
    """Pick the single option whose text matches the regex for `value`."""
    def pick(value: Any, options: list[str]) -> str | None:
        pattern = table.get(value)
        if pattern is None:
            return None
        hits = [o for o in options if re.search(pattern, norm(o))]
        return hits[0] if len(hits) == 1 else None
    return pick


def pick_yesno(value: Any, options: list[str]) -> str | None:
    pattern = r"^yes\b" if value else r"^no\b"
    hits = [o for o in options if re.search(pattern, norm(o))]
    return hits[0] if len(hits) == 1 else None


def pick_exact(value: Any, options: list[str]) -> str | None:
    hits = [o for o in options if norm(o) == norm(str(value))]
    return hits[0] if len(hits) == 1 else None


def pick_prefix(value: Any, options: list[str]) -> str | None:
    hits = [o for o in options if norm(o).startswith(norm(str(value)))]
    return hits[0] if len(hits) == 1 else None


def _range_of(option: str) -> tuple[float, float] | None:
    t = norm(option).replace("years", "").replace("year", "").replace("yrs", "").strip()
    if m := re.fullmatch(r"less than (\d+)", t):
        return (0, int(m.group(1)) - 0.5)
    if m := re.fullmatch(r"(?:more than|over) (\d+)", t):
        return (int(m.group(1)) + 0.5, 1e9)
    if m := re.fullmatch(r"(\d+)\s*(?:\+|or more)", t):
        return (int(m.group(1)), 1e9)
    if m := re.fullmatch(r"(\d+)\s*(?:-|to|–)\s*(\d+)", t):
        return (int(m.group(1)), int(m.group(2)))
    if m := re.fullmatch(r"(\d+)", t):
        return (int(m.group(1)), int(m.group(1)))
    return None


def pick_range(value: Any, options: list[str]) -> str | None:
    hits = []
    for o in options:
        r = _range_of(o)
        if r and r[0] <= float(value) <= r[1]:
            hits.append(o)
    return hits[0] if len(hits) == 1 else None


# ---------------------------------------------------------------- spec

@dataclass
class Spec:
    key: str
    labels: list[str]
    kinds: list[str]
    value: Callable[[dict], Any]
    render: Callable[[Any, str, str | None], str | None] = text_render
    formats: dict[str, list[str | None]] = field(default_factory=dict)
    option_sets: list[list[str]] = field(default_factory=list)
    pick: Callable[[Any, list[str]], str | None] | None = None
    dyn_options: Callable[[random.Random, Any], list[str]] | None = None
    weight: float = 1.0
    # regex used to recognize this field on real forms (labeling tool)
    match: str | None = None

    def labels_for(self, split: str) -> list[str]:
        """Every 4th wording is held out of training to test generalization."""
        if split == "train" and len(self.labels) >= 4:
            return [l for i, l in enumerate(self.labels) if i % 4 != 3]
        return self.labels


@dataclass
class Field:
    key: str
    label: str
    kind: str
    options: list[str] | None = None
    fmt: str | None = None

    def to_dict(self) -> dict:
        return {"key": self.key, "label": self.label, "kind": self.kind,
                "options": self.options, "format": self.fmt}


YES_NO = [["Yes", "No"], ["No", "Yes"], ["Yes", "No", "Prefer not to say"]]
MONTH_FORMATS = [None, "MM/YYYY", "YYYY-MM", "Month YYYY"]
DAY_FORMATS = [None, "MM/DD/YYYY", "YYYY-MM-DD", "MM/YYYY", "Month YYYY"]


def _phone_render(value: Any, kind: str, fmt: str | None) -> str | None:
    return fmt_phone(value, fmt)


def _date_render(value: Any, kind: str, fmt: str | None) -> str | None:
    return fmt_date(value, fmt)


def _salary_render(value: Any, kind: str, fmt: str | None) -> str | None:
    return str(value) if kind == NUMBER else f"${value:,}"


def _notice_render(value: Any, kind: str, fmt: str | None) -> str | None:
    if kind == NUMBER:
        return str(value)
    return "Immediately" if value == 0 else f"{value} weeks"


def _location_value(p: dict) -> str:
    a = get(p, "contact.address")
    if a["country"] == "United States":
        return f"{a['city']}, {a['state_code']}"
    return f"{a['city']}, {a['country']}"


def _state_render(value: Any, kind: str, fmt: str | None) -> str | None:
    full, code = value
    if fmt == "2-letter code":
        return code  # None for regions without a code -> falls back to the full name
    return full


def _state_value(p: dict) -> Any:
    a = get(p, "contact.address")
    if not a.get("state"):
        return None
    return (a["state"], a.get("state_code"))


def _multi_options(pool: list[str]) -> Callable[[random.Random, Any], list[str]]:
    def make(rng: random.Random, have: Any) -> list[str]:
        have = list(have or [])
        k = rng.randint(6, min(12, len(pool)))
        opts = set(rng.sample(pool, k))
        if have:
            opts.update(rng.sample(have, rng.randint(1, len(have))))
        ordered = [o for o in pool if o in opts]
        if rng.random() < 0.3:
            ordered.append("Other")
        return ordered
    return make


def _grad_year_options(rng: random.Random, value: Any) -> list[str]:
    center = int(value) if value else rng.randint(2020, 2029)
    start = center - rng.randint(0, 5)
    return [str(y) for y in range(start, start + 6)]


def _company(rng: random.Random) -> str:
    return rng.choice(COMPANIES)


SPECS: list[Spec] = [
    # --- identity
    Spec("first_name", ["First Name", "First name", "Legal First Name", "Given Name",
                        "Legal first name (as it appears on official documents)"],
         [TEXT], lambda p: get(p, "name.first"), weight=3,
         match=r"^(legal )?first name|given name"),
    Spec("last_name", ["Last Name", "Last name", "Surname", "Family Name", "Legal Last Name"],
         [TEXT], lambda p: get(p, "name.last"), weight=3,
         match=r"^(legal )?last name|surname|family name"),
    Spec("full_name", ["Full Name", "Name", "Full legal name", "Your name", "Candidate name"],
         [TEXT], lambda p: f"{get(p, 'name.first')} {get(p, 'name.last')}",
         match=r"^(full |your |candidate )?(legal )?name\b"),
    Spec("preferred_name", ["Preferred First Name", "Preferred name", "What name do you go by?",
                            "Preferred name (if different from legal name)", "Nickname"],
         [TEXT], lambda p: get(p, "name.preferred"),
         match=r"preferred (first )?name|go by|nickname"),
    Spec("pronouns", ["Pronouns", "What are your pronouns?", "Preferred pronouns", "Pronouns (optional)"],
         [TEXT, SELECT], lambda p: get(p, "pronouns"),
         option_sets=[["He/Him", "She/Her", "They/Them", "Prefer not to say"],
                      ["he/him/his", "she/her/hers", "they/them/theirs", "Other"]],
         pick=pick_prefix, match=r"pronoun"),
    # --- contact
    Spec("email", ["Email", "Email Address", "E-mail", "Your email", "Email address (we'll contact you here)"],
         [TEXT], lambda p: get(p, "contact.email"), weight=3, match=r"e-?mail"),
    Spec("phone", ["Phone", "Phone Number", "Mobile Phone", "Contact number", "Phone number (mobile preferred)"],
         [TEXT], lambda p: get(p, "contact.phone"), render=_phone_render,
         formats={TEXT: [None, None, "XXX-XXX-XXXX", "(XXX) XXX-XXXX", "+1 XXX XXX XXXX", "digits only"]},
         weight=2.5, match=r"phone|mobile|contact number"),
    Spec("city", ["City", "Current city", "City of residence", "What city do you live in?"],
         [TEXT], lambda p: get(p, "contact.address.city"), match=r"^(current )?city\b|city of residence"),
    Spec("state", ["State", "State/Province", "State or province", "Current state of residence"],
         [TEXT], _state_value, render=_state_render,
         formats={TEXT: [None, None, "2-letter code"]}, match=r"^(current )?state\b|province"),
    Spec("country", ["Country", "Country of residence", "Which country do you currently live in?",
                     "Country you're based in"],
         [TEXT, SELECT], lambda p: get(p, "contact.address.country"),
         option_sets=[["United States", "Canada", "United Kingdom", "India", "Germany", "Other"],
                      ["Canada", "Germany", "India", "United Kingdom", "United States of America"]],
         pick=pick_regex({"United States": r"^united states", "Canada": r"^canada",
                          "United Kingdom": r"^united kingdom", "India": r"^india",
                          "Germany": r"^germany"}),
         match=r"^country|which country"),
    Spec("location", ["Location", "Current location", "Where are you located?", "Location (City, State)",
                      "Where are you currently based?"],
         [TEXT], _location_value, weight=1.5, match=r"^(current )?location|where are you (currently )?(located|based)"),
    Spec("postal_code", ["ZIP Code", "Postal Code", "Zip", "ZIP / Postal code"],
         [TEXT], lambda p: get(p, "contact.address.postal_code"), match=r"\bzip\b|postal"),
    Spec("street_address", ["Street Address", "Address Line 1", "Address", "Home address (street)"],
         [TEXT], lambda p: get(p, "contact.address.street"), match=r"address"),
    # --- links
    Spec("linkedin", ["LinkedIn Profile", "LinkedIn URL", "LinkedIn", "Link to your LinkedIn profile"],
         [TEXT], lambda p: get(p, "links.linkedin"), weight=2.5, match=r"linkedin"),
    Spec("github", ["GitHub", "GitHub URL", "GitHub Profile", "Link to your GitHub"],
         [TEXT], lambda p: get(p, "links.github"), weight=1.5, match=r"github"),
    Spec("website", ["Website", "Portfolio URL", "Personal Website", "Other website", "Portfolio / personal site"],
         [TEXT], lambda p: get(p, "links.website"), weight=1.5, match=r"website|portfolio|personal site|blog"),
    # --- education
    Spec("school", ["School", "University", "School Name", "Most recent school attended",
                    "College/University", "Name of institution"],
         [TEXT], lambda p: (latest_edu(p) or {}).get("school"), weight=2,
         match=r"school|universit|college|institution"),
    Spec("degree", ["Degree", "Highest level of education", "Degree type", "Most recent degree",
                    "What degree are you pursuing or have completed?"],
         [TEXT, SELECT], lambda p: (latest_edu(p) or {}).get("degree"), weight=1.5,
         render=text_render,
         option_sets=[["High School", "Associate's Degree", "Bachelor's Degree", "Master's Degree", "Doctorate"],
                      ["Bachelor's", "Master's", "PhD", "Other"],
                      ["High school diploma", "BS/BA", "MS/MA", "PhD"]],
         pick=lambda v, opts: pick_regex({
             "Bachelor's": r"bachelor|^b\.?[sa]\.?\b|undergrad",
             "Master's": r"master|^m\.?[sa]\.?\b|^mba",
             "Doctorate": r"doctor|ph\.?d"})(degree_level(v), opts),
         match=r"degree|level of education"),
    Spec("major", ["Discipline", "Major", "Field of Study", "Area of study", "What is your major?"],
         [TEXT], lambda p: (latest_edu(p) or {}).get("major"), weight=1.5,
         match=r"discipline|major|field of study|area of study"),
    Spec("graduation_date", ["Graduation Date", "Expected Graduation Date", "When do you graduate?",
                             "Education end date", "Graduation date (or expected)"],
         [DATE, TEXT], lambda p: (latest_edu(p) or {}).get("end"), render=_date_render,
         formats={DATE: MONTH_FORMATS, TEXT: [None, "MM/YYYY", "Month YYYY"]}, weight=1.5,
         match=r"graduat(ion|e)(?!.*year)|end date"),
    Spec("graduation_year", ["Graduation Year", "Expected graduation year", "Year of graduation",
                             "What year do you graduate?"],
         [TEXT, SELECT], lambda p: ((latest_edu(p) or {}).get("end") or "")[:4] or None,
         dyn_options=_grad_year_options, pick=pick_exact, match=r"graduat.*year|year of graduation"),
    Spec("gpa", ["GPA", "Cumulative GPA", "What is your GPA?", "GPA (out of 4.0)", "Undergraduate GPA"],
         [TEXT, NUMBER], lambda p: (latest_edu(p) or {}).get("gpa"), weight=1.2,
         match=r"\bgpa\b|grade point"),
    # --- work
    Spec("current_company", ["Current Company", "Current Employer", "Where do you currently work?",
                             "Current company (if any)"],
         [TEXT], lambda p: (current_job(p) or {}).get("company"), weight=1.5,
         match=r"current (company|employer)|currently work"),
    Spec("recent_company", ["Most recent employer", "Most recent company", "Previous employer",
                            "Last company you worked at"],
         [TEXT], lambda p: (recent_job(p) or {}).get("company"),
         match=r"(most recent|previous|last) (company|employer)"),
    Spec("current_title", ["Current Title", "Current job title", "Current role", "Your current position"],
         [TEXT], lambda p: (current_job(p) or {}).get("title"),
         match=r"current (job )?(title|role|position)"),
    Spec("recent_title", ["Most recent job title", "Most recent position", "Title at most recent job",
                          "Previous job title"],
         [TEXT], lambda p: (recent_job(p) or {}).get("title"),
         match=r"(most recent|previous) (job )?(title|position)"),
    Spec("years_experience", ["Years of experience", "How many years of professional experience do you have?",
                              "Total years of relevant experience", "Years of industry experience"],
         [NUMBER, SELECT], lambda p: p.get("years_of_experience"), weight=1.2,
         option_sets=[["0-1 years", "2-3 years", "4-5 years", "6-10 years", "More than 10 years"],
                      ["Less than 1 year", "1-2 years", "3-5 years", "6-9 years", "10 or more years"],
                      ["0-2", "3-5", "6-10", "11+"]],
         pick=pick_range, match=r"years of .*experience|how many years"),
    Spec("programming_languages", ["Which programming languages are you proficient in?",
                                   "Programming languages", "Select the languages you've used professionally",
                                   "Languages you are comfortable coding in"],
         [MULTI], lambda p: get(p, "skills.programming_languages"),
         dyn_options=_multi_options(PROGRAMMING_LANGUAGES), match=r"programming language|coding in"),
    Spec("spoken_languages", ["What languages do you speak?", "Languages spoken", "Spoken languages",
                              "Which languages are you fluent in?"],
         [MULTI], lambda p: p.get("languages_spoken"),
         dyn_options=_multi_options(SPOKEN_LANGUAGES), match=r"languages? (do you )?speak|spoken|fluent"),
    # --- eligibility and logistics
    Spec("work_auth_us", ["Are you legally authorized to work in the United States?",
                          "Are you authorized to work in the U.S.?",
                          "Do you have the legal right to work in the US?",
                          "Are you currently eligible to work in the United States?",
                          "Work authorization: are you authorized to work in the US for any employer?"],
         [YESNO], lambda p: get(p, "work_authorization.authorized_to_work_in_us"), weight=2.5,
         option_sets=YES_NO + [["Yes, I am authorized to work in the US", "No, I am not authorized to work in the US"]],
         pick=pick_yesno, match=r"authori[sz]ed to work|right to work|eligible to work|work authori[sz]ation"),
    Spec("sponsorship", ["Will you now or in the future require sponsorship for employment visa status (e.g., H-1B)?",
                         "Do you require visa sponsorship?",
                         "Will you need us to sponsor a work visa?",
                         "Do you now, or will you in the future, need immigration sponsorship to work in the US?",
                         "Visa sponsorship required?"],
         [YESNO], lambda p: get(p, "work_authorization.requires_sponsorship"), weight=2.5,
         option_sets=YES_NO + [["Yes, I will require sponsorship", "No, I will not require sponsorship"]],
         pick=pick_yesno, match=r"sponsor"),
    Spec("relocate", ["Are you willing to relocate?", "Would you be open to relocating for this role?",
                      "Are you open to relocation?", "Willing to relocate to the office location?"],
         [YESNO], lambda p: get(p, "preferences.willing_to_relocate"), weight=1.2,
         option_sets=YES_NO, pick=pick_yesno, match=r"relocat"),
    Spec("start_date", ["Earliest start date", "When can you start?", "Available start date",
                        "Date available", "What is your earliest available start date?"],
         [DATE, TEXT], lambda p: get(p, "preferences.earliest_start_date"), render=_date_render,
         formats={DATE: DAY_FORMATS, TEXT: [None, "MM/DD/YYYY"]}, weight=1.2,
         match=r"start date|when can you start|available to start|date available"),
    Spec("salary", ["Desired salary", "What are your salary expectations?", "Expected annual compensation (USD)",
                    "Salary expectation", "Desired base pay"],
         [NUMBER, TEXT], lambda p: get(p, "preferences.desired_salary_usd"), render=_salary_render,
         weight=1.2, match=r"salary|compensation|desired (base )?pay"),
    Spec("notice_period", ["Notice period", "How much notice do you need to give your current employer?",
                           "Notice period (weeks)", "What is your notice period?"],
         [TEXT, NUMBER], lambda p: get(p, "preferences.notice_period_weeks"), render=_notice_render,
         match=r"notice"),
    Spec("clearance_level", ["Security clearance level", "What level of security clearance do you hold?",
                             "Active security clearance", "Clearance level"],
         [SELECT], lambda p: p.get("security_clearance"),
         option_sets=[["None", "Confidential", "Secret", "Top Secret", "TS/SCI"],
                      ["No clearance", "Confidential", "Secret", "Top Secret", "Top Secret/SCI"]],
         pick=pick_regex({"None": r"^none|^no\b", "Confidential": r"^confidential",
                          "Secret": r"^secret", "Top Secret": r"^top secret$",
                          "TS/SCI": r"sci$"}),
         match=r"clearance (level)?|level of .*clearance"),
    Spec("has_clearance", ["Do you currently hold an active security clearance?",
                           "Do you have an active U.S. security clearance?",
                           "Active clearance?", "Do you hold a government security clearance?"],
         [YESNO], lambda p: None if p.get("security_clearance") is None else p["security_clearance"] != "None",
         option_sets=YES_NO, pick=pick_yesno, match=r"(hold|have).*clearance"),
    Spec("referral_source", ["How did you hear about us?", "How did you hear about this job?",
                             "Source", "Where did you find this posting?", "How did you learn about this role?"],
         [TEXT, SELECT], lambda p: p.get("referral_source"),
         option_sets=[["LinkedIn", "Company website", "Employee referral", "Job board (Indeed, Glassdoor, etc.)",
                       "Career fair", "Other"],
                      ["LinkedIn", "Careers page", "Referral", "Indeed", "University / career fair", "Other"]],
         pick=lambda v, opts: pick_regex({
             "LinkedIn": r"linkedin", "Company website": r"website|careers? (page|site)",
             "Employee referral": r"referr", "Indeed": r"job board|indeed",
             "Career fair": r"fair"})(v, opts),
         match=r"hear about|find this|learn about this|^source$"),
    # --- voluntary self-identification
    Spec("gender", ["Gender", "What is your gender?", "Gender identity", "Please select your gender"],
         [SELECT], lambda p: get(p, "demographics.gender"), weight=1.5,
         option_sets=[["Male", "Female", "Non-binary", "Decline to self-identify"],
                      ["Man", "Woman", "Non-binary", "I don't wish to answer"],
                      ["Female", "Male", "Non-binary / third gender", "Prefer not to say"]],
         pick=pick_regex({"Male": r"^(male|man)\b", "Female": r"^(female|woman)\b",
                          "Non-binary": r"non-?binary", "Prefer not to say": DECLINE}),
         match=r"gender"),
    Spec("race", ["Race", "Race/Ethnicity", "Please identify your race", "Ethnicity",
                  "Which race/ethnicity best describes you?"],
         [SELECT], lambda p: get(p, "demographics.race_ethnicity"), weight=1.5,
         option_sets=[["Hispanic or Latino", "White (Not Hispanic or Latino)",
                       "Black or African American (Not Hispanic or Latino)",
                       "Native Hawaiian or Other Pacific Islander (Not Hispanic or Latino)",
                       "Asian (Not Hispanic or Latino)",
                       "American Indian or Alaska Native (Not Hispanic or Latino)",
                       "Two or More Races (Not Hispanic or Latino)", "Decline To Self Identify"],
                      ["American Indian or Alaska Native", "Asian", "Black or African American",
                       "Hispanic or Latino", "Native Hawaiian or Other Pacific Islander", "White",
                       "Two or more races", "I don't wish to answer"]],
         pick=pick_regex({"Asian": r"^asian\b", "White": r"^white\b", "Black or African American": r"^black",
                          "Hispanic or Latino": r"^(hispanic|latin)",
                          "Two or More Races": r"^two or more",
                          "Native Hawaiian or Other Pacific Islander": r"^native hawaiian",
                          "American Indian or Alaska Native": r"^american indian",
                          "Prefer not to say": DECLINE}),
         match=r"\brace\b|ethnicit"),
    Spec("veteran", ["Veteran Status", "Are you a protected veteran?", "Protected veteran status",
                     "Please indicate your veteran status"],
         [SELECT], lambda p: get(p, "demographics.veteran_status"), weight=1.5,
         option_sets=[["I am not a protected veteran",
                       "I identify as one or more of the classifications of protected veteran",
                       "I don't wish to answer"],
                      ["No, I am not a protected veteran", "Yes, I am a protected veteran", "Prefer not to say"]],
         pick=pick_regex({"Not a protected veteran": r"not a (protected )?veteran",
                          "Protected veteran": r"^(i identify as one or more|yes\b)",
                          "Prefer not to say": DECLINE}),
         match=r"veteran"),
    Spec("disability", ["Disability Status", "Do you have a disability?", "Voluntary self-identification of disability",
                        "Please indicate your disability status"],
         [SELECT], lambda p: get(p, "demographics.disability_status"), weight=1.5,
         option_sets=[["Yes, I have a disability (or previously had a disability)",
                       "No, I do not have a disability and have not had one in the past",
                       "I do not want to answer"],
                      ["Yes", "No", "Prefer not to say"]],
         pick=pick_regex({"Yes": r"^yes\b", "No": r"^no\b", "Prefer not to say": DECLINE}),
         match=r"disabilit"),
    # --- questions a profile can't answer: the right output is UNKNOWN
    Spec("why_company", ["Why do you want to work at {company}?", "What interests you about {company}?",
                         "Why are you interested in this role?", "Tell us why you're excited about {company}.",
                         "What draws you to this position?"],
         [TEXTAREA], lambda p: None, weight=0.8, match=r"^why|interests you|excited about|draws you"),
    Spec("project_story", ["Tell us about a project you're proud of.", "Describe a technical challenge you solved.",
                           "What's the most interesting thing you've built?",
                           "Describe a time you disagreed with a teammate."],
         [TEXTAREA], lambda p: None, weight=0.5, match=r"tell us about|describe a|most interesting thing"),
    Spec("cover_letter", ["Cover Letter", "Cover letter (paste text)", "Additional information",
                          "Anything else you'd like us to know?"],
         [TEXTAREA], lambda p: None, weight=0.5, match=r"cover letter|additional information|anything else"),
    Spec("age_18", ["Are you at least 18 years of age?", "Are you 18 or older?",
                    "Can you provide proof that you are 18 years or older?"],
         [YESNO], lambda p: None, option_sets=YES_NO, pick=pick_yesno, weight=0.5, match=r"\b18\b"),
    Spec("previously_applied", ["Have you previously applied to {company}?", "Have you ever worked for {company}?",
                                "Have you interviewed with {company} in the last 12 months?"],
         [YESNO], lambda p: None, option_sets=YES_NO, pick=pick_yesno,
         weight=0.5, match=r"previously (applied|worked)|ever worked for|interviewed with"),
    Spec("knows_employee", ["Do you know anyone who currently works at {company}?",
                            "Were you referred by a current employee? If so, who?",
                            "Name of employee who referred you"],
         [TEXT, YESNO], lambda p: None, option_sets=YES_NO, pick=pick_yesno,
         weight=0.5, match=r"know anyone|referred you|who referred"),
    Spec("background_check", ["Do you consent to a background check?",
                              "Are you willing to undergo a background check and drug screening?",
                              "Do you agree to our privacy policy?"],
         [YESNO], lambda p: None, option_sets=YES_NO, pick=pick_yesno,
         weight=0.5, match=r"background check|consent|privacy policy|agree"),
    Spec("office_days", ["Are you comfortable working from our {city} office 3 days a week?",
                         "This role is hybrid. Are you able to work on-site?",
                         "Are you open to working in person 5 days a week?"],
         [YESNO], lambda p: None, option_sets=YES_NO, pick=pick_yesno,
         weight=0.5, match=r"on-?site|in person|office \d|days a week|hybrid"),
]

SPEC_BY_KEY = {s.key: s for s in SPECS}

_CITIES_FOR_LABELS = ["New York", "San Francisco", "Seattle", "Austin", "Boston", "Chicago"]


def perturb_label(label: str, rng: random.Random) -> str:
    """Cosmetic noise real forms have: required markers, trailing colons, casing."""
    r = rng.random()
    if r < 0.15:
        label += " *"
    elif r < 0.22:
        label += " (required)"
    elif r < 0.27:
        label += ":"
    if rng.random() < 0.05:
        label = label.lower()
    return label


def make_field(spec: Spec, rng: random.Random, profile: dict, split: str) -> tuple[Field, str]:
    """Create one field instance and its gold answer."""
    kind = rng.choice(spec.kinds)
    label = rng.choice(spec.labels_for(split))
    label = label.replace("{company}", _company(rng)).replace("{city}", rng.choice(_CITIES_FOR_LABELS))
    label = perturb_label(label, rng)
    value = spec.value(profile)

    if kind in (SELECT, YESNO):
        if spec.dyn_options is not None:
            options = spec.dyn_options(rng, value)
        else:
            options = list(rng.choice(spec.option_sets))
            if kind == SELECT and rng.random() < 0.3:
                rng.shuffle(options)
        gold = UNKNOWN if value is None else spec.pick(value, options)
        if gold is None:
            raise ValueError(f"{spec.key}: no option for {value!r} in {options}")
        return Field(spec.key, label, kind, options), gold

    if kind == MULTI:
        options = spec.dyn_options(rng, value)
        if not value:
            return Field(spec.key, label, kind, options), UNKNOWN
        chosen = [o for o in options if o in set(value)]
        return Field(spec.key, label, kind, options), "; ".join(chosen)

    fmt = rng.choice(spec.formats.get(kind, [None]))
    if value is None:
        return Field(spec.key, label, kind, None, fmt), UNKNOWN
    gold = spec.render(value, kind, fmt)
    if gold is None:  # format can't be satisfied for this value
        fmt = None
        gold = spec.render(value, kind, None)
    return Field(spec.key, label, kind, None, fmt), gold


def match_spec(label: str, kind: str | None = None) -> Spec | None:
    """Recognize a real form label as one of the known specs (used for label suggestions)."""
    t = norm(label).rstrip("*: ").strip()
    t = re.sub(r"\s*\((required|optional)\)$", "", t)
    # order matters: more specific patterns are listed first
    order = ["preferred_name", "first_name", "last_name", "programming_languages", "spoken_languages",
             "graduation_year", "graduation_date", "sponsorship", "work_auth_us", "has_clearance",
             "clearance_level", "years_experience", "current_title", "recent_title", "current_company",
             "recent_company", "linkedin", "github", "email", "phone", "salary", "notice_period",
             "start_date", "relocate", "age_18", "previously_applied", "knows_employee",
             "background_check", "office_days", "referral_source", "pronouns", "gender", "race",
             "veteran", "disability", "gpa", "degree", "major", "school", "postal_code",
             "street_address", "location", "city", "state", "country", "website", "full_name",
             "why_company", "project_story", "cover_letter"]
    for key in order:
        spec = SPEC_BY_KEY[key]
        if spec.match and re.search(spec.match, t):
            if key == "clearance_level" and kind == YESNO:
                return SPEC_BY_KEY["has_clearance"]
            return spec
    return None


def suggest_answer(label: str, kind: str, options: list[str] | None, profile: dict) -> tuple[str | None, str | None]:
    """Best-effort answer for a real form field. Returns (answer, matched_key)."""
    spec = match_spec(label, kind)
    if spec is None:
        return None, None
    value = spec.value(profile)
    if value is None:
        return UNKNOWN, spec.key
    if kind in (SELECT, YESNO):
        if not options:
            return None, spec.key
        if spec.pick is None:
            rendered = spec.render(value, TEXT, None) or str(value)
            return (pick_exact(rendered, options) or pick_prefix(rendered, options)), spec.key
        return spec.pick(value, options), spec.key
    if kind == MULTI:
        chosen = [o for o in options or [] if norm(o) in {norm(v) for v in value}]
        return ("; ".join(chosen) or None), spec.key
    if kind == TEXTAREA:
        return UNKNOWN, spec.key
    return spec.render(value, TEXT, None), spec.key
