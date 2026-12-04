"""Synthetic candidate profiles.

Every profile is a plain dict. Optional facts are missing on purpose, so the
model has to learn when a field can't be answered from the profile and should
be flagged UNKNOWN instead of guessed.
"""

from __future__ import annotations

import json
import random
from typing import Any

FIRST_NAMES = [
    "Aarav", "Maya", "Ethan", "Priya", "Lucas", "Sofia", "Daniel", "Aisha", "Noah", "Emma",
    "Arjun", "Olivia", "Mateo", "Hannah", "Wei", "Grace", "Omar", "Chloe", "Kenji", "Zoe",
    "Ravi", "Isabella", "Samuel", "Leila", "Jonah", "Mei", "Diego", "Ananya", "Tyler", "Fatima",
    "Kevin", "Sara", "Ibrahim", "Nora", "Jamal", "Elena", "Rohan", "Camila", "Henry", "Yuna",
    "Andre", "Lauren", "Vikram", "Julia", "Marcus", "Amara", "Owen", "Tara", "Felix", "Nadia",
    "Caleb", "Riya", "Isaac", "Lina", "Victor", "Hana", "Adrian", "Kavya", "Elijah", "Ines",
]
LAST_NAMES = [
    "Patel", "Nguyen", "Kim", "Garcia", "Smith", "Chen", "Johnson", "Shah", "Rodriguez", "Lee",
    "Williams", "Singh", "Martinez", "Brown", "Wang", "Davis", "Khan", "Lopez", "Miller", "Zhang",
    "Wilson", "Gupta", "Anderson", "Hernandez", "Thomas", "Liu", "Moore", "Reddy", "Taylor", "Park",
    "Jackson", "Iyer", "White", "Ali", "Harris", "Kumar", "Clark", "Sato", "Lewis", "Rossi",
    "Walker", "Okafor", "Hall", "Mehta", "Young", "Silva", "King", "Cohen", "Wright", "Das",
]
# city, state, state code, ZIP prefix, area codes
US_CITIES = [
    ("New York", "New York", "NY", "100", ["212", "646", "917"]),
    ("Brooklyn", "New York", "NY", "112", ["718", "347"]),
    ("Jersey City", "New Jersey", "NJ", "073", ["201", "551"]),
    ("Princeton", "New Jersey", "NJ", "085", ["609"]),
    ("Boston", "Massachusetts", "MA", "021", ["617", "857"]),
    ("Philadelphia", "Pennsylvania", "PA", "191", ["215", "267"]),
    ("Pittsburgh", "Pennsylvania", "PA", "152", ["412"]),
    ("Washington", "District of Columbia", "DC", "200", ["202"]),
    ("Atlanta", "Georgia", "GA", "303", ["404", "470"]),
    ("Chicago", "Illinois", "IL", "606", ["312", "773"]),
    ("Austin", "Texas", "TX", "787", ["512", "737"]),
    ("Houston", "Texas", "TX", "770", ["713", "832"]),
    ("Dallas", "Texas", "TX", "752", ["214", "469"]),
    ("Denver", "Colorado", "CO", "802", ["303", "720"]),
    ("Seattle", "Washington", "WA", "981", ["206"]),
    ("San Francisco", "California", "CA", "941", ["415", "628"]),
    ("San Jose", "California", "CA", "951", ["408", "669"]),
    ("Los Angeles", "California", "CA", "900", ["213", "310", "323"]),
    ("San Diego", "California", "CA", "921", ["619", "858"]),
    ("Ann Arbor", "Michigan", "MI", "481", ["734"]),
    ("Columbus", "Ohio", "OH", "432", ["614"]),
    ("Raleigh", "North Carolina", "NC", "276", ["919", "984"]),
    ("Miami", "Florida", "FL", "331", ["305", "786"]),
    ("Minneapolis", "Minnesota", "MN", "554", ["612"]),
    ("Madison", "Wisconsin", "WI", "537", ["608"]),
    ("Phoenix", "Arizona", "AZ", "850", ["602", "480"]),
    ("Salt Lake City", "Utah", "UT", "841", ["801", "385"]),
    ("Portland", "Oregon", "OR", "972", ["503", "971"]),
]
# city, region (or None), country, phone format
INTL_CITIES = [
    ("Toronto", "Ontario", "Canada", "+1 416-{a}-{b}"),
    ("Vancouver", "British Columbia", "Canada", "+1 604-{a}-{b}"),
    ("London", None, "United Kingdom", "+44 20 {a}{b0} {b}"),
    ("Bangalore", "Karnataka", "India", "+91 80 {a}{b0} {b}"),
    ("Berlin", None, "Germany", "+49 30 {a} {b}"),
]
STREETS = ["Main St", "Oak Ave", "Maple Dr", "Park Ave", "Elm St", "Washington Blvd",
           "Cedar Ln", "Lake St", "Hillside Rd", "River Rd", "Broad St", "College Ave"]
SCHOOLS = [
    "Rutgers University", "Georgia Institute of Technology", "University of Michigan",
    "University of Illinois Urbana-Champaign", "Carnegie Mellon University",
    "University of Texas at Austin", "Purdue University", "University of Washington",
    "University of California, Berkeley", "University of California, San Diego",
    "Cornell University", "Columbia University", "New York University", "Boston University",
    "Northeastern University", "University of Maryland", "Penn State University",
    "Ohio State University", "University of Wisconsin-Madison", "Virginia Tech",
    "Stevens Institute of Technology", "New Jersey Institute of Technology",
    "University of Southern California", "Arizona State University", "Texas A&M University",
    "University of Florida", "University of Minnesota", "Stony Brook University",
    "University of Toronto", "University of Waterloo", "Stanford University",
    "Massachusetts Institute of Technology", "Princeton University", "Duke University",
]
MAJORS = [
    "Computer Science", "Computer Engineering", "Electrical Engineering", "Mathematics",
    "Data Science", "Statistics", "Physics", "Mechanical Engineering",
    "Information Science", "Economics", "Electrical and Computer Engineering",
]
BACHELOR_DEGREES = ["Bachelor of Science", "Bachelor of Arts", "B.S.", "B.A."]
MASTER_DEGREES = ["Master of Science", "M.S.", "Master of Engineering"]
PHD_DEGREES = ["Doctor of Philosophy", "Ph.D."]
COMPANIES = [
    "Google", "Microsoft", "Amazon", "Meta", "Apple", "Netflix", "Stripe", "Datadog",
    "Bloomberg", "Capital One", "JPMorgan Chase", "Goldman Sachs", "IBM", "Oracle", "Salesforce",
    "Adobe", "Nvidia", "Qualcomm", "Intel", "Cisco", "Uber", "Lyft", "Airbnb", "Spotify",
    "Palantir", "Snowflake", "Databricks", "Cloudflare", "Twilio", "Shopify", "Atlassian",
    "Ramp", "Plaid", "Robinhood", "Coinbase", "Duolingo", "Pinterest", "Reddit", "Figma",
    "Johnson & Johnson", "Verizon", "Prudential", "Two Sigma", "Citadel", "Jane Street",
    "Northrop Grumman", "Lockheed Martin", "Raytheon", "Siemens", "Accenture", "Deloitte",
]
TITLES = [
    "Software Engineer", "Software Engineering Intern", "Software Developer", "Data Scientist",
    "Machine Learning Engineer", "Backend Engineer", "Frontend Engineer", "Full Stack Engineer",
    "Site Reliability Engineer", "Data Engineer", "Research Assistant", "Data Analyst",
    "Machine Learning Intern", "Embedded Software Engineer", "Platform Engineer",
    "Technology Intern", "Product Engineer", "Quantitative Developer",
]
PROGRAMMING_LANGUAGES = [
    "Python", "Java", "C++", "C", "Go", "Rust", "TypeScript", "JavaScript", "SQL", "Kotlin",
    "Swift", "C#", "Scala", "R", "Ruby", "MATLAB", "Haskell", "Verilog",
]
SPOKEN_LANGUAGES = [
    "English", "Spanish", "Mandarin", "Hindi", "French", "Korean", "Bengali", "Arabic",
    "Portuguese", "German", "Japanese", "Tamil", "Gujarati", "Vietnamese", "Russian", "Urdu",
]
EMAIL_DOMAINS = ["gmail.com", "outlook.com", "yahoo.com", "proton.me", "icloud.com"]
GENDERS = ["Male", "Female", "Non-binary", "Prefer not to say"]
RACES = [
    "Asian", "White", "Black or African American", "Hispanic or Latino", "Two or More Races",
    "Native Hawaiian or Other Pacific Islander", "American Indian or Alaska Native",
    "Prefer not to say",
]
VETERAN = ["Not a protected veteran", "Protected veteran", "Prefer not to say"]
DISABILITY = ["No", "Yes", "Prefer not to say"]
PRONOUNS = ["he/him", "she/her", "they/them"]
CLEARANCES = ["None", "None", "None", "Confidential", "Secret", "Top Secret", "TS/SCI"]
REFERRAL_SOURCES = ["LinkedIn", "Company website", "Employee referral", "Indeed", "Career fair"]


def _maybe(rng: random.Random, p: float, value: Any) -> Any:
    return value if rng.random() < p else None


def _month(y: int, m: int) -> str:
    return f"{y:04d}-{m:02d}"


def _phone_us(rng: random.Random, area: str) -> str:
    mid, last = "555", f"{rng.randint(100, 199):03d}{rng.randint(0, 9)}"
    style = rng.randrange(4)
    if style == 0:
        return f"{area}-{mid}-{last}"
    if style == 1:
        return f"({area}) {mid}-{last}"
    if style == 2:
        return f"+1 {area} {mid} {last}"
    return f"{area}{mid}{last}"


def _education(rng: random.Random) -> list[dict]:
    end_year = rng.randint(2018, 2029)
    end_month = rng.choice([5, 5, 5, 12, 6, 8])
    school = rng.choice(SCHOOLS)
    major = rng.choice(MAJORS)
    bachelor = {
        "school": school,
        "degree": rng.choice(BACHELOR_DEGREES),
        "major": major,
        "start": _month(end_year - 4, rng.choice([8, 9])),
        "end": _month(end_year, end_month),
        "gpa": _maybe(rng, 0.6, f"{rng.uniform(3.0, 4.0):.2f}"),
    }
    eds = [bachelor]
    roll = rng.random()
    if roll < 0.25:
        grad_end = end_year + rng.choice([1, 2])
        eds.append({
            "school": rng.choice(SCHOOLS),
            "degree": rng.choice(MASTER_DEGREES),
            "major": rng.choice([major, rng.choice(MAJORS)]),
            "start": _month(end_year, 9),
            "end": _month(grad_end, 5),
            "gpa": _maybe(rng, 0.5, f"{rng.uniform(3.3, 4.0):.2f}"),
        })
    elif roll < 0.30:
        eds.append({
            "school": rng.choice(SCHOOLS),
            "degree": rng.choice(PHD_DEGREES),
            "major": major,
            "start": _month(end_year, 9),
            "end": _month(end_year + 5, 5),
            "gpa": None,
        })
    return eds


def _experience(rng: random.Random, city: str) -> list[dict]:
    n = rng.choices([0, 1, 2, 3], weights=[0.15, 0.35, 0.3, 0.2])[0]
    year = rng.randint(2019, 2023)
    month = rng.randint(1, 12)
    jobs = []
    for i in range(n):
        start = _month(year, month)
        dur = rng.randint(3, 18)
        month += dur
        year += (month - 1) // 12
        month = (month - 1) % 12 + 1
        is_last = i == n - 1
        end = "present" if is_last and rng.random() < 0.5 else _month(year, month)
        jobs.append({
            "company": rng.choice(COMPANIES),
            "title": rng.choice(TITLES),
            "start": start,
            "end": end,
            "location": rng.choice([city, "Remote", rng.choice(US_CITIES)[0]]),
        })
        month += rng.randint(0, 4)
        year += (month - 1) // 12
        month = (month - 1) % 12 + 1
    jobs.reverse()  # most recent first, like a resume
    return jobs


def make_profile(rng: random.Random) -> dict:
    first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
    intl = rng.random() < 0.12
    if intl:
        city, region, country, phone_fmt = rng.choice(INTL_CITIES)
        a, b = f"{rng.randint(200, 999)}", f"{rng.randint(1000, 9999)}"
        phone = phone_fmt.format(a=a, b=b, b0=b[0])
        state, state_code, postal = region, None, None
    else:
        city, state, state_code, zip3, areas = rng.choice(US_CITIES)
        country = "United States"
        phone = _phone_us(rng, rng.choice(areas))
        postal = f"{zip3}{rng.randint(0, 99):02d}"

    n = rng.randint(1, 99)
    handle = f"{first.lower()}-{last.lower()}" + (f"-{n}" if rng.random() < 0.5 else "")
    email_user = rng.choice([f"{first}.{last}", f"{first[0]}{last}", f"{first}{last}{n}"]).lower()

    education = _education(rng)
    experience = _experience(rng, city)

    authorized = (not intl) or rng.random() < 0.3
    sponsorship = (not authorized) or rng.random() < 0.15

    langs = rng.sample(PROGRAMMING_LANGUAGES, rng.randint(2, 6))
    spoken = ["English"] + rng.sample(SPOKEN_LANGUAGES[1:], rng.choice([0, 1, 1, 2]))

    years_exp = None
    if rng.random() < 0.6:
        years_exp = max(0, len(experience) + rng.randint(-1, 4))

    start_date = None
    if rng.random() < 0.6:
        start_date = f"{rng.randint(2026, 2028)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"

    profile = {
        "name": {
            "first": first,
            "last": last,
            "preferred": _maybe(rng, 0.25, rng.choice(FIRST_NAMES)),
        },
        "pronouns": _maybe(rng, 0.5, rng.choice(PRONOUNS)),
        "contact": {
            "email": f"{email_user}@{rng.choice(EMAIL_DOMAINS)}",
            "phone": _maybe(rng, 0.9, phone),
            "address": {
                "street": _maybe(rng, 0.5, f"{rng.randint(1, 999)} {rng.choice(STREETS)}"),
                "city": city,
                "state": state,
                "state_code": state_code,
                "postal_code": _maybe(rng, 0.7, postal) if postal else None,
                "country": country,
            },
        },
        "links": {
            "linkedin": _maybe(rng, 0.85, rng.choice(["", "https://", "https://www."]) + f"linkedin.com/in/{handle}"),
            "github": _maybe(rng, 0.6, rng.choice(["", "https://"]) + f"github.com/{first.lower()}{last.lower()[:3]}{n}"),
            "website": _maybe(rng, 0.4, f"https://{first.lower()}{last.lower()}.{rng.choice(['dev', 'com', 'io', 'me'])}"),
        },
        "education": education,
        "experience": experience,
        "years_of_experience": years_exp,
        "skills": {"programming_languages": _maybe(rng, 0.85, langs)},
        "languages_spoken": _maybe(rng, 0.55, spoken),
        "work_authorization": {
            "authorized_to_work_in_us": _maybe(rng, 0.85, authorized),
            "requires_sponsorship": _maybe(rng, 0.8, sponsorship),
        },
        "preferences": {
            "willing_to_relocate": _maybe(rng, 0.65, rng.random() < 0.7),
            "earliest_start_date": start_date,
            "desired_salary_usd": _maybe(rng, 0.45, rng.randrange(70_000, 220_001, 5_000)),
            "notice_period_weeks": _maybe(rng, 0.4, rng.choice([0, 2, 2, 3, 4, 6, 8])),
        },
        "security_clearance": _maybe(rng, 0.35, rng.choice(CLEARANCES)),
        "demographics": {
            "gender": _maybe(rng, 0.6, rng.choice(GENDERS)),
            "race_ethnicity": _maybe(rng, 0.6, rng.choice(RACES)),
            "veteran_status": _maybe(rng, 0.6, rng.choice(VETERAN)),
            "disability_status": _maybe(rng, 0.6, rng.choice(DISABILITY)),
        },
        "referral_source": _maybe(rng, 0.35, rng.choice(REFERRAL_SOURCES)),
    }
    return profile


def prune(obj: Any) -> Any:
    """Drop None values and empty containers, which is what the model sees."""
    if isinstance(obj, dict):
        out = {k: prune(v) for k, v in obj.items()}
        return {k: v for k, v in out.items() if v not in (None, {}, [])}
    if isinstance(obj, list):
        return [prune(v) for v in obj if v is not None]
    return obj


def render_profile(profile: dict) -> str:
    return json.dumps(prune(profile), ensure_ascii=False, separators=(",", ":"))
