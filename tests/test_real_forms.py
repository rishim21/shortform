import random

from shortform.fields import match_spec, suggest_answer
from shortform.label_real import parse_choice
from shortform.normalize import UNKNOWN
from shortform.profiles import make_profile
from shortform.scrape_greenhouse import parse_job

# Shape follows the Greenhouse Job Board API docs (GET /jobs/{id}?questions=true).
JOB = {
    "id": 4567,
    "title": "Software Engineer, New Grad",
    "absolute_url": "https://boards.greenhouse.io/example/jobs/4567",
    "questions": [
        {"required": True, "label": "First Name", "fields": [{"name": "first_name", "type": "input_text", "values": []}]},
        {"required": True, "label": "Resume/CV", "fields": [
            {"name": "resume", "type": "input_file", "values": []},
            {"name": "resume_text", "type": "textarea", "values": []}]},
        {"required": True, "label": "Will you now or in the future require sponsorship?",
         "fields": [{"name": "question_1", "type": "multi_value_single_select",
                     "values": [{"value": 1, "label": "Yes"}, {"value": 0, "label": "No"}]}]},
        {"required": False, "label": "Hidden", "fields": [{"name": "h", "type": "input_hidden", "values": []}]},
    ],
    "location_questions": [
        {"label": "Location", "required": True, "fields": [{"name": "location", "type": "input_text", "values": []}]},
    ],
    "demographic_questions": {
        "header": "Voluntary self-identification",
        "questions": [{"id": 9, "label": "Gender", "required": False, "type": "multi_value_single_select",
                       "answer_options": [{"id": 1, "label": "Man", "free_form": False},
                                          {"id": 2, "label": "Woman", "free_form": False},
                                          {"id": 3, "label": "I don't wish to answer", "free_form": False}]}],
    },
}


def test_parse_job_keeps_typed_and_picked_inputs():
    form = parse_job(JOB, "example")
    labels = [f["label"] for f in form["fields"]]
    assert labels == ["First Name", "Will you now or in the future require sponsorship?", "Location", "Gender"]
    sponsor = form["fields"][1]
    assert sponsor["kind"] == "select" and sponsor["options"] == ["Yes", "No"]
    assert form["fields"][3]["options"][2] == "I don't wish to answer"


def test_match_spec_on_real_labels():
    cases = {
        "First Name *": "first_name",
        "Preferred First Name": "preferred_name",
        "LinkedIn Profile": "linkedin",
        "Website": "website",
        "Are you legally authorized to work in the United States?": "work_auth_us",
        "Will you now or in the future require sponsorship for employment visa status (e.g. H-1B visa status)?": "sponsorship",
        "What is your expected graduation date?": "graduation_date",
        "Expected graduation year": "graduation_year",
        "How did you hear about this job?": "referral_source",
        "Why do you want to work at Stripe?": "why_company",
        "School": "school",
        "Degree": "degree",
        "Discipline": "major",
        "Email": "email",
        "Name of the employee who referred you": "knows_employee",
        "Do you currently hold an active security clearance?": "has_clearance",
    }
    for label, key in cases.items():
        spec = match_spec(label)
        assert spec is not None and spec.key == key, (label, spec and spec.key)


def test_suggestions_pick_real_options():
    rng = random.Random(5)
    for _ in range(200):
        p = make_profile(rng)
        ans, key = suggest_answer("Gender", "select", ["Man", "Woman", "I don't wish to answer"], p)
        assert key == "gender"
        g = p["demographics"]["gender"]
        if g is None:
            assert ans == UNKNOWN
        elif g == "Non-binary":
            assert ans is None  # no matching option: the labeler decides
        else:
            assert ans in {"Man", "Woman", "I don't wish to answer"}


def test_parse_choice():
    opts = ["Python", "Go", "Rust"]
    assert parse_choice("2", opts, multi=False) == "Go"
    assert parse_choice("3,1", opts, multi=True) == "Python; Rust"
    assert parse_choice("1,2", opts, multi=False) is None
    assert parse_choice("9", opts, multi=False) is None
