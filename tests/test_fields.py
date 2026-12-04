import random
import re

import pytest

from shortform.fields import (
    DATE, MULTI, SELECT, SPECS, YESNO, _range_of, fmt_date, fmt_phone, make_field, pick_range,
)
from shortform.normalize import UNKNOWN
from shortform.profiles import make_profile


def test_every_spec_produces_valid_gold():
    rng = random.Random(0)
    seen = set()
    for _ in range(4000):
        profile = make_profile(rng)
        spec = rng.choice(SPECS)
        f, gold = make_field(spec, rng, profile, "train")
        seen.add(spec.key)
        assert gold, spec.key
        if gold == UNKNOWN:
            continue
        if f.kind in (SELECT, YESNO):
            assert gold in f.options, (spec.key, gold, f.options)
        if f.kind == MULTI:
            assert set(gold.split("; ")) <= set(f.options)
        if f.kind == DATE and f.fmt == "MM/YYYY":
            assert re.fullmatch(r"\d{2}/\d{4}", gold)
    assert seen == {s.key for s in SPECS}


@pytest.mark.parametrize("spec", [s for s in SPECS if s.option_sets], ids=lambda s: s.key)
def test_option_sets_cover_every_profile_value(spec):
    """Every value a profile can hold maps to exactly one option in every option set."""
    rng = random.Random(1)
    values = {spec.value(make_profile(rng)) for _ in range(3000)} - {None}
    for value in values:
        for options in spec.option_sets:
            assert spec.pick(value, options) is not None, (spec.key, value, options)


def test_unanswerable_specs_always_unknown():
    rng = random.Random(2)
    for key in ["why_company", "age_18", "background_check", "office_days"]:
        spec = next(s for s in SPECS if s.key == key)
        for _ in range(20):
            _, gold = make_field(spec, rng, make_profile(rng), "test")
            assert gold == UNKNOWN


def test_train_split_holds_out_wordings():
    spec = next(s for s in SPECS if s.key == "work_auth_us")
    train = set(spec.labels_for("train"))
    assert len(train) < len(spec.labels)
    assert set(spec.labels_for("test")) - train


def test_date_and_phone_formats():
    assert fmt_date("2027-05", "Month YYYY") == "May 2027"
    assert fmt_date("2027-05", "MM/YYYY") == "05/2027"
    assert fmt_date("2027-05", "MM/DD/YYYY") is None
    assert fmt_date("2026-09-14", "MM/DD/YYYY") == "09/14/2026"
    assert fmt_phone("(732) 555-1234", "XXX-XXX-XXXX") == "732-555-1234"
    assert fmt_phone("+1 732 555 1234", "digits only") == "7325551234"
    assert fmt_phone("+44 20 4567 1234", "XXX-XXX-XXXX") is None


def test_experience_ranges():
    assert _range_of("Less than 1 year") == (0, 0.5)
    assert _range_of("10 or more years") == (10, 1e9)
    assert _range_of("11+") == (11, 1e9)
    assert pick_range(4, ["0-1 years", "2-3 years", "4-5 years", "6-10 years", "More than 10 years"]) == "4-5 years"
    assert pick_range(12, ["0-2", "3-5", "6-10", "11+"]) == "11+"
