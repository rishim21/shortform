from shortform.normalize import answers_match, parse_date, parse_number


def test_text_match_ignores_case_and_noise():
    assert answers_match("  rutgers university. ", "Rutgers University")
    assert answers_match('"Yes"', "Yes")
    assert answers_match("Answer: Yes", "Yes")
    assert not answers_match("Rutgers", "Rutgers University")


def test_unknown_only_matches_unknown():
    assert answers_match("UNKNOWN", "UNKNOWN")
    assert answers_match("unknown", "UNKNOWN")
    assert not answers_match("UNKNOWN", "Yes")
    assert not answers_match("Yes", "UNKNOWN")


def test_numbers_and_dates():
    assert answers_match("$145,000", "145000")
    assert answers_match("145k", "145000")
    assert answers_match("May 2027", "05/2027")
    assert answers_match("2026-09-14", "09/14/2026")
    assert not answers_match("06/2027", "05/2027")
    assert parse_number("3.75") == 3.75
    assert parse_date("Sept 2026") == (2026, 9)


def test_multiselect_is_order_insensitive():
    assert answers_match("Python; C++", "C++; Python", "multiselect")
    assert not answers_match("Python", "C++; Python", "multiselect")


def test_strips_reasoning_blocks():
    assert answers_match("<think>profile says 2027</think>05/2027", "05/2027")
