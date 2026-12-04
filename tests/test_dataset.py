from shortform.build_dataset import build_split, summarize


def test_deterministic():
    a = build_split("val", 200, seed=0)
    b = build_split("val", 200, seed=0)
    assert [r["id"] for r in a] == [r["id"] for r in b]
    assert [r["answer"] for r in a] == [r["answer"] for r in b]


def test_splits_use_different_profiles():
    train = build_split("train", 500, seed=0)
    test = build_split("test", 500, seed=0)
    profiles = lambda rows: {r["messages"][1]["content"].split("\n\n")[0] for r in rows}
    assert not profiles(train) & profiles(test)


def test_unknown_rate_and_form_boundaries():
    rows = build_split("test", 1000, seed=0)
    stats = summarize(rows)
    assert 0.2 <= stats["unknown_rate"] <= 0.45
    # no form is cut off at the end of the split
    last = rows[-1]["form_id"]
    assert rows[-1]["id"].startswith(last)
    assert len({r["id"] for r in rows}) == len(rows)


def test_message_shape():
    row = build_split("val", 20, seed=0)[0]
    assert [m["role"] for m in row["messages"]] == ["system", "user"]
    assert row["messages"][1]["content"].startswith("Candidate profile:\n{")
    assert "Field: " in row["messages"][1]["content"]
