from pickperfect import second_ai as sa
from pickperfect.decide import KEEP, REJECT, REVIEW, Verdict


def test_parse_answer_only_fixed_reasons():
    a = sa.parse_answer('sure! {"keep": false, "reason": "stranger", "confidence": 0.8}')
    assert not a.keep and a.reason == "stranger"
    assert sa.parse_answer('{"keep": true, "reason": "made up"}').reason == "good_moment"


def test_merge_rules():
    v = Verdict(REJECT, ["Missed focus: nothing sharp", "Needs AI check: focus close to the pass mark"])
    v.doubts = ["focus close"]
    sa.merge(v, sa.Answer(True, "good_moment", 0.9))
    assert v.verdict == REVIEW                  # laptop measured focus: clash goes to the photographer
    v = Verdict(KEEP, ["Needs AI check: the people may be passers-by"])
    v.doubts = ["people"]
    sa.merge(v, sa.Answer(False, "stranger", 0.8))
    assert v.verdict == REVIEW                  # disagreement
    v = Verdict(REVIEW, ["Weak frame: in-between shot"])
    v.doubts = ["moment"]
    sa.merge(v, sa.Answer(False, "bad_expression", 0.8))
    assert v.verdict == REJECT and not v.doubts and v.second_look


def test_cost_and_limit():
    s = sa.Settings(price_per_hour=39, photos_per_hour=1800, limit=100)
    assert s.cost(1800) == 39 and s.max_photos() == 4615


def test_key_is_not_stored_in_plain_text_on_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(sa, "_dir", lambda: tmp_path)
    s = sa.Settings(enabled=True, url="http://x")
    sa.save_settings(s, "secret-key-123")
    again = sa.load_settings()
    assert sa.api_key(again) == "secret-key-123"
    assert "secret-key-123" not in (tmp_path / sa.SETTINGS_NAME).read_text()
