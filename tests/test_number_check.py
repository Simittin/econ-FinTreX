"""The explanation number check accepts what the evidence says and still refuses what it does not.

Observed refusals of correct sentences: '5 günlük isabet' (the committed path was horizons.5d), 'BIST 100'e göre'
(100 is part of a name), 'son 20 işlem günü' when the question did not write 20 but the evidence was windows.20d.
"""
from bist_harness.harness import evidence as E


def _support(paths, question=""):
    nums, dates, texts = [], set(), []
    E.collect([[0.6087, p, {}] for p in paths] + [question], nums, dates, texts)
    return nums, dates, {d for p in paths for d in E.path_day_counts(p)}


def test_numbers_that_name_a_part_of_the_evidence_path_are_supported():
    nums, dates, days = _support(["catchup_study.horizons.5d.hit_rate_outperformed_peers",
                                  "windows.20d.most_lagging"])
    assert E.path_day_counts("quarters[period=2026/Q2].abn_vs_xu100_20d") == {20}      # 'xu100' is no day count
    assert E.check_explanation("5 günlük isabet %60,87 (E1).", nums, dates, {"E1"}, day_counts=days) == []
    assert E.check_explanation("Son 20 işlem gününde en çok geride kalan (E1).", nums, dates, {"E1"},
                               day_counts=days) == []


def test_a_day_count_supports_a_plain_whole_number_only():
    """A committed 20d path must not let an invented '%20' or '20,5' pass."""
    nums, dates, days = _support(["windows.20d.most_lagging"])
    for text in ["MAVI %20 geride (E1).", "MAVI 20,5 puan geride (E1)."]:
        assert any(p.startswith("UNSUPPORTED_NUMBER")
                   for p in E.check_explanation(text, nums, dates, {"E1"}, day_counts=days)), text


def test_a_number_inside_a_glossary_name_is_not_a_claim():
    for text in ["BIST 100'e göre geride (E1).", "BIST 100 endeksi (E1).", "bist 100e göre (E1)."]:
        assert E.check_explanation(text, [], set(), {"E1"}) == [], text


def test_numbers_the_evidence_does_not_carry_are_still_refused():
    nums, dates, days = _support(["catchup_study.horizons.5d.hit_rate_outperformed_peers"])
    for text in ["Son 30 günde geride (E1).", "İsabet %70 (E1).", "BIST 1000 endeksi (E1)."]:
        assert any(p.startswith("UNSUPPORTED_NUMBER")
                   for p in E.check_explanation(text, nums, dates, {"E1"}, day_counts=days)), text


def test_the_explanation_is_written_in_the_script_of_the_question():
    """Observed: a Turkish question answered in Chinese was accepted."""
    q = "Turizm sektöründe son 20 işlem gününde geride kalan hisse var mı?"
    assert E.check_script("在过去的20个交易日中，HEKTS的表现落后于其同行 (E1)。", q)[0].startswith("LANGUAGE_MISMATCH")
    assert E.check_script("Son 20 günde HEKTS sektörünün gerisinde kaldı (E1); değişim −3,2 puan.", q) == []
    assert E.check_script("THYAO lagged its sector over 20 days (E1).", "Is THYAO lagging?") == []
    assert E.check_script("Δ küçük; THYAO geride (E1).", q) == []                 # one foreign symbol is tolerated
