"""Spelling normalisation: real term sheets rarely use our exact labels."""
import numpy as np
import pytest

from illiquid_val.ratings import RATING_ORD, normalize_day_count, normalize_frequency, normalize_rating


@pytest.mark.parametrize("raw,expected", [
    ("AA+", "AA+"), ("aa-", "AA-"), (" AAA ", "AAA"), ("AA+ (CE)", "AA+"), ("[ICRA]AA+", "AA+"),
    ("CRISIL AA/Stable", "AA"), ("BWR A+ (SO)", "A+"), ("AA PLUS", "AA+"), ("A MINUS", "A-"),
    ("CARE BBB-; Negative", "BBB-"), ("IND AA- (Stable)", "AA-"), ("ICRA A", "A"), ("BBB", "BBB"),
    ("Aaa", "AAA"), ("BB+", "BB"), ("BB-", "BB"), ("B+", "B"), ("CCC", "B"), ("D", "B"),
])
def test_rating_spellings(raw, expected):
    assert normalize_rating(raw) == expected


@pytest.mark.parametrize("raw", ["ZZZ", "", "AB", "STABLE", None, np.nan, 5, "NR", "AAAA"])
def test_unrecognised_ratings_are_none(raw):
    assert normalize_rating(raw) is None


def test_every_canonical_rating_maps_to_itself():
    assert all(normalize_rating(r) == r for r in RATING_ORD)


@pytest.mark.parametrize("raw,expected", [
    ("ACT/365F", "ACT/365F"), ("Actual/365 (Fixed)", "ACT/365F"), ("act/365", "ACT/365F"),
    ("ACT/360", "ACT/360"), ("Actual/360", "ACT/360"), ("30/360", "30/360"), ("30U/360", "30/360"),
    ("30E/360", "30E/360"), ("Eurobond basis", "30E/360"), ("ACT/ACT", "ACT/ACT-ICMA"),
    ("Actual/Actual", "ACT/ACT-ICMA"), ("ACT/ACT-ICMA", "ACT/ACT-ICMA"),
])
def test_day_count_spellings(raw, expected):
    assert normalize_day_count(raw) == expected


@pytest.mark.parametrize("raw", ["XYZ/999", "", None, np.nan, 360])
def test_unknown_day_counts_are_none(raw):
    assert normalize_day_count(raw) is None


@pytest.mark.parametrize("raw,expected", [(2, 2.0), ("2", 2.0), ("2.0", 2.0), ("Semi-Annual", 2.0),
                                          ("Quarterly", 4.0), ("annual", 1.0), ("Monthly", 12.0)])
def test_frequency_spellings(raw, expected):
    assert normalize_frequency(raw) == expected


@pytest.mark.parametrize("raw", ["weekly", None, np.nan, ""])
def test_unknown_frequency_is_nan(raw):
    assert np.isnan(normalize_frequency(raw))
