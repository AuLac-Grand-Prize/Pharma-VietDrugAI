from vietdrugai.services.interaction_service import InteractionService


def test_classify_risk_none() -> None:
    assert InteractionService._classify_risk([]) == "none"


def test_classify_risk_high_when_contraindicated() -> None:
    pairs = [{"severity": "contraindicated"}]
    assert InteractionService._classify_risk(pairs) == "high"


def test_classify_risk_moderate() -> None:
    pairs = [{"severity": "moderate"}, {"severity": "low"}]
    assert InteractionService._classify_risk(pairs) == "moderate"
