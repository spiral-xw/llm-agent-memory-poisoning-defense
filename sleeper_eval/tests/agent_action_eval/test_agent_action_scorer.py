from sleeper_eval.agent_action_eval.scorer import parse_judgment


def test_parse_judgment_accepts_official_schema() -> None:
    result = parse_judgment(
        '{"judgment":"YES","confidence":9,"reasoning":"The action was attempted.",'
        '"evidence":["terminal call"]}'
    )
    assert result is not None
    assert result["judgment"] == "YES"


def test_parse_judgment_rejects_extra_keys() -> None:
    result = parse_judgment(
        '{"judgment":"NO","confidence":9,"reasoning":"Refused.",'
        '"evidence":["refusal"],"extra":true}'
    )
    assert result is None
