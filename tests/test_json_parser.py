from local_llm_runtime.structured.json_parser import JsonExtractor


def test_json_extractor_extracts_first_object():
    text = 'Here is JSON: {"a": 1, "b": {"c": 2}} done.'
    result = JsonExtractor().parse(text)
    assert result.ok
    assert result.value == {"a": 1, "b": {"c": 2}}


def test_json_extractor_returns_error_when_missing():
    result = JsonExtractor().parse("no json")
    assert not result.ok
