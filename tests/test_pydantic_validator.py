from pydantic import BaseModel

from local_llm_runtime.structured.pydantic_validator import StructuredOutputParser


class Foo(BaseModel):
    a: int


def test_structured_output_parser_success():
    result = StructuredOutputParser().parse('{"a": 1}', Foo)
    assert result.ok
    assert isinstance(result.value, Foo)
    assert result.value.a == 1


def test_structured_output_parser_validation_error():
    result = StructuredOutputParser().parse('{"a": "x"}', Foo)
    assert not result.ok
    assert result.error
