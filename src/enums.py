from enum import StrEnum
from typing import Any


class Flags(StrEnum):
    FUNCTIONS_DEFINITION = "--functions_definition"
    INPUT = "--input"
    OUTPUT = "--output"


class DefaultFiles(StrEnum):
    FUNCTIONS_DEFINITION = "data/input/functions_definition.json"
    INPUT = "data/input/function_calling_tests.json"
    OUTPUT = "data/output/function_calls.json"


class Types(StrEnum):
    NUMBER = "number"
    STRING = "string"
    BOOLEAN = "boolean"
    INTEGER = "integer"
    NONE = "none"


class Fields(StrEnum):
    NAME = "name"
    DESCRIPTION = "description"
    PARAMETERS = "parameters"
    RETURNS = "returns"

    @classmethod
    def validate_function(cls, function: dict[str, Any]) -> None:
        allowed_fields = {field for field in cls}
        actual_fields = set(function.keys())

        extra_fields = actual_fields - allowed_fields
        missing_fields = allowed_fields - actual_fields

        if extra_fields:
            raise KeyError(f"Unexpected fields: {extra_fields}")

        if missing_fields:
            raise KeyError(f"Missing fields: {missing_fields}")
