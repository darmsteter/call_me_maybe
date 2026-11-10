from ast import List

from pydantic import BaseModel, Field
from enum import StrEnum

class Types(StrEnum):
    NUMBER = "number"
    STRING = "string"
    BOOLEAN = "boolean"
    INTEGER = "integer"

class Parameter(BaseModel):
    name: str = Field(...)
    type: Types = Field(...)

class Function(BaseModel):
    name: str = Field(...)
    description: str = Field(...)
    parameters: list[Parameter] = []
    return_type: Types = Field(...)


class Fields(StrEnum):
    NAME = "name"
    DESCRIPTION = "description"
    PARAMETERS = "parameters"
    RETURNS = "returns"

    @classmethod
    def validate_function(cls, function: dict) -> None:
        allowed_fields = {field for field in cls}
        actual_fields = set(function.keys())

        extra_fields = actual_fields - allowed_fields
        missing_fields = allowed_fields - actual_fields

        if extra_fields:
            raise KeyError(f"Unexpected fields: {extra_fields}")

        if missing_fields:
            raise KeyError(f"Missing fields: {missing_fields}")