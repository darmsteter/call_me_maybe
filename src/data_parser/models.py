from ..errors import FunctionsParserError
from ..enums import Types

import re

from pydantic import BaseModel, Field, model_validator

class Parameter(BaseModel):
    name: str = Field(...)
    type: Types = Field(...)

class Function(BaseModel):
    name: str = Field(..., )
    description: str = Field(..., max_length=500)
    parameters: list[Parameter] = []
    return_type: Types = Field(...)

    @model_validator(mode='after')
    def check_valid_name(self) -> 'Function':
        match = re.match(r"^[a-zA-Z_]+[a-zA-Z0-9_]*$", self.name)
        if match is None:
            raise FunctionsParserError(
                f"Invalid function name: {self.name}. "
                "Should be alphanumeric or underscore and can't start with numbers."
            )
        if len(self.parameters) == 0:
            raise FunctionsParserError(
                "Function should have at least one parameter. "
            )
        return self


class Prompt(BaseModel):
    prompt: str = Field(...)
