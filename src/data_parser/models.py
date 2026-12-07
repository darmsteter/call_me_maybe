import re

from pydantic import BaseModel, Field, model_validator

from ..enums import Types

VALID_NAME_PATTERN = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


class Parameter(BaseModel):
    """Represent a function parameter and its expected type."""

    name: str = Field(..., min_length=1, max_length=100)
    type: Types = Field(...)

    @model_validator(mode='after')
    def validate_name(self) -> 'Parameter':
        """Validate the parameter name."""

        if not VALID_NAME_PATTERN.fullmatch(self.name):
            raise ValueError(
                f"Invalid parameter name: {self.name}. "
                "Should be alphanumeric or underscore "
                "and can't start with numbers."
            )
        return self


class Function(BaseModel):
    """Represent a function definition used for function calling."""

    name: str = Field(..., min_length=1, max_length=100)
    description: str = Field(..., min_length=1, max_length=500)
    parameters: list[Parameter] = Field(..., min_length=1)
    return_type: Types = Field(...)

    @model_validator(mode='after')
    def validate_function(self) -> 'Function':
        """Validate the function name and its parameters."""

        if not VALID_NAME_PATTERN.fullmatch(self.name):
            raise ValueError(
                f"Invalid function name: {self.name}. "
                "Should be alphanumeric or underscore "
                "and can't start with numbers."
            )

        return self


class Prompt(BaseModel):
    """Represent a user request passed to the function calling model."""

    prompt: str = Field(..., min_length=1, max_length=5000)
