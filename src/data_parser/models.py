from ..enums import Types

from pydantic import BaseModel, Field


class Parameter(BaseModel):
    name: str = Field(...)
    type: Types = Field(...)

class Function(BaseModel):
    # добавить проверку после измненеия модели
    name: str = Field(...)
    description: str = Field(...)
    parameters: list[Parameter] = []
    return_type: Types = Field(...)

class Prompt(BaseModel):
    prompt: str = Field(...)
