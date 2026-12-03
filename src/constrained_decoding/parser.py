from enum import Enum, auto
import copy
import json
import re

from pydantic import BaseModel, Field
from typing import Any

from ..data_parser import Function
from ..enums import Types

class StateJSON(Enum):
    START = auto()

    EXPECT_VALUE = auto()
    EXPECT_KEY_OR_END = auto()
    EXPECT_KEY = auto()
    EXPECT_COLON = auto()
    EXPECT_COMMA_OR_END = auto()

    IN_STRING = auto()
    IN_ESCAPE = auto()
    IN_UNICODE = auto()

    IN_NUMBER = auto()
    IN_LITERAL = auto()

    COMPLETE = auto()
    INVALID = auto()

class StructureType(Enum):
    OBJECT = 0
    ARRAY = 1

class StringContext(Enum):
    KEY = auto()
    VALUE_FUN = auto()
    KEY_PARAM = auto()
    VALUE_PARAM = auto()

class Output(BaseModel):
    prompt: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    parameters: dict[str, Any] = Field(..., min_length=1)

class JSONParser:
    def __init__(self, function_definitions: list[Function], request):
        self.function_definitions = function_definitions

        self.request = request
        self.generated_text = ""
        self.buffer = ""

        self.state = StateJSON.START
        self.stack = []

        self.current_key = None
        self.current_function = None
        self.appeared_keys = set()
        self.valid_parameter_keys = dict()

        self.key_or_value = None

        self.remaining_parameter_keys: list[str] = []
        self.current_parameter = None
        self.parameters: dict[str, Any] = {}
        self.unicode_left = 0

    correct_key_order = {
        "prompt": 0,
        "name": 1,
        "parameters": 2,
    }

    def _check_key_order(self, key) -> bool:
        index = self.correct_key_order.get(key)

        if index is None or index != len(self.appeared_keys):
            return False

        self.appeared_keys.add(key)
        return True

    def _get_key_candidates(self, prefix: str) -> list[str]:
        next_index = len(self.appeared_keys)

        return [
        key
        for key, index in self.correct_key_order.items()
        if index == next_index and key.startswith(prefix)
    ]

    def _get_parameter_key_candidates(self, prefix: str) -> list[str]:
        return [
            key
            for key in self.valid_parameter_keys
            if key.startswith(prefix)
        ]

    def _select_function(self, function: Function) -> None:
        self.current_function = function
        self.generated_text += function.name[len(self.buffer):]
        self.generated_text += '", "'
        self.buffer = ""
        self.state = StateJSON.IN_STRING
        self.key_or_value = StringContext.KEY
        self._get_function_parameters()

    def _feed_function_name(self, char: str) -> bool:
        if char == '"':
            if not self.buffer:
                return False
            for fun in self.function_definitions:
                if fun.name == self.buffer:
                    self._select_function(fun)
                    return True
            self._invalidate()
            return True

        candidates = [
            fun for fun in self.function_definitions
            if fun.name.startswith(self.buffer + char)
        ]
        if not candidates:
            self._invalidate()
            return True

        self.buffer += char
        self.generated_text += char
        if len(candidates) == 1:
            self._select_function(candidates[0])
            return True
        return False

    def _get_function_parameters(self):
        self.valid_parameter_keys = {}
        for parameter in self.current_function.parameters:
            self.valid_parameter_keys[parameter.name] = parameter.type
        self.remaining_parameter_keys = list(self.valid_parameter_keys)
        self.parameters = {}

    PARTIAL_NUMBER = re.compile(r"^-?\d*(\.\d*)?([eE][+-]?\d*)?$")
    FULL_NUMBER = re.compile(r"^-?\d+(\.\d+)?([eE][+-]?\d+)?$")
    PARTIAL_INTEGER = re.compile(r"^-?\d*$")
    FULL_INTEGER = re.compile(r"^-?\d+$")
    LITERALS = {
        Types.BOOLEAN: {"true": True, "false": False},
        Types.NONE: {"null": None},
    }

    def _invalidate(self) -> None:
        self.state = StateJSON.INVALID
        self.generated_text = "{}"

    def _start_parameter_value(self, name: str) -> None:
        self.current_parameter = name
        self.remaining_parameter_keys.remove(name)
        self.buffer = ""
        param_type = self.valid_parameter_keys[name]

        self.generated_text += '": '
        if param_type == Types.STRING:
            self.generated_text += '"'
            self.state = StateJSON.IN_STRING
            self.key_or_value = StringContext.VALUE_PARAM
        elif param_type in (Types.NUMBER, Types.INTEGER):
            self.state = StateJSON.IN_NUMBER
        else:
            self.state = StateJSON.IN_LITERAL

    def _finish_parameter_value(self, value: Any) -> None:
        self.parameters[self.current_parameter] = value
        self.current_parameter = None
        self.buffer = ""

        if self.remaining_parameter_keys:
            self.generated_text += ', "'
            self.state = StateJSON.IN_STRING
            self.key_or_value = StringContext.KEY_PARAM
        else:
            self.generated_text += '}}'
            self.state = StateJSON.COMPLETE

    def _feed_parameter_key(self, char: str) -> bool:
        if not self.buffer and char in ' \n\t,"':
            return False
        if char == '"':
            if self.buffer in self.remaining_parameter_keys:
                self._start_parameter_value(self.buffer)
                return True
            self._invalidate()
            return True

        candidates = [
            key for key in self.remaining_parameter_keys
            if key.startswith(self.buffer + char)
        ]
        if not candidates:
            self._invalidate()
            return True

        self.buffer += char
        self.generated_text += char
        if len(candidates) == 1:
            self.generated_text += candidates[0][len(self.buffer):]
            self._start_parameter_value(candidates[0])
            return True
        return False

    def _feed_string_value(self, char: str) -> bool:
        if self.state == StateJSON.IN_ESCAPE:
            if char == 'u':
                self.state = StateJSON.IN_UNICODE
                self.unicode_left = 4
            elif char in '"\\/bfnrt':
                self.state = StateJSON.IN_STRING
            else:
                self._invalidate()
                return True
        elif self.state == StateJSON.IN_UNICODE:
            if char not in "0123456789abcdefABCDEF":
                self._invalidate()
                return True
            self.unicode_left -= 1
            if self.unicode_left == 0:
                self.state = StateJSON.IN_STRING
        elif char == '\\':
            self.state = StateJSON.IN_ESCAPE
        elif char == '"':
            value = json.loads('"' + self.buffer + '"')
            self.generated_text += '"'
            self._finish_parameter_value(value)
            return True
        elif char in "\n\r":
            self._invalidate()
            return True

        self.buffer += char
        self.generated_text += char
        return False

    def _feed_number_value(self, char: str) -> bool:
        param_type = self.valid_parameter_keys[self.current_parameter]
        if param_type == Types.INTEGER:
            partial, full, cast = self.PARTIAL_INTEGER, self.FULL_INTEGER, int
        else:
            partial, full, cast = self.PARTIAL_NUMBER, self.FULL_NUMBER, float

        if partial.match(self.buffer + char):
            self.buffer += char
            self.generated_text += char
            return False
        if not self.buffer and char in " \n\t":
            return False
        if not full.match(self.buffer):
            self._invalidate()
            return True
        self._finish_parameter_value(cast(self.buffer))
        return True

    def _feed_literal_value(self, char: str) -> bool:
        if not self.buffer and char in " \n\t":
            return False
        literals = self.LITERALS.get(
            self.valid_parameter_keys[self.current_parameter], {})
        candidates = [
            lit for lit in literals if lit.startswith(self.buffer + char)
        ]
        if not candidates:
            self._invalidate()
            return True
        self.buffer += char
        if len(candidates) == 1:
            self.generated_text += candidates[0][len(self.buffer) - 1:]
            self._finish_parameter_value(literals[candidates[0]])
            return True
        self.generated_text += char
        return False

    def _feed_parameter_char(self, char: str) -> bool:
        if self.state == StateJSON.IN_STRING \
                and self.key_or_value == StringContext.KEY_PARAM:
            return self._feed_parameter_key(char)
        if self.state == StateJSON.IN_NUMBER:
            return self._feed_number_value(char)
        if self.state == StateJSON.IN_LITERAL:
            return self._feed_literal_value(char)
        return self._feed_string_value(char)

    def _in_parameters(self) -> bool:
        if self.state in (StateJSON.IN_NUMBER, StateJSON.IN_LITERAL,
                          StateJSON.IN_ESCAPE, StateJSON.IN_UNICODE):
            return True
        return self.state == StateJSON.IN_STRING and self.key_or_value in (
            StringContext.KEY_PARAM, StringContext.VALUE_PARAM)

    def clone(self) -> "JSONParser":
        twin = copy.copy(self)
        twin.stack = list(self.stack)
        twin.appeared_keys = set(self.appeared_keys)
        twin.valid_parameter_keys = dict(self.valid_parameter_keys)
        twin.remaining_parameter_keys = list(self.remaining_parameter_keys)
        twin.parameters = dict(self.parameters)
        return twin

    def forced_text(self) -> str | None:
        """Text that is the only valid continuation, or None if the model
        has to choose. Lets the decoder skip a model call.
        """
        if self.state == StateJSON.START:
            return '{"'
        if self.state != StateJSON.IN_STRING:
            return None
        if self.key_or_value == StringContext.KEY:
            next_keys = self._get_key_candidates("")
            return next_keys[0][0] if next_keys else None
        if self.key_or_value == StringContext.KEY_PARAM and not self.buffer:
            if not self.remaining_parameter_keys:
                return None
            # Definition order; the closing quote settles keys that are
            # prefixes of others ("a" vs "ab").
            return self.remaining_parameter_keys[0] + '"'
        return None

    def _snapshot(self) -> tuple:
        return self.state, self.key_or_value, self.buffer, self.generated_text

    def accepts(self, text: str) -> bool:
        probe = self.clone()
        probe.feed(text)
        if probe.state == StateJSON.INVALID:
            return False
        return probe._snapshot() != self._snapshot()

    def feed(self, text: str):
        if self.state in (StateJSON.COMPLETE, StateJSON.INVALID):
            return self.generated_text
        for char in text:
            if self._in_parameters():
                if self._feed_parameter_char(char):
                    return self.generated_text
                continue
            if self.state == StateJSON.START:
                if char == '{':
                    self.state = StateJSON.EXPECT_KEY
                    self.generated_text = self.generated_text + char
                else:
                    self.state = StateJSON.INVALID
                    self.generated_text = "{}"
            elif self.state == StateJSON.EXPECT_KEY:
                if char == '"':
                    self.state = StateJSON.IN_STRING
                    self.key_or_value = StringContext.KEY
                    self.generated_text = self.generated_text + char
            elif self.state == StateJSON.IN_STRING and self.key_or_value == StringContext.KEY:
                key_candidates = self._get_key_candidates(char)
                if len(key_candidates) == 0:
                    self.state = StateJSON.INVALID
                    self.generated_text = "{}"
                    return self.generated_text
                if not self._check_key_order(key_candidates[0]):
                    self.generated_text = "{}"
                    return self.generated_text
                self.generated_text = self.generated_text + key_candidates[0] + '":'
                if key_candidates[0] == 'prompt':
                    prompt = json.dumps(self.request, ensure_ascii=False)
                    self.generated_text += ' ' + prompt + ', "'
                    self.state = StateJSON.IN_STRING
                    self.key_or_value = StringContext.KEY
                    return self.generated_text
                elif key_candidates[0] == 'name':
                    self.generated_text = self.generated_text + ' "'
                    self.state = StateJSON.IN_STRING
                    self.key_or_value = StringContext.VALUE_FUN
                    return self.generated_text
                elif key_candidates[0] == 'parameters':
                    self.generated_text = self.generated_text + ' {"'
                    self.state = StateJSON.IN_STRING
                    self.key_or_value = StringContext.KEY_PARAM
                    return self.generated_text
            if self.state == StateJSON.IN_STRING and self.key_or_value == StringContext.VALUE_FUN:
                if self._feed_function_name(char):
                    return self.generated_text
                continue
        return self.generated_text