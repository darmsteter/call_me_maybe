import json
import math
import re
from enum import Enum, auto
from typing import Any, ClassVar

from pydantic import BaseModel, Field

from ..data_parser import Function
from ..enums import Types


class ParserState(Enum):
    """Represent the current state of the JSON parser.

    States describe the parser's progress while processing
    a JSON string character by character.

    START: No JSON content has been parsed yet.
    EXPECT_KEY: The parser expects a JSON object key.
    IN_STRING: The parser is processing a string.
    IN_ESCAPE: The parser is processing an escape sequence.
    IN_UNICODE: The parser is processing a Unicode escape sequence.
    IN_NUMBER: The parser is processing a numeric value.
    IN_LITERAL: The parser is processing a JSON literal.
    COMPLETE: The JSON structure has been fully parsed.
    INVALID: The input cannot form a valid JSON structure.
    """
    START = auto()

    EXPECT_KEY = auto()

    IN_STRING = auto()
    IN_ESCAPE = auto()
    IN_UNICODE = auto()

    IN_NUMBER = auto()
    IN_LITERAL = auto()

    COMPLETE = auto()
    INVALID = auto()


class StringContext(Enum):
    """Represent the context of a string being parsed.

    TOP_LEVEL_KEY: A key in the top-level JSON object.
    FUNCTION_NAME: A function name in the function call.
    PARAMETER_KEY: A parameter key inside the parameters object.
    PARAMETER_VALUE: A parameter value inside the parameters object.
    """
    TOP_LEVEL_KEY = auto()
    FUNCTION_NAME = auto()
    PARAMETER_KEY = auto()
    PARAMETER_VALUE = auto()


class FunctionCallParser(BaseModel):
    """Parse and validate a function call during constrained generation.

    The parser tracks the generated JSON text and its parsing state,
    validates keys and parameter values against the available function
    definitions, and provides forced text when the next part of the
    output can be determined without model generation.

    Attributes:
        function_definitions: Available function definitions used
            to validate function names and parameters.
        request: Original user request included in the generated output.
        generated_text: JSON text generated so far.
        value_buffer: Characters of the value currently being parsed.
        state: Current parser state.
        string_context: Kind of string currently being parsed.
        unicode_digits_remaining: Hex digits left in a \\u escape.
        current_function: Function selected by the model, if any.
        seen_keys: Top-level keys already generated.
        parameter_types: Types of the selected function's parameters.
        remaining_parameters: Parameters not generated yet.
        current_parameter_name: Parameter whose value is being parsed.
        parameters: Parsed parameter values.
    """
    EXPECTED_KEYS: ClassVar[tuple[str, ...]] = (
        "prompt", "name", "parameters"
    )
    PARTIAL_NUMBER_PATTERN: ClassVar[re.Pattern[str]] = re.compile(
        r"^-?\d*(\.\d*)?([eE][+-]?\d*)?$"
    )
    FULL_NUMBER_PATTERN: ClassVar[re.Pattern[str]] = re.compile(
        r"^-?\d+(\.\d+)?([eE][+-]?\d+)?$"
    )
    JSON_LITERAL_VALUES: ClassVar[dict[Types, dict[str, Any]]] = {
        Types.BOOLEAN: {"true": True, "false": False},
        Types.NONE: {"null": None},
    }

    # Input data
    function_definitions: list[Function] = Field(..., min_length=1)
    request: str

    # Generated content
    generated_text: str = ""
    value_buffer: str = ""

    # Parser state
    state: ParserState = ParserState.START
    string_context: StringContext | None = None
    unicode_digits_remaining: int = 0

    # Function selection
    current_function: Function | None = None

    # Parameter tracking
    seen_keys: set[str] = Field(default_factory=set)
    parameter_types: dict[str, Types] = Field(default_factory=dict)
    remaining_parameters: list[str] = Field(default_factory=list)
    current_parameter_name: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)

    def process_text(self, text: str) -> str:
        """Process generated text and update the parser state.

        Processes the input character by character, delegating
        parameter and function name parsing to specialized handlers.

        Args:
            text: The next generated text fragment.

        Returns:
            The current generated JSON text.
        """
        if self.state in (ParserState.COMPLETE, ParserState.INVALID):
            return self.generated_text
        for char in text:
            if self._is_in_parameters():
                if self._process_parameter_char(char):
                    return self.generated_text
                continue
            if self.state == ParserState.START:
                if char == '{':
                    self.state = ParserState.EXPECT_KEY
                    self.generated_text = self.generated_text + char
                else:
                    self._invalidate()
                    return self.generated_text
            elif self.state == ParserState.EXPECT_KEY:
                if char == '"':
                    self.state = ParserState.IN_STRING
                    self.string_context = StringContext.TOP_LEVEL_KEY
                    self.generated_text = self.generated_text + char
            elif (
                    self.state == ParserState.IN_STRING
                    and self.string_context == StringContext.TOP_LEVEL_KEY
            ):
                next_key = self._get_next_key(char)
                if next_key is None:
                    self._invalidate()
                    return self.generated_text
                if not self._check_and_register_key(next_key):
                    self._invalidate()
                    return self.generated_text
                self.generated_text = self.generated_text + next_key + '":'
                if next_key == 'prompt':
                    prompt = json.dumps(self.request, ensure_ascii=False)
                    self.generated_text += ' ' + prompt + ', "'
                    self.state = ParserState.IN_STRING
                    self.string_context = StringContext.TOP_LEVEL_KEY
                    return self.generated_text
                elif next_key == 'name':
                    self.generated_text += ' "'
                    self.state = ParserState.IN_STRING
                    self.string_context = StringContext.FUNCTION_NAME
                    return self.generated_text
                elif next_key == 'parameters':
                    self.generated_text += ' {'
                    self.state = ParserState.IN_STRING
                    self.string_context = StringContext.PARAMETER_KEY
                    if len(self.remaining_parameters) == 0:
                        self.generated_text += '}}'
                        self.state = ParserState.COMPLETE
                        return self.generated_text
                    self.generated_text += '"'
                    return self.generated_text
            if (
                    self.state == ParserState.IN_STRING
                    and self.string_context == StringContext.FUNCTION_NAME
            ):
                if self._process_function_name(char):
                    return self.generated_text
                continue
        return self.generated_text

    def get_forced_text(self) -> str | None:
        """Return text that can be generated without model prediction."""
        if self.state == ParserState.START:
            return '{"'
        if self.state != ParserState.IN_STRING:
            return None
        if self.string_context == StringContext.TOP_LEVEL_KEY:
            next_key = self._get_next_key("")
            return next_key if next_key else None
        if (
                self.string_context == StringContext.PARAMETER_KEY
                and not self.value_buffer
        ):
            if not self.remaining_parameters:
                return None
            return self.remaining_parameters[0] + '"'
        return None

    def accepts(self, text: str) -> bool:
        """Check whether text advances the parser without invalidating it.

        The check is performed on a copy, leaving the current parser
        state unchanged.

        Args:
            text: The text to validate.

        Returns:
            True if the text is accepted and changes the parser state,
            False otherwise.
        """
        probe = self._clone()
        probe.process_text(text)
        if probe.state == ParserState.INVALID:
            return False
        return probe._snapshot() != self._snapshot()

    def _check_and_register_key(self, key: str) -> bool:
        """Check whether a key is expected and register it.

        A key is accepted only if it matches the next expected position
        in the JSON structure.

        Args:
            key: The key to validate.

        Returns:
            True if the key is valid and registered, False otherwise.
        """
        if key != self.EXPECTED_KEYS[len(self.seen_keys)]:
            return False

        self.seen_keys.add(key)
        return True

    def _get_next_key(self, prefix: str) -> str | None:
        """Get the next expected key matching the given prefix.

        Args:
            prefix: The beginning of the key to match.

        Returns:
            The matching key, or None if no key matches.
        """
        if len(self.seen_keys) >= len(self.EXPECTED_KEYS):
            return None

        next_key = self.EXPECTED_KEYS[len(self.seen_keys)]
        return next_key if next_key.startswith(prefix) else None

    def _invalidate(self) -> None:
        """Mark the parser as invalid and reset the generated output."""
        self.state = ParserState.INVALID
        self.generated_text = "{}"

    def _process_function_name(self, char: str) -> bool:
        """Process a character while parsing a function name.

        Matches the generated function name against available function
        definitions. Selects the function when its name is identified
        or invalidates the parser if no matching function exists.

        Args:
            char: The next character of the function name.

        Returns:
            True if function selection or parser invalidation occurred,
            False if more characters can be processed.
        """
        if char == '"':
            if not self.value_buffer:
                self._invalidate()
                return True
            for function in self.function_definitions:
                if function.name == self.value_buffer:
                    self._select_function(function)
                    return True
            self._invalidate()
            return True

        candidates = [
            fun for fun in self.function_definitions
            if fun.name.startswith(self.value_buffer + char)
        ]
        if not candidates:
            self._invalidate()
            return True

        self.value_buffer += char
        self.generated_text += char
        if len(candidates) == 1:
            self._select_function(candidates[0])
            return True
        return False

    def _select_function(self, function: Function) -> None:
        """Select a function and prepare the parser for its parameters.

        Completes the function name in the generated JSON, updates
        the parser state and initializes the function parameter data.

        Args:
            function: The selected function definition.
        """
        self.current_function = function
        self.generated_text += function.name[len(self.value_buffer):]
        self.generated_text += '", "'
        self.value_buffer = ""
        self.state = ParserState.IN_STRING
        self.string_context = StringContext.TOP_LEVEL_KEY
        self._initialize_function_parameters()

    def _initialize_function_parameters(self) -> None:
        """Initialize parameter tracking for the selected function.

        Builds a mapping of valid parameter names to their types
        and resets the state used to track parameter values.
        """
        if self.current_function is None:
            raise ValueError("No function has been selected")

        self.parameter_types = {}

        for parameter in self.current_function.parameters:
            self.parameter_types[parameter.name] = parameter.type

        self.remaining_parameters = list(self.parameter_types)
        self.parameters = {}

    def _start_parameter_value(self, name: str) -> None:
        """Prepare the parser to process a parameter value.

        Records the parameter name, removes it from the remaining keys,
        and sets the parser state according to the parameter type.

        Args:
            name: The name of the parameter whose value is being processed.
        """
        self.current_parameter_name = name
        self.remaining_parameters.remove(name)
        self.value_buffer = ""

        parameter_type = self.parameter_types[name]

        self.generated_text += '":'

        if parameter_type == Types.STRING:
            self.generated_text += '"'
            self.state = ParserState.IN_STRING
            self.string_context = StringContext.PARAMETER_VALUE
        elif parameter_type in (Types.NUMBER, Types.INTEGER):
            self.state = ParserState.IN_NUMBER
        else:
            self.state = ParserState.IN_LITERAL

    def _finish_parameter_value(self, value: Any) -> None:
        """Store a completed parameter value and update the parser state.

        If more parameters remain, prepares the parser to process
        the next parameter key. Otherwise, completes the JSON object.

        Args:
            value: The parsed parameter value.
        """
        if self.current_parameter_name is None:
            raise ValueError("No parameter is currently being processed")

        self.parameters[self.current_parameter_name] = value
        self.current_parameter_name = None
        self.value_buffer = ""

        if self.remaining_parameters:
            self.generated_text += ', "'
            self.state = ParserState.IN_STRING
            self.string_context = StringContext.PARAMETER_KEY
        else:
            self.generated_text += '}}'
            self.state = ParserState.COMPLETE

    def _process_parameter_char(self, char: str) -> bool:
        """Delegate parameter parsing to the appropriate handler.

        Args:
            char: The next character to process.

        Returns:
            The result returned by the selected parsing handler.
        """
        if (
                self.state == ParserState.IN_STRING
                and self.string_context == StringContext.PARAMETER_KEY
        ):
            return self._process_parameter_key(char)

        if self.state == ParserState.IN_NUMBER:
            return self._process_number_value(char)

        if self.state == ParserState.IN_LITERAL:
            return self._process_literal_value(char)

        return self._process_string_value(char)

    def _process_parameter_key(self, char: str) -> bool:
        """Process a character while parsing a parameter name.

        Matches the generated parameter name against the remaining
        parameter keys and selects it when a unique match is found.

        Args:
            char: The next character of the parameter name.

        Returns:
            True if a parameter is selected or the parser is invalidated,
            False if more characters can be processed.
        """
        if not self.value_buffer and char in ' \n\t\r,"':
            return False
        if char == '"':
            if self.value_buffer in self.remaining_parameters:
                self._start_parameter_value(self.value_buffer)
                return True
            self._invalidate()
            return True

        candidates = [
            parameter_name for parameter_name in self.remaining_parameters
            if parameter_name.startswith(self.value_buffer + char)
        ]
        if not candidates:
            self._invalidate()
            return True

        self.value_buffer += char
        self.generated_text += char
        if len(candidates) == 1:
            self.generated_text += candidates[0][len(self.value_buffer):]
            self._start_parameter_value(candidates[0])
            return True
        return False

    def _process_string_value(self, char: str) -> bool:
        """Process a character while parsing a string value.

        Handles escape sequences and Unicode escapes, accumulates
        the string content, and completes the parameter value
        when the closing quote is encountered.

        Args:
            char: The next character of the string value.

        Returns:
            True if the parameter value is completed or the parser
            is invalidated, False if string parsing continues.
        """
        if self.state == ParserState.IN_ESCAPE:
            if char == 'u':
                self.state = ParserState.IN_UNICODE
                self.unicode_digits_remaining = 4
            elif char in '"\\/nrt':
                self.state = ParserState.IN_STRING
            elif char in "\n\r":
                self._invalidate()
                return True
            else:
                self.value_buffer += '\\'
                self.generated_text += '\\'
                self.state = ParserState.IN_STRING
        elif not self.value_buffer and char in " \t":
            return False
        elif self.state == ParserState.IN_UNICODE:
            if char not in "0123456789abcdefABCDEF":
                self._invalidate()
                return True
            self.unicode_digits_remaining -= 1
            if self.unicode_digits_remaining == 0:
                self.state = ParserState.IN_STRING
        elif char == '\\':
            self.state = ParserState.IN_ESCAPE
        elif char == '"':
            value = json.loads('"' + self.value_buffer + '"')
            self.generated_text += '"'
            self._finish_parameter_value(value)
            return True
        elif char in "\n\r":
            self._invalidate()
            return True

        self.value_buffer += char
        self.generated_text += char
        return False

    def _process_number_value(self, char: str) -> bool:
        """Process a character while parsing a numeric parameter value.

        Accumulates a number until a character marks its end, validates
        the complete number, and stores the parsed value.

        Args:
            char: The next character of the numeric value.

        Returns:
            True if the number is completed or the parser is invalidated,
            False if number parsing continues.
        """
        if self.PARTIAL_NUMBER_PATTERN.match(self.value_buffer + char):
            self.value_buffer += char
            self.generated_text += char
            return False
        if not self.value_buffer and char in " \n\t":
            return False
        if not self.FULL_NUMBER_PATTERN.match(self.value_buffer):
            self._invalidate()
            return True
        value = float(self.value_buffer)
        if math.isfinite(value):
            normalized = json.dumps(value)
        else:
            normalized = "1e999" if value > 0 else "-1e999"
        self.generated_text = (self.generated_text[:-len(self.value_buffer)]
                               + normalized)
        self._finish_parameter_value(value)
        return True

    def _process_literal_value(self, char: str) -> bool:
        """Process a character while parsing a literal parameter value.

        Matches the generated text against the literals allowed for
        the current parameter and completes the value when a unique
        candidate is identified.

        Args:
            char: The next character of the literal value.

        Returns:
            True if the value is completed or the parser is invalidated,
            False if more characters can be processed.
        """
        if self.current_parameter_name is None:
            raise ValueError("No parameter is currently being processed")

        if not self.value_buffer and char in " \n\t\r":
            return False

        parameter_type = self.parameter_types[self.current_parameter_name]
        literals = self.JSON_LITERAL_VALUES.get(parameter_type, {})

        candidates = [
            literal
            for literal in literals
            if literal.startswith(self.value_buffer + char)
        ]
        if not candidates:
            self._invalidate()
            return True
        self.value_buffer += char
        if len(candidates) == 1:
            self.generated_text += candidates[0][len(self.value_buffer) - 1:]
            self._finish_parameter_value(literals[candidates[0]])
            return True
        self.generated_text += char
        return False

    def _is_in_parameters(self) -> bool:
        """Check whether the parser is processing function parameters."""
        if self.state in (
                ParserState.IN_NUMBER,
                ParserState.IN_LITERAL,
                ParserState.IN_ESCAPE,
                ParserState.IN_UNICODE
        ):
            return True

        return self.state == ParserState.IN_STRING and self.string_context in (
            StringContext.PARAMETER_KEY, StringContext.PARAMETER_VALUE)

    def _clone(self) -> "FunctionCallParser":
        """Create an independent copy of the parser state."""
        clone = self.model_copy()
        clone.seen_keys = set(self.seen_keys)
        clone.parameter_types = dict(self.parameter_types)
        clone.remaining_parameters = list(self.remaining_parameters)
        clone.parameters = dict(self.parameters)
        return clone

    def _snapshot(self) -> tuple[ParserState, StringContext | None, str, str]:
        """Capture the parser state for comparison."""
        return (
            self.state,
            self.string_context,
            self.value_buffer,
            self.generated_text,
        )
