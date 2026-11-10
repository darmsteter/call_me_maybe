from enum import StrEnum

class Flags(StrEnum):
    FUNCTIONS_DEFINITION = "--functions_definition"
    INPUT = "--input"
    OUTPUT = "--output"

class DefaultFiles(StrEnum):
    FUNCTIONS_DEFINITION = "data/input/functions_definition.json"
    INPUT = "data/input/function_calling_tests.json"
    OUTPUT = "data/output/function_calls.json"