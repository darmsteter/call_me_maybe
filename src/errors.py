class FunctionsParserError(Exception):
    def __init__(self, message: str = "Unknown function parser error"):
        self.message = message
        super().__init__(self.message)

class RequestParserError(Exception):
    def __init__(self, message: str = "Unknown request parser error"):
        self.message = message

class FileError(Exception):
    def __init__(self, message: str = "Unknown file error"):
        self.message = message
        super().__init__(self.message)

    def __str__(self) -> str:
        return self.message

class RunningError(Exception):
    def __init__(self, message: str = "Unknown running error"):
        self.message = message