import sys
from .writer import to_json_text
from time import perf_counter
from typing import Any, TextIO

from ..constrained_decoding import TextSource

RESET = "\033[0m"
DIM = "\033[2m"
BOLD = "\033[1m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
CYAN = "\033[36m"

SOURCE_STYLES = {
    TextSource.FORCED: DIM,
    TextSource.LLM: BOLD + GREEN,
    TextSource.AUTO: YELLOW,
}
SOURCE_LABELS = {
    TextSource.FORCED: "forced",
    TextSource.LLM: "LLM",
    TextSource.AUTO: "autocomplete",
}

BAR_WIDTH = 20
INDENT = "  "


def _style(text: str, style: str) -> str:
    """Wrap text in ANSI color codes."""
    if not text:
        return text
    return f"{style}{text}{RESET}"


def _format_call(data: dict[str, Any]) -> str:
    """Format a function call as name(param=value, ...)."""
    arguments = ", ".join(
        f"{name}={to_json_text(value, ensure_ascii=False)}"
        for name, value in data.get("parameters", {}).items()
    )
    name = _style(str(data.get("name")), BOLD)
    return f"{name}({arguments})"


class ConsoleReporter:
    """Display the progress and the generation process in the terminal.

    The JSON is printed while it is being generated, and each fragment
    is colored by its source: forced by the parser, chosen by the model,
    or autocompleted by the parser.
    """
    def __init__(self, stream: TextIO = sys.stdout) -> None:
        """Initialize the reporter.

        Args:
            stream: Stream used for the output.
        """
        self.stream = stream

        self.total = 0
        self.succeeded = 0
        self.failed = 0
        self.run_start = 0.0

        self.request_start = 0.0

    def status(self, message: str) -> None:
        """Print a short status message.

        Args:
            message: Message to print.
        """
        self._print(_style(f"· {message}", DIM))

    def start_run(self, model_name: str, prompt_count: int,
                  function_count: int) -> None:
        """Print the run header.

        Args:
            model_name: Name of the language model.
            prompt_count: Number of requests to process.
            function_count: Number of available functions.
        """
        self.total = prompt_count
        self.run_start = perf_counter()
        title = _style("call_me_maybe", BOLD + CYAN)
        self._print(
            f"{title} · {model_name} · "
            f"{prompt_count} prompts · {function_count} functions"
        )
        legend = "  ".join(
            _style(SOURCE_LABELS[source], SOURCE_STYLES[source])
            for source in TextSource
        )
        self._print(f"legend: {legend}")
        self._print()

    def start_request(self, index: int, prompt: str) -> None:
        """Print the progress bar and the request being processed.

        Args:
            index: 1-based index of the request.
            prompt: Text of the user request.
        """
        self.request_start = perf_counter()

        ratio = index / self.total if self.total else 1.0
        filled = round(BAR_WIDTH * ratio)
        bar = (_style("█" * filled, CYAN)
               + _style("░" * (BAR_WIDTH - filled), DIM))
        width = len(str(self.total))
        counter = f"[{index:>{width}}/{self.total}]"
        prompt_text = _style(prompt, BOLD)
        self._print(f"{counter} {bar} {ratio:>4.0%}  {prompt_text}")
        self._write(INDENT)

    def on_text(self, text: str, source: TextSource) -> None:
        """Print new generated text, colored by its source.

        Matches the TextCallback signature of the decoder.

        Args:
            text: Newly generated text.
            source: Who produced the text.
        """
        self._write(_style(text, SOURCE_STYLES[source]))

    def finish_request(self, data: dict[str, Any] | None,
                       failure_reason: str | None = None) -> None:
        """Print the generated JSON and the result of the request.

        Args:
            data: Parsed function call, or None if generation failed.
            failure_reason: Description of the failure, if any.
        """
        elapsed = perf_counter() - self.request_start
        self._print()

        if data is None:
            self.failed += 1
            mark = _style("✗ failed", BOLD + RED)
            result = failure_reason or ""
        else:
            self.succeeded += 1
            mark = _style("✓", BOLD + GREEN)
            result = _format_call(data)

        timing = _style(f"{elapsed:.2f}s", DIM)
        self._print(f"{INDENT}{mark} {result}  {timing}")
        self._print()

    def finish_run(self, output_path: str) -> None:
        """Print the summary of the run.

        Args:
            output_path: Path of the written result file.
        """
        elapsed = perf_counter() - self.run_start
        self._print(_style("─" * 48, DIM))
        succeeded = _style(f"✓ {self.succeeded} succeeded", GREEN)
        failed_style = RED if self.failed else DIM
        failed = _style(f"✗ {self.failed} failed", failed_style)
        self._print(f"{succeeded}   {failed}   total {elapsed:.2f}s")
        self._print(f"→ {output_path}")

    def _write(self, text: str) -> None:
        """Write text without a newline and flush the stream."""
        self.stream.write(text)
        self.stream.flush()

    def _print(self, text: str = "") -> None:
        """Print a line and flush the stream."""
        self._write(text + "\n")
