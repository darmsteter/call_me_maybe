from time import perf_counter
from typing import Any

from pydantic import BaseModel

from ..constrained_decoding import TextSource
from .writer import to_json_text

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
    return f"{style}{text}{RESET}" if text else text


def status(message: str) -> None:
    """Print a short status message.

    Args:
        message: Message to print.
    """
    print(_style(f"· {message}", DIM), flush=True)


class ConsoleReporter(BaseModel):
    """Display the progress and the generation process in the terminal.

    The JSON is printed while it is being generated, and each fragment
    is colored by its source: forced by the parser, chosen by the model,
    or autocompleted by the parser.

    Attributes:
        total: Number of requests in the run.
        succeeded: Number of successfully processed requests.
        failed: Number of failed requests.
        run_start: Start time of the run.
        request_start: Start time of the current request.
    """
    total: int = 0
    succeeded: int = 0
    failed: int = 0
    run_start: float = 0.0
    request_start: float = 0.0

    def start_run(self, model_name: str, prompt_count: int,
                  function_count: int) -> None:
        """Print the run header and the color legend.

        Args:
            model_name: Name of the language model.
            prompt_count: Number of requests to process.
            function_count: Number of available functions.
        """
        self.total = prompt_count
        self.run_start = perf_counter()
        legend = "  ".join(
            _style(SOURCE_LABELS[source], SOURCE_STYLES[source])
            for source in TextSource
        )
        print(f"{_style('call_me_maybe', BOLD + CYAN)} · {model_name} · "
              f"{prompt_count} prompts · {function_count} functions")
        print(f"legend: {legend}\n", flush=True)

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
        counter = f"[{index:>{len(str(self.total))}}/{self.total}]"
        print(f"{counter} {bar} {ratio:>4.0%}  {_style(prompt, BOLD)}")
        print(INDENT, end="", flush=True)

    def on_text(self, text: str, source: TextSource) -> None:
        """Print new generated text, colored by its source.

        Args:
            text: Newly generated text.
            source: Who produced the text.
        """
        print(_style(text, SOURCE_STYLES[source]), end="", flush=True)

    def finish_request(self, data: dict[str, Any] | None,
                       failure_reason: str | None = None) -> None:
        """Print the result of the request.

        Args:
            data: Parsed function call, or None if generation failed.
            failure_reason: Description of the failure, if any.
        """
        elapsed = perf_counter() - self.request_start
        if data is None:
            self.failed += 1
            mark = _style("✗ failed", BOLD + RED)
            result = failure_reason or ""
        else:
            self.succeeded += 1
            mark = _style("✓", BOLD + GREEN)
            arguments = ", ".join(
                f"{name}={to_json_text(value, ensure_ascii=False)}"
                for name, value in data["parameters"].items()
            )
            result = f"{_style(data['name'], BOLD)}({arguments})"
        timing = _style(f"{elapsed:.2f}s", DIM)
        print(f"\n{INDENT}{mark} {result}  {timing}\n", flush=True)

    def finish_run(self, output_path: str) -> None:
        """Print the summary of the run.

        Args:
            output_path: Path of the written result file.
        """
        elapsed = perf_counter() - self.run_start
        succeeded = _style(f"✓ {self.succeeded} succeeded", GREEN)
        failed = _style(f"✗ {self.failed} failed",
                        RED if self.failed else DIM)
        print(_style("─" * 48, DIM))
        print(f"{succeeded}   {failed}   total {elapsed:.2f}s")
        print(f"→ {output_path}", flush=True)
