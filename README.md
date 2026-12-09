*This project has been created as part of the 42 curriculum by skorenev.*

# call_me_maybe

## Description

**call_me_maybe** turns natural-language requests into **structured function calls** using a
small local language model ([Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)).

Given:

- a list of **function definitions** (name, description, typed parameters, return type), and
- a list of **user prompts** such as *"What is the sum of 2 and 3?"*,

the program picks the right function and extracts its arguments, producing JSON like:

```json
{
  "prompt": "What is the sum of 2 and 3?",
  "name": "fn_add_numbers",
  "parameters": { "a": 2.0, "b": 3.0 }
}
```

A 0.6B-parameter model is far too small to produce valid JSON with correct function names
reliably on its own. The goal of the project is to make it reliable anyway, with
**constrained decoding**: the model only ever picks from tokens that keep the output valid,
so the result is always well-formed JSON that matches the given function schema.

## Instructions

### Requirements

- Python **3.11+**
- [uv](https://docs.astral.sh/uv/)
- About 1.5 GB of disk space for the model, which is downloaded from Hugging Face on first run.
  The model runs on Apple Silicon (MPS), CUDA or CPU; the device is picked automatically.

### Installation

```bash
make install        # = uv sync
```

This installs the project and the local `llm_sdk` workspace package (PyTorch, transformers,
pydantic, numpy).

### Running

```bash
make run
```

This runs the default input files and writes to `data/output/function_calls.json`.
To use other files:

```bash
uv run python -m src \
    --functions_definition <functions_definition.json> \
    --input <prompts.json> \
    --output <output.json>
```

Every flag is optional; any flag you leave out uses its default:

| Flag                     | Default                                  |
|--------------------------|------------------------------------------|
| `--functions_definition` | `data/input/functions_definition.json`   |
| `--input`                | `data/input/function_calling_tests.json` |
| `--output`               | `data/output/function_calls.json`        |

The output directory is created if it does not exist.

### Other Makefile targets

| Target             | Action                                             |
|--------------------|----------------------------------------------------|
| `make lint`        | `flake8` + `mypy` with strict-ish flags            |
| `make lint-strict` | `flake8` + `mypy --strict`                         |
| `make debug`       | Run under `pdb`                                    |
| `make clean`       | Remove `__pycache__` and `.mypy_cache`             |

### Input formats

**Function definitions** — a non-empty JSON array; each object has exactly these keys:

```json
{
  "name": "fn_add_numbers",
  "description": "Add two numbers together and return their sum.",
  "parameters": { "a": { "type": "number" }, "b": { "type": "number" } },
  "returns": { "type": "number" }
}
```

Supported types: `number`, `integer`, `string`, `boolean`, `none`.
Names must match `^[a-zA-Z_][a-zA-Z0-9_]*$`.

**Prompts** — a non-empty JSON array of `{"prompt": "..."}` objects.

Both files are validated strictly (with pydantic models and a duplicate-key check). Errors
are reported with a clear message instead of a traceback.

## Algorithm explanation

### Overview

Normal generation asks the model for the next token, takes the most likely one, and repeats.
Here, every step goes through a **character-level state machine** (`FunctionCallParser`). It
knows exactly which JSON text is valid at the current point, given the function schema:

```
                ┌──────────── forced by parser ────────────┐ ┌ LLM ┐┌ auto ┐
{"prompt": "What is the sum of 2 and 3?", "name": "fn_add_numbers", ...
```

Generation loop (`constrained_decoding/decoder.py`):

1. **Forced text.** If only one continuation is possible, the parser returns it with
   `get_forced_text()` and it is added directly, with no model call. Examples: the opening
   `{"`, the key names `prompt` / `name` / `parameters`, the copied prompt string, and the
   names of the remaining parameters.
2. **Model step.** Otherwise the model computes logits for the full context
   (prompt + generated text).
3. **Token filtering.** `pick_token` sorts the vocabulary by logit and returns the
   **highest-ranked token that the parser accepts**. It checks the top 100 candidates first
   and falls back to the rest of the vocabulary only if none of them fits.
   `parser.accepts(text)` runs the token on a *clone* of the parser. The token is accepted
   only if the parser does not become `INVALID` **and** its state actually changes, so tokens
   that do nothing (such as pure whitespace) cannot loop forever.
4. **Auto-completion.** As soon as a prefix matches only one option, the parser writes the
   rest itself. For example, `fn_gr` completes to `fn_greet`, a unique parameter-name prefix
   completes to the full name, and `t` completes to `true`.
5. The loop ends when the parser reaches `COMPLETE`, becomes `INVALID`, no token is
   allowed, or `MAX_NEW_TOKENS` (100) steps have passed.

### Parser states

| State                      | Meaning                                                       |
|----------------------------|---------------------------------------------------------------|
| `START`                    | Nothing generated yet; only `{` is allowed                    |
| `EXPECT_KEY`               | Waiting for a top-level key                                   |
| `IN_STRING` + context      | Inside a top-level key, function name, parameter key or value |
| `IN_ESCAPE` / `IN_UNICODE` | Inside `\x` or `\uXXXX` in a string value                     |
| `IN_NUMBER`                | Inside a number; checked with a *partial* number regex        |
| `IN_LITERAL`               | Inside `true` / `false` / `null`                              |
| `COMPLETE` / `INVALID`     | End states                                                    |

### Type-specific rules

- **Function name.** Each character must keep the name a prefix of at least one defined
  function. When only one function matches, the parser selects it, writes the rest of its
  name, and loads that function's parameter list.
- **Parameter keys.** Only parameters not yet generated are allowed, and they come in
  schema order, so each one appears exactly once.
- **Strings.** Any characters are allowed except raw newlines. Escapes and `\uXXXX` are
  checked. The value is decoded with `json.loads`, so the output holds the real string.
- **Numbers.** Characters are added while `^-?\d*(\.\d*)?([eE][+-]?\d*)?$` still matches. The
  first character that breaks the pattern ends the number. The full number must then match a
  strict JSON number regex. It is normalized (for example `2` becomes `2.0`), and overflow to
  infinity is written as `1e999` / `-1e999`, which is still valid JSON.
- **Booleans / null.** Prefix matching against the allowed literals.

The model's choices are therefore limited to the **meaning** of the output: which function to
call and what the argument values are. The parser takes care of the **syntax**.

## Design decisions

- **A custom parser instead of a generic JSON grammar.** The output shape is fixed
  (`prompt` → `name` → `parameters`), so a dedicated state machine can force much more text
  than a generic grammar could. It also checks function names and parameter types against the
  real schema, not just JSON syntax.
- **The prompt is copied, not generated.** The `prompt` field is written verbatim from the
  input (with `json.dumps`), so the model cannot change it.
- **Forced text is not sent through the model.** Structural text is added directly, which
  saves a model call each time and removes a whole class of formatting errors.
- **Re-encoding after each step.** After every step the generated text is re-tokenized
  (`prompt_ids + encode(generated_text)`), instead of appending the chosen token ID. Forced
  text, auto-completion and number normalization change the text without going through the
  model's tokens, so the model must always see the *actual* text.
- **Top-100 first, then the full vocabulary.** Running `accepts()` on 150k tokens at every
  step would be slow. The valid token is almost always among the top candidates, and the full
  fallback means a valid token is still found when it isn't.
- **Precomputed token strings.** The whole vocabulary is decoded once per run
  (`build_token_strings`), so token text is a simple list lookup.
- **pydantic everywhere.** Input models, the parser and the console reporter are pydantic
  models. This gives typed, validated data and an easy `model_copy()` to clone the parser
  for `accepts()`.
- **Never crash on a single prompt.** If generation does not reach `COMPLETE`, the prompt is
  written to the output with `"name": null` and the run continues.
- **Clear errors.** Each kind of failure (file access, function file, request file, CLI
  arguments, model loading) has its own exception type and a human-readable message.
- **Visual output.** The console shows the JSON as it is generated, colored by who wrote
  each part: *forced* (dim), *LLM* (green) and *autocomplete* (yellow). This made debugging the
  decoder much easier.

## Performance analysis

Measured on the provided test set (11 prompts, 5 functions) on an Apple Silicon Mac (MPS):

| Metric                             | Result                                     |
|------------------------------------|--------------------------------------------|
| Valid JSON output                  | **11 / 11 (100%)** — guaranteed by design  |
| Correct function selected          | **11 / 11**                                |
| Correct arguments                  | **11 / 11**                                |
| Total generation time              | **≈ 166 s**  |


- **Accuracy.** Syntax and schema errors cannot happen. Wrong function names, unknown
  parameters, missing parameters and badly typed values are all ruled out by construction. The
  only remaining errors are *semantic*: a wrong but valid function choice or a wrong argument
  value. The prompt includes the function descriptions and a hint about Python regex syntax,
  which is enough for the model to produce `\d+` and `[aeiouAEIOU]` correctly.
- **Speed.** Most of the structure is forced or auto-completed, so the model is called only
  for the parts that need a decision. Calls with long string arguments (regex substitution)
  are the slowest because every character of the string comes from the model. The main
  remaining cost is that every step runs the model on the full context without a KV-cache.
- **Reliability.** The output file is always valid JSON (including the `±inf` edge case), and
  a failing prompt never stops the run.

## Challenges faced

- **Tokens do not line up with JSON structure.** One BPE token can contain a closing quote
  plus a comma, or a space plus the start of a value. The parser therefore works **character
  by character** and accepts or rejects whole tokens by running them on a clone.
- **Whitespace tokens and infinite loops.** Tokens such as `" "` were "valid" but did not move
  the parser forward, so generation could get stuck. Fix: `accepts()` also requires the parser
  state to actually change.
- **Ending a number.** A number has no closing delimiter, so the parser cannot know it is
  finished until a character that does not fit arrives. This is handled with two regexes: a
  *partial* one used while reading and a *full* one used to validate the finished number.
- **Infinite floats.** A value like `1e400` became `inf`, and Python's `json` writes it as
  `Infinity`, which is invalid JSON. Both the parser and the writer now output `1e999` /
  `-1e999`.
- **Escapes in strings.** Regex arguments contain backslashes (`\d`). Unknown escapes are
  preserved and `\uXXXX` is checked digit by digit, so the stored value matches what the model
  meant.
- **Keeping the model's view consistent.** After forced text and auto-completion, the token
  history no longer matched the text. Re-encoding the full generated text at each step fixed
  strange continuations.
- **Prompt engineering for a tiny model.** Without guidance the model wrote regexes poorly.
  Adding "Copy string values exactly" and a short regex syntax hint fixed the substitution
  cases.

## Testing strategy

- **End-to-end runs** on the provided `function_calling_tests.json`, checking each output
  against the expected function and arguments (currently 11/11).
- **Live colored trace.** The forced / LLM / autocomplete coloring shows exactly where each
  character came from, which made it easy to spot parser bugs.
- **Parser unit checks.** `FunctionCallParser` was fed hand-written text fragments (whole
  calls, token-sized pieces, invalid names, bad numbers, escapes, `true`/`false`/`null`)
  without loading the model, and the resulting `state` and `generated_text` were checked.
- **Input validation cases.** Malformed JSON, empty arrays, duplicate keys, duplicate function
  names, unknown or missing fields, invalid identifiers, unsupported types, unreadable or
  missing files, and bad CLI flags all produce a clean error message and no traceback.
- **Edge-case prompts.** Huge numbers (`±inf`), negative and exponent numbers, quotes and
  Unicode in strings.
- **Static analysis.** `make lint` / `make lint-strict` (flake8 + mypy `--strict`).

## Example usage

```bash
$ make run
· Loading model Qwen/Qwen3-0.6B...
call_me_maybe · Qwen/Qwen3-0.6B · 11 prompts · 5 functions
legend: forced  LLM  autocomplete

· Decoding model vocabulary...
[ 1/11] ██░░░░░░░░░░░░░░░░░░   9%  What is the sum of 2 and 3?
  {"prompt": "What is the sum of 2 and 3?", "name": "fn_add_numbers", "parameters": {"a":2.0, "b":3.0}}
  ✓ fn_add_numbers(a=2.0, b=3.0)  1.63s
...
[ 9/11] ████████████████░░░░  82%  Replace all numbers in "Hello 34 I'm 233 years old" with NUMBERS
  {"prompt": "...", "name": "fn_substitute_string_with_regex", "parameters": {"source_string":"Hello 34 I'm 233 years old", "regex":"\\d+", "replacement":"NUMBERS"}}
  ✓ fn_substitute_string_with_regex(source_string="Hello 34 I'm 233 years old", regex="\\d+", replacement="NUMBERS")  4.21s
...
────────────────────────────────────────────────
✓ 11 succeeded   ✗ 0 failed   total 20.08s
→ data/output/function_calls.json
```

Custom files:

```bash
uv run python -m src --input my_prompts.json --output results/out.json
```

Error handling:

```bash
$ uv run python -m src --input missing.json
File error: File not found: 'missing.json'.

$ uv run python -m src --foo bar
Incorrect flag for running program: --foo.
Usage: uv run python -m src [--functions_definition <function_definition_file>] [--input <input_file>] [--output <output_file>]
```

## Project structure

```
src/
├── __main__.py / call_me_maybe.py   # CLI entry point, argument parsing, error handling
├── constrained_decoding/
│   ├── parser.py          # FunctionCallParser — the JSON/schema state machine
│   ├── decoder.py         # generation loop (forced text, model step, reporting)
│   ├── token_selector.py  # pick highest-logit token accepted by the parser
│   └── token_utils.py     # precompute decoded text of every vocabulary token
├── data_parser/           # pydantic models + strict loading of input JSON files
├── prompt/build.py        # prompt construction and per-request processing
├── output/                # colored console reporter + strict JSON writer
├── enums.py / errors.py / file_access.py
llm_sdk/                   # provided wrapper around the Hugging Face model
```

## Resources

- [Hugging Face Transformers — Generation strategies](https://huggingface.co/docs/transformers/generation_strategies)
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- Willard & Louf, *Efficient Guided Generation for Large Language Models* (2023) — [arXiv:2307.09702](https://arxiv.org/abs/2307.09702) (the idea behind Outlines)
- [Outlines](https://github.com/dottxt-ai/outlines) and [llama.cpp GBNF grammars](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md) — existing constrained-decoding implementations
- [OpenAI — Function calling guide](https://platform.openai.com/docs/guides/function-calling) / [Anthropic — Tool use](https://docs.anthropic.com/en/docs/build-with-claude/tool-use)
- [RFC 8259 — The JSON Data Interchange Format](https://datatracker.ietf.org/doc/html/rfc8259)
- [Hugging Face NLP Course — Byte-Pair Encoding tokenization](https://huggingface.co/learn/nlp-course/chapter6/5)
- [pydantic documentation](https://docs.pydantic.dev/)
- [uv documentation](https://docs.astral.sh/uv/)

### Use of AI

AI assistants (Claude) were used as a support tool, not to write the core logic:

- **Understanding the topic.** Explanations of logits, tokenization (BPE) and how constrained
  / grammar-guided decoding works in general.
- **Debugging help.** Discussing edge cases such as whitespace-only tokens, number
  termination, `Infinity` in JSON and escape sequences, once these had shown up during testing.
- **Code review and style.** Suggestions for docstrings, type hints for `mypy --strict`, and
  clearer error messages.
- **Documentation.** Drafting and structuring this README.

The parser state machine, the decoding loop and the overall architecture were designed and
implemented by me; all AI suggestions were reviewed, tested and adapted before use.
