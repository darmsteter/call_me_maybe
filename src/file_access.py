import os

from .errors import FileError


def check_readable(file_path: str) -> None:
    """Check that a file exists and can be read.

    Args:
        file_path: Path to the file.

    Raises:
        FileError: If the file does not exist, is not a regular file,
            or cannot be read.
    """
    if not os.path.exists(file_path):
        raise FileError(f"File not found: '{file_path}'.")
    if not os.path.isfile(file_path):
        raise FileError(f"Not a regular file: '{file_path}'.")
    if not os.access(file_path, os.R_OK):
        raise FileError(f"No permission to read file: '{file_path}'.")


def check_writable(file_path: str) -> None:
    """Check that an existing file can be overwritten.

    A missing file is allowed, because it is created (together with
    its parent directories) when the output is written.

    Args:
        file_path: Path to the file.

    Raises:
        FileError: If the path exists but is not a regular file,
            or the file cannot be written.
    """
    if not os.path.exists(file_path):
        return
    if not os.path.isfile(file_path):
        raise FileError(f"Not a regular file: '{file_path}'.")
    if not os.access(file_path, os.W_OK):
        raise FileError(f"No permission to write file: '{file_path}'.")


def check_files_access(
        functions_definition: str,
        input_file: str,
        output_file: str,
) -> None:
    """Check that all input files are readable and the output is writable.

    Args:
        functions_definition: Paths to file that will be read.
        input_file: Paths to file that will be read.
        output_file: Path to the file that will be written.

    Raises:
        FileError: If any file cannot be accessed as required.
    """
    check_readable(functions_definition)
    check_readable(input_file)
    check_writable(output_file)
