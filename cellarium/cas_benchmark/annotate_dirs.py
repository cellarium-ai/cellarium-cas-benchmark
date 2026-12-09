"""Resolve and validate ``cellarium-cas annotate`` output directories for benchmarking."""

import typing as t
from pathlib import Path

from cellarium.cas.cli._io import (
    INFERRED_LABELS_FILENAME,
    METADATA_FILENAME,
    ONTOLOGY_RESOURCE_FILENAME,
    ONTOLOGY_RESPONSE_FILENAME,
    validate_annotate_output_dir,
)

BENCHMARK_REQUIRED_FILES = (
    # ONTOLOGY_RESPONSE_FILENAME is checked for existence only (as a directory-validity sentinel);
    # its content is not read by the benchmark pipeline.
    ONTOLOGY_RESPONSE_FILENAME,
    INFERRED_LABELS_FILENAME,
    METADATA_FILENAME,
    ONTOLOGY_RESOURCE_FILENAME,
)


def collect_annotate_output_dirs(
    input_path: t.Union[str, Path],
    required_files: t.Sequence[str] = BENCHMARK_REQUIRED_FILES,
    missing_hint: str = "Ensure 'cellarium-cas annotate' was run with --infer-labels and --save-metadata.",
) -> t.List[Path]:
    """
    Resolve a list of annotate output directories from *input_path*.

    *input_path* may be either:

    - A ``.txt`` file where each line is a path to an annotate output directory.
    - A directory whose immediate subdirectories are the annotate output directories.

    Each resolved directory is validated via
    :func:`cellarium.cas.cli._io.validate_annotate_output_dir`.

    :param input_path: Path to a ``.txt`` file or a parent directory.
    :returns: List of validated :class:`~pathlib.Path` objects.
    :raises ValueError: If any resolved directory fails validation.
    """
    input_path = Path(input_path).resolve()
    if input_path.suffix == ".txt":
        lines = input_path.read_text().splitlines()
        dirs = [Path(line.strip()).resolve() for line in lines if line.strip()]
    elif input_path.is_dir():
        dirs = sorted(p for p in input_path.iterdir() if p.is_dir())
    else:
        raise ValueError(f"--annotate-dirs must be a .txt file or a directory, got: {input_path}")

    if not dirs:
        raise ValueError(f"No annotate output directories found in: {input_path}")

    for d in dirs:
        validate_annotate_output_dir(d, required_files=required_files, missing_hint=missing_hint)

    return dirs
