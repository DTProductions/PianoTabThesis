from pathlib import Path
from collections import defaultdict
import argparse
from feature_extraction.helpers.constants import SUBTABLES_DIR
import numpy as np
from itertools import combinations

def group_identical_tables(files: list[Path]) -> list[list[Path]]:
    '''Groups Markdown tables based on their content, with the same columns and row ordering.

    This function uses platform-agnostic newline comparison.

    Args:
        files: a list of Markdown files.

    Returns:
        a list of groups, each containing paths to files with identical content.
        Unique files are represented as single-element groups.
    '''
    duplicates = defaultdict(list)

    for table_file in files:
        # Platform-agnostic newline handling
        table_content = table_file.read_bytes().replace(b"\r\n", b"\n")
        duplicates[table_content].append(table_file)

    return duplicates.values()

def row_set(markdown_file: Path) -> frozenset[str]:
    '''Return the rows of a Markdown table as a frozenset.

    The headers are ignored.

    Args:
        markdown_file: Path to the Markdown file containing the table.

    Returns:
        A frozenset of all rows.
    '''
    lines = markdown_file.read_text(encoding="utf-8").splitlines()
    # Remove header and separator
    rows = lines[2:]
    return frozenset(rows)

def table_header(markdown_file: Path) -> str:
    '''Returns the header row of a Markdown table.

    Args:
        markdown_file: Path to the Markdown file containing the table.

    Returns:
        The table header.
    '''
    lines = markdown_file.read_text(encoding="utf-8").splitlines()
    return lines[0]

def same_headers(base_file: Path, compared_files: list[Path]) -> bool:
    '''Compares whether the header in all **compared_files** matches the header in **base_file**.

    Args:
        base_file: Path to the Markdown file whose header is used for comparison.
        compared_files: Paths to the Markdown files to compare against the base file.

    Returns:
        True if all compared files have the same header as the base file, 
        False otherwise.
    '''
    header = table_header(base_file)

    for table_file in compared_files[1:]:
        if table_header(table_file) != header:
            return False
        
    return True

def same_rows(directory: Path):
    '''Verifies whether 2 tables contain the same rows, even if in different positions.

    More specifically, table A is equal to table B if, and only if, all rows in table A
    are present in table B and all rows in table B are contained in table A.
    '''
    matching_tables = defaultdict(list)

    for table_file in directory.rglob("*.md"):
        rows = row_set(table_file)
        matching_tables[rows].append(table_file)

    for table_files in matching_tables.values():
        if len(table_files) > 1:
            joined_tables = " = ".join([
                str(table_file.relative_to(directory))
                for table_file in table_files
            ])
            print(f"Equal (same rows): {joined_tables}")

def table_subsets(files: list[Path]) -> list[tuple[Path, Path]]:
    '''Identify strict subset relationships between table rows.

    All combinations between **files** are considered.

    Args:
        files: Paths to the Markdown tables to compare.

    Returns:
        A list of (subset, superset) path pairs.
    '''
    subsets = []

    for table_a, table_b in combinations(files, 2):
        rows_a = row_set(table_a)
        rows_b = row_set(table_b)

        if rows_a < rows_b:
            subsets.append((table_a, table_b))
        elif rows_b < rows_a:
            subsets.append((table_b, table_a))

    return subsets

def common_rows(files: list[Path]) -> list[str]:
    '''Return the rows common to all specified Markdown tables.

    Args:
        files: Paths to the Markdown files used for comparison.

    Returns:
        A sorted list of unique data rows present in every table.
        Returns an empty list if no files are provided.
    '''
    if not files:
        return []

    rows = row_set(files[0])

    for table_file in files[1:]:
        rows = rows.intersection(row_set(table_file))

    return sorted(list(rows))

def jaccard_similarity(a: set | frozenset, b: set | frozenset) -> float:
    """Calculate the Jaccard similarity between two sets.

    Args:
        a: The first set of elements.
        b: The second set of elements.

    Returns:
        The ratio of the intersection size to the union size, ranging from
        0.0 (no common elements) to 1.0 (identical sets). Returns 1.0 if
        both sets are empty.
    """
    # If both sets are null, they're equal.
    if len(a) == 0 and len(b) == 0:
        return 1
    
    return len(a.intersection(b)) / len(a.union(b))

def mean_pairwise_similarity(files: list[Path]) -> float | None:
    '''Calculate the jaccard similarity across all table row combinations of **files**.
    
    Args:
        files: A list of files containing Markdown tables.

    Returns:
        The mean pairwise similarity if there are at least 2 tables in **files**, None otherwise.
    '''
    rows = [row_set(table_file) for table_file in files]

    similarities = []

    for a, b in combinations(rows, 2):
        similarity = jaccard_similarity(a, b)
        similarities.append(similarity)

    if not similarities:
        return None

    return np.mean(similarities)

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=[
            "gemma2",
            "qwen3",
            "mistral",
        ],
        required=True
    )

    parser.add_argument(
        "--preset",
        choices=["medium", "good", "high", "best", "extreme"],
        required=False
    )

    parser.add_argument(
        "--split",
        type=int,
        choices=range(5),
        required=False,
    )

    return parser.parse_args()


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["gemma2", "qwen3", "mistral"],
        help="Model whose splits will be compared.",
    )

    parser.add_argument(
        "--compare-models",
        nargs=2,
        choices=["gemma2", "qwen3", "mistral"],
        metavar=("MODEL_A", "MODEL_B"),
        help="Compare the outputs of two models.",
    )

    parser.add_argument(
        "--split",
        type=int,
        choices=range(5),
        help="Restrict comparison to a single split.",
    )

    args = parser.parse_args()

    if args.model and args.compare_models:
        parser.error("Use either --model or --compare-models, not both.")

    if not args.model and not args.compare_models:
        parser.error("Specify either --model or --compare-models.")

    if args.split is not None and args.compare_models:
        parser.error("--split cannot be used with --compare-models.")

    return args

def main():
    args = parse_args()
    base_dir = Path(SUBTABLES_DIR)

    if args.compare_models:
        model_a, model_b = args.compare_models
        files = list((base_dir / model_a).rglob("*.md"))
        files.extend(list((base_dir / model_b).rglob("*.md")))

        similarity = mean_pairwise_similarity(files)
        print(f"{model_a} vs {model_b}: {round(similarity, 4)}")
    else:
        model_dir = base_dir / args.model

        if args.split is not None:
            model_dir /= f"split_{args.split}"

        files = list(model_dir.rglob("*.md"))
        similarity = mean_pairwise_similarity(files)

        print(f"{args.model} pairwise similarity: {round(similarity, 4)}")

if __name__ == "__main__":
    main()