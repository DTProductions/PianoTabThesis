from pathlib import Path
from research.analysis.utils.markdown_utils import table_header, extract_row_set
from itertools import combinations
import numpy as np

def jaccard_similarity(a: set | frozenset, b: set | frozenset) -> float:
    '''Calculate the Jaccard similarity between two sets.

    Args:
        a: The first set of elements.
        b: The second set of elements.

    Returns:
        The ratio of the intersection size to the union size, ranging from
        0.0 (no common elements) to 1.0 (identical sets). Returns 1.0 if
        both sets are empty.
    '''
    # If both sets are null, they're equal.
    if len(a) == 0 and len(b) == 0:
        return 1
    
    return len(a.intersection(b)) / len(a.union(b))

def mean_pairwise_similarity(sets: list[frozenset[str]]) -> float | None:
    '''Calculate the jaccard similarity across all unique pairs amongst **sets**.
    
    Args:
        sets: The sets used in the evaluation.

    Returns:
        The mean pairwise similarity if there are at least 2 tables in **files**, None otherwise.
    '''

    similarities = []

    for a, b in combinations(sets, 2):
        similarity = jaccard_similarity(a, b)
        similarities.append(similarity)

    if not similarities:
        return None

    return np.mean(similarities)

class MarkdownTable:
    def __init__(self, table: str):
        self.content = table.replace("\r\n", "\n")
        self.row_set = extract_row_set(self.content)
        self.header = table_header(self.content)

    @classmethod
    def from_file(cls, file: Path) -> "MarkdownTable":
        table_content = file.read_text(encoding="utf-8")
        return cls(table_content)

    def is_identical(self, table: "MarkdownTable") -> bool:
        return self.content == table.content

    def same_rows(self, table: "MarkdownTable") -> bool:
        return self.row_set == table.row_set

    def strict_subset_of(self, table: "MarkdownTable") -> bool:
        return self.row_set < table.row_set
