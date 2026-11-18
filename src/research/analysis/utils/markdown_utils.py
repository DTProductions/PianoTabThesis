import pandas as pd
from io import StringIO

def table_header(markdown_table: str) -> str:
    '''Returns the header row of a Markdown table.

    Args:
        markdown_table: The Markdown table in a string.

    Returns:
        The table header.
    '''
    return markdown_table.splitlines()[0]

def extract_row_set(markdown_table: str) -> frozenset[str]:
    '''Return the rows of a Markdown table as a frozenset.

    Args:
        markdown_table: The Markdown table in a string.

    Returns:
        A frozenset of all rows.
    '''
    # Remove header and separator
    lines = markdown_table.splitlines()
    rows = lines[2:]
    return frozenset(rows)

def load_difficulties(markdown_file: str) -> list[int]:
    '''Extracts all the difficulties from a markdown table'''
    table = pd.read_table(StringIO(markdown_file), sep="|", header=0, skipinitialspace=True)
    table = table.dropna(axis=1, how='all').iloc[1:]
    table.columns = table.columns.str.strip()
    return table["difficulty"].astype(int).tolist()
