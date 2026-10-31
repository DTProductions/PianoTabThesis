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