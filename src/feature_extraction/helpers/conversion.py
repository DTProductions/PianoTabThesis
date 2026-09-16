import pandas as pd


def generate_html_table(source: pd.DataFrame, destination: str):
    '''Converts a pandas dataframe into a plain html table'''
    html = source.to_html(index=False, border=0, classes=None)
    html = html.replace(' style="text-align: right;"', "")
    html = html.replace(' class="dataframe"', "")
    with open(destination, "w", encoding="utf-8") as html_file:
        html_file.write(html)


def generate_markdown_table(source: pd.DataFrame, destination: str):
    '''Converts a pandas dataframe to a markdown table'''
    headers = source.columns.tolist()
    rows = source.values.tolist()

    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")

    for row in rows:
        lines.append("| " + " | ".join(map(str,row)) + " |")

    markdown = "\n".join(lines)
    with open(destination, "w", encoding="utf-8") as markdown_file:
        markdown_file.write(markdown)
