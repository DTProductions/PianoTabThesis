import pandas as pd
import feature_extraction.helpers.constants as constants
from feature_extraction.helpers.conversion import generate_html_table, generate_markdown_table


def generate_html_split(source: str, output: str):
    '''Generates an HTML table from a given split csv'''
    csv = pd.read_csv(source, dtype=str).drop(columns=["piece"])
    generate_html_table(csv, output)


def generate_individual_htmls(source: str, output_root: str):
    '''Generates individual html tables for all records in a split csv
    and saves all to the **output_root** path.
    '''
    csv = pd.read_csv(source, dtype=str)
    for i in range(len(csv)):
        # iloc[[i]] used to ensure DataFrame is returned instead of Series
        single_record_df = csv.iloc[[i]]
        piece_name = single_record_df.iloc[0]["piece"]
        output_path = f"{output_root}/{piece_name}.html"

        generate_html_table(single_record_df.drop(columns=["piece"]), output_path)


def generate_markdown_split(source: str, output: str):
    '''Generates a plain markdown table from a given split csv'''
    csv = pd.read_csv(source, dtype=str).drop(columns=["piece"])
    generate_markdown_table(csv, output)


def generate_individual_markdowns(source: str, output_root: str):
    '''Generates individual markdown tables for each record in a split csv
    and saves all to the **output_root** path.
    '''
    csv = pd.read_csv(source, dtype=str)
    for i in range(len(csv)):
        # iloc[[i]] used to ensure DataFrame is returned instead of Series
        single_record_df = csv.iloc[[i]]
        piece_name = single_record_df.iloc[0]["piece"]
        output_path = f"{output_root}/{piece_name}.md"

        generate_markdown_table(single_record_df.drop(columns=["piece"]), output_path)


def main():
    print(f"HTML TABLE GENERATION")
    print("-"*100)
    print(f"Generating training split HTML table from {constants.EXPERIMENT_TRAIN_SPLIT_CSV}")
    generate_html_split(constants.EXPERIMENT_TRAIN_SPLIT_CSV, constants.TRAIN_SPLIT_HTML)
    print(f"Operation has succeeded! HTML table saved at {constants.TRAIN_SPLIT_HTML}")

    print(f"Generating test HTML tables from {constants.EXPERIMENT_TEST_SPLIT_CSV}")
    generate_individual_htmls(constants.EXPERIMENT_TEST_SPLIT_CSV, constants.TEST_SPLIT_HTML_PATH)
    print(f"Operation has succeeded! HTML tables saved at {constants.TEST_SPLIT_HTML_PATH}")

    
    print("")

    print(f"MARKDOWN TABLE GENERATION")
    print("-"*100)
    print(f"Generating training split Markdown table from {constants.EXPERIMENT_TRAIN_SPLIT_CSV}")
    generate_markdown_split(constants.EXPERIMENT_TRAIN_SPLIT_CSV, constants.TRAIN_SPLIT_MARKDOWN)
    print(f"Operation has succeeded! Markdown table saved at {constants.TRAIN_SPLIT_MARKDOWN}")

    print(f"Generating test split Markdown tables from {constants.EXPERIMENT_TEST_SPLIT_CSV}")
    generate_individual_markdowns(constants.EXPERIMENT_TEST_SPLIT_CSV, constants.TEST_SPLIT_MARKDOWN_PATH)
    print(f"Operation has succeeded! Markdown tables saved at {constants.TEST_SPLIT_MARKDOWN_PATH}")


if __name__ == "__main__":
    main()