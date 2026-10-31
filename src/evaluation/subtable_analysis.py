from pathlib import Path
import argparse
from feature_extraction.helpers.constants import SUBTABLES_DIR
from itertools import combinations
from evaluation.subtable_evaluator import MarkdownTable

def individual_llm_analysis() -> None:
    '''Verifies whether subtables are identical or share the same rows within each LLM and split.'''

    for split in range(5):
        print(f"Split {split}")

        for llm in ["gemma2", "mistral", "qwen3"]:
            tables_dir = Path(SUBTABLES_DIR) / f"{llm}/split_{split}"
            joined_tables = [(file, MarkdownTable.from_file(file)) for file in tables_dir.rglob("*.md")]

            for (file_a, table_a), (file_b, table_b) in combinations(joined_tables, 2):
                if table_a.is_identical(table_b):
                    print(f"{llm} Table {file_a.stem} = {llm} Table {file_b.stem}")
                elif table_a.same_rows(table_b):
                    print(f"{llm} Table {file_a.stem} (Same Rows As) {llm} Table {file_b.stem}")
                else:
                    print(f"{llm} Table {file_a.stem} != {llm} Table {file_b.stem}")
        print("")

def compare_llms() -> None:
    '''Compares subtables across pairs of LLMs for each split, checking for identical content,
    shared rows, and subset relationships.'''

    llms = ["gemma2", "mistral", "qwen3"]

    for llm_a, llm_b in combinations(llms, 2):
        print(f"Comparing {llm_a} with {llm_b}")

        for split in range(5):
            dir_a = Path(SUBTABLES_DIR) / f"{llm_a}/split_{split}"
            dir_b = Path(SUBTABLES_DIR) / f"{llm_b}/split_{split}"

            tables_a = [(file, MarkdownTable.from_file(file)) for file in dir_a.rglob("*.md")]
            tables_b = [(file, MarkdownTable.from_file(file)) for file in dir_b.rglob("*.md")]

            print(f"Split {split}")
            for file_a, table_a in tables_a:
                for file_b, table_b in tables_b:
                    if table_a.is_identical(table_b):
                        print(f"{llm_a} Table {file_a.stem} = {llm_b} Table {file_b.stem}")

                    elif table_a.same_rows(table_b):
                        print(f"{llm_a} Table {file_a.stem} (Same Rows As) {llm_b} Table {file_b.stem}")

                    elif table_a.strict_subset_of(table_b):
                        print(f"{llm_a} Table {file_a.stem} is subset of {llm_b} Table {file_b.stem}")

                    elif table_b.strict_subset_of(table_a):
                        print(f"{llm_b} Table {file_b.stem} is subset of {llm_a} Table {file_a.stem}")

                    else:
                        print(f"No relationship found between {llm_a} Table {file_a.stem} and {llm_b} Table {file_b.stem}")
            print("")

def analyze_columns() -> None:
    '''Verifies whether all subtables share the same columns.'''

    all_subtables = Path(SUBTABLES_DIR).rglob("*.md")
    tables = [MarkdownTable.from_file(file) for file in all_subtables]

    for table in tables:
        if table.header != tables[0].header:
            print("Not all columns are the same.")
            return
        
    print("All columns are the same.")

def find_common_rowset() -> None:
    '''Finds the rows shared by all subtables.'''

    all_subtables = Path(SUBTABLES_DIR).rglob("*.md")
    tables = [MarkdownTable.from_file(file).row_set for file in all_subtables]

    rows = tables[0]
    for table in tables[1:]:
        rows = rows.intersection(table)

    if len(rows) == 0:
        print("No shared rowset")
    else:
        print(f"{len(rows)} Rows present in all subtables:")
        for row in sorted(list(rows)):
            print(row)
            print("")

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "command",
        choices=["common_rows", "columns", "compare_llms", "individual_splits"]
    )

    return parser.parse_args()

def main():
    args = parse_args()

    if args.command == "common_rows":
        find_common_rowset()
    elif args.command == "columns":
        analyze_columns()
    elif args.command == "compare_llms":
        compare_llms()
    elif args.command == "individual_splits":
        individual_llm_analysis()

if __name__ == "__main__":
    main()