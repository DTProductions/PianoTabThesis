import pandas as pd
from tabular_llm.prompt_serialization.prompt_builder import PromptBuilder
from tabular_llm.sampling.sampler import TableSampler
from tabular_llm.augmentation.augmenter import TableAugmenter
from tabular_llm.prompt_serialization.utils.md_serialization import table_to_markdown
from llm_engine.client.llm_client import LLMClient

class TAP4LLMPromptBuilder(PromptBuilder):
    def __init__(self,
                 sampler: TableSampler[str],
                 augmenter: TableAugmenter,
                 llm_client: LLMClient,
                 prompt_token_limit: int,
                 augmentation_token_limit: int):
        
        self.sampler = sampler
        self.augmenter = augmenter
        self.llm_client = llm_client
        self.prompt_token_limit = prompt_token_limit
        self.augmentation_token_limit = augmentation_token_limit

    @staticmethod
    def _generate_query(record: pd.DataFrame) -> str:
        table_str = table_to_markdown(record)
        return (
            f"Estimate the difficulty of a piano piece that has the following attributes:\n"
            f"{table_str}\n"
            f"Return exactly one real number between 0 and 10, inclusive.\n"
            f"The number may contain a decimal point.\n"
            f"Return nothing except the number.\n"
        )

    @staticmethod
    def _generate_prompt(table: str, augmentation_text: str, query: str) -> str:
        return "\n".join([table, augmentation_text, query])

    def _fit_table_to_prompt(self, table: pd.DataFrame, token_limit: int) -> pd.DataFrame:
        columns = table.columns.astype(str).tolist()

        estimated_token_count = 0
        estimated_token_count += self.llm_client.get_token_count("".join(columns))

        rows = table.astype(str).to_dict(orient="records")

        rows = table.astype(str).values.tolist()
        selected_rows = []
        for row in rows:
            filtered_row = {column: str(value) for column, value in row.items() if column in columns}
            formatted_text = "|".join(filtered_row.values())

            estimated_token_count += self.llm_client.get_token_count(formatted_text)
            if estimated_token_count > token_limit:
                break
            else:
                selected_rows.append(filtered_row)

        return pd.DataFrame(selected_rows)

    def build_prompt(self, record: pd.DataFrame):

        augmentation_text = self.augmenter.augment()
        augmentation_text = self.llm_client.truncate_text(augmentation_text, self.augmentation_token_limit)

        augmentation_token_count = self.llm_client.get_token_count(augmentation_text)

        # Used to approximate a 4:6 token ratio between sample and augmentation, respectively
        sample_token_limit = int((augmentation_token_count * 4) / 6)

        query = self._generate_query(record)

        # Column limit selected to match the default value provided in TAP4LLM's repo
        sampled_table = self.sampler.sample(query, 25, 10)
        sampled_table = self._fit_table_to_prompt(sampled_table, sample_token_limit)

        markdown_table = table_to_markdown(sampled_table)

        prompt_text = "\n".join([markdown_table, augmentation_text, query])
        prompt_text = self.llm_client.truncate_text(prompt_text, self.prompt_token_limit)

        prompt_parts = {
            "query": query,
            "sampled_table": markdown_table,
            "augmentation": augmentation_text
        }

        return (prompt_text, prompt_parts)