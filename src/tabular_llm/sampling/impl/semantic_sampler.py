from tabular_llm.storage.vector_store import TableVectorStore
import pandas as pd
from tabular_llm.sampling.sampler import TableSampler

class SemanticSampler(TableSampler[str]):
    def __init__(self, vector_store: TableVectorStore):
        self.vector_store = vector_store

    def sample(self, query: str, row_count: int, column_count: int) -> pd.DataFrame:
        '''Emdedding sampling technique as proposed by Sui et al in TAP4LLM (10.18653/v1/2024.findings-emnlp.603)
        (https://github.com/microsoft/TableProvider/blob/main/table_provider/service/table_sampling_service.py)
        '''
        if row_count <= 0 or column_count <= 0:
            return pd.DataFrame()

        rows = self.vector_store.search_rows(query, row_count)

        # Column limit selected to match the default value provided in TAP4LLM's repo
        columns = self.vector_store.search_columns(query, column_count)

        filtered_rows = []
        for row in rows:
            filtered_row = {column: str(value) for column, value in row.items() if column in columns}
            filtered_rows.append(filtered_row)

        return pd.DataFrame(filtered_rows)