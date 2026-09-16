from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, Distance, VectorParams
from inference_pipeline.llm import LLMClient
from inference_pipeline.vectors import TableVectorStore
import pandas as pd

class TableSampler:
    def __init__(self, llm_client: LLMClient, vector_store: TableVectorStore):
        #self.encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.llm_client = llm_client
        self.vector_store = vector_store
        #self.row_collection = row_collection
        #self.column_collection = column_collection
        # Each row will become an embedding, divided by | (no column names in them whatsoever)
        # E.g. 2.4|47.8|12|15
        # Check line 237

    def sample(self, query: str, token_limit: int) -> pd.DataFrame:
        '''Emdedding sampling technique as proposed by Sui et al in TAP4LLM (10.18653/v1/2024.findings-emnlp.603)
        (https://github.com/microsoft/TableProvider/blob/main/table_provider/service/table_sampling_service.py)
        '''
        if not query:
            print("Empty query!")
            return

        rows = self.vector_store.search_rows(query, 25)

        # Column limit selected to match the default value provided in TAP4LLM's repo
        columns = self.vector_store.search_columns(query, 10)

        # This is only an approximation, given that the actual
        # token count will depend on the serialization type being
        # used at the end of the pipeline.
        estimated_token_count = 0
        estimated_token_count += self.llm_client.get_token_count("".join(columns))

        selected_rows = []
        for row in rows:
            filtered_row = {column: str(value) for column, value in row.items() if column in columns}
            formatted_text = "|".join(filtered_row.values())

            estimated_token_count += self.llm_client.get_token_count(formatted_text)
            if estimated_token_count > token_limit:
                break
            else:
                selected_rows.append(filtered_row)

        df = pd.DataFrame(selected_rows)
        return df

        # Do not count non selected columns in embeddings
        # Change Vector store to store column name as metadata and return it alongside the row
        # Better yet, add a column filtering to the searh_rows call, whereby if the caller
        # specifies a list of columns, the rows will return only with those columns

        # Serialização: https://github.com/microsoft/TableProvider/blob/main/table_meets_llm/utils/structured_data_linearize.py