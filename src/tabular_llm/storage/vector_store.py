import pandas as pd
from abc import ABC, abstractmethod

class TableVectorStore(ABC):
    @abstractmethod
    def load_table(self, table_data: pd.DataFrame):
        raise NotImplementedError()

    @abstractmethod
    def search_columns(self, query: str, limit: int) -> list[str]:
        '''Fetch all columns that best match the query.

        Args:
            query: The textual query.
            limit: Maximum number of returned results.

        Returns:
            The best matches for the query, ranked in descending order of relevance.'''
        raise NotImplementedError()

    @abstractmethod
    def search_rows(self, query: str, limit: int) -> list[dict]:
        raise NotImplementedError()
