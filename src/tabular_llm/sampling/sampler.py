from abc import ABC, abstractmethod
import pandas as pd

class TableSampler[T](ABC):

    @abstractmethod
    def sample(self, query: T, row_count: int, column_count: int) -> pd.DataFrame:
        raise NotImplementedError()