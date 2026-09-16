import pandas as pd
import numpy as np
import json
from inference_pipeline.llm import LLMClient


class ColumnStatistics:
    def __init__(self, data: list[int | float]):
        if len(data) == 0:
            self.variance = None
            self.range = None
            self.change_rate = None
            self.cardinality = None
            self.major = None

        self.variance = np.std(data)
        self.range = np.max(data) - np.min(data)

        EQUALITY_THRESHOLD = 1e-7

        if len(data) < 2:
            self.change_rate = 0.5
        else:
            change_count = 0
            for previous, current in zip(data, data[1:]):
                if abs(previous - current) >= EQUALITY_THRESHOLD:
                    change_count += 1

            self.change_rate = change_count / (len(data) - 1)

        mode_occurrences = 1
        current_count = 1
        unique_count = 1

        data.sort()
        for previous, current in zip(data, data[1:]):
            if current - previous <= EQUALITY_THRESHOLD:
                current_count += 1
                if current_count > mode_occurrences:
                    mode_occurrences = current_count
            else:
                unique_count += 1
                current_count = 1
        
        self.cardinality = unique_count / len(data)
        self.major = mode_occurrences / len(data)

class TableAugmenter():
    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client

    def augment(self, table: pd.DataFrame, token_limit: int) -> str:
        # Iterate over table columns
        column_statistics = {}
        for column in table.columns:
            row_values = table[column].astype(float).tolist()
            statistics = ColumnStatistics(row_values)

            column_statistics[column] = {
                "variance": statistics.variance,
                "most_frequent_value_ratio": statistics.major,
                "range": statistics.range,
                "change_rate": statistics.change_rate,
                "cardinality": statistics.cardinality
            }

        augmented_info = json.dumps(column_statistics, indent=4, sort_keys=True)
        if self.llm_client.get_token_count(augmented_info) > token_limit:
            augmented_info = self.llm_client.truncate_text(augmented_info, token_limit)

        augmented_text = "augmentation info for the table:\n" + augmented_info
        return augmented_text
