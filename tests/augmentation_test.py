from inference_pipeline.llm import TransformersLLMClient
import pandas as pd
from inference_pipeline.augmentation import TableAugmenter
import pytest
import json
from inference_pipeline.augmentation import ColumnStatistics

class TestColumnStatistics:
    def test_column_statistics_with_distinct_int_inputs(self):
        data = [1, 2, 3]
        statistics = ColumnStatistics(data)

        assert statistics.variance == pytest.approx(0.81649658092773)
        assert statistics.cardinality == pytest.approx(1)
        assert statistics.range == pytest.approx(2)
        assert statistics.major == pytest.approx(0.33333333333)
        assert statistics.change_rate == pytest.approx(1)

    def test_column_statistics_with_distinct_float_inputs(self):
        data = [0.45, 48.9, 150.8, 1800.1]
        statistics = ColumnStatistics(data)

        assert statistics.variance == pytest.approx(752.53605343448)
        assert statistics.cardinality == pytest.approx(1)
        assert statistics.range == pytest.approx(1799.65)
        assert statistics.major == pytest.approx(0.25)
        assert statistics.change_rate == pytest.approx(1)

    def test_column_statistics_with_equal_int_inputs(self):
        data = [1, 1, 1, 1, 1]
        statistics = ColumnStatistics(data)

        assert statistics.variance == pytest.approx(0)
        assert statistics.cardinality == pytest.approx(0.2)
        assert statistics.range == pytest.approx(0)
        assert statistics.major == pytest.approx(1)
        assert statistics.change_rate == pytest.approx(0)

    def test_column_statistics_with_equal_float_inputs(self):
        data = [12.55, 12.55, 12.55, 12.55, 12.55]
        statistics = ColumnStatistics(data)

        assert statistics.variance == pytest.approx(0)
        assert statistics.cardinality == pytest.approx(0.2)
        assert statistics.range == pytest.approx(0)
        assert statistics.major == pytest.approx(1)
        assert statistics.change_rate == pytest.approx(0)

class TestTableAugmenter:
    @pytest.mark.parametrize("model", ["google/gemma-2-2b-it", "Qwen/Qwen3-4B-Instruct-2507", "mistralai/Mistral-7B-Instruct-v0.2"])
    def test_prefix_text(self, model: str):
        llm_client = TransformersLLMClient(model_id=model)
        augmenter = TableAugmenter(llm_client)

        data = [
            [1, 2, 3, 4, 5],
            [6, 7, 8, 9, 10],
            [11, 12, 13, 14, 15],
            [16, 17, 18, 19, 20],
            [21, 22, 23, 24, 25],
        ]

        df = pd.DataFrame(data)

        assert augmenter.augment(df, 8000).startswith("augmentation info for the table:\n")

    @pytest.mark.parametrize("model", ["google/gemma-2-2b-it", "Qwen/Qwen3-4B-Instruct-2507", "mistralai/Mistral-7B-Instruct-v0.2"])
    def test_statistics_serialization(self, model: str):
        llm_client = TransformersLLMClient(model_id=model)
        augmenter = TableAugmenter(llm_client)

        data = [
            [1, 2, 3, 4, 5],
            [6, 7, 8, 9, 10],
            [11, 12, 13, 14, 15],
            [16, 17, 18, 19, 20],
            [21, 22, 23, 24, 25],
        ]

        df = pd.DataFrame(
            data,
            columns=["feature_a", "feature_b", "feature_c", "feature_d", "feature_e"]
        )

        augmentation = augmenter.augment(df, 8000)

        json_part = augmentation.removeprefix("augmentation info for the table:\n")
        parsed_json = json.loads(json_part)

        for column in df.columns:
            assert column in parsed_json

            comparison_data = df[column].tolist()
            statistics = ColumnStatistics(comparison_data)

            assert parsed_json[column]["variance"] == pytest.approx(statistics.variance)
            assert parsed_json[column]["most_frequent_value_ratio"] == pytest.approx(statistics.major)
            assert parsed_json[column]["range"] == pytest.approx(statistics.range)
            assert parsed_json[column]["change_rate"] == pytest.approx(statistics.change_rate)
            assert parsed_json[column]["cardinality"] == pytest.approx(statistics.cardinality)