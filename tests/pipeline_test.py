from inference_pipeline.vectors import QdrantTableVectorStore, SentenceTransformersEncoder
from inference_pipeline.llm import TransformersLLMClient
import pandas as pd
from inference_pipeline.augmentation import TableAugmenter
import pytest
import json
from inference_pipeline.augmentation import ColumnStatistics

#def sampling_returns_different_tables_given_completelly_different_queries():
#sampling_returns_same_table_given_same_query

#sampling_returns_different_tables_given_completelly_different_queries("google/gemma-2-2b-it", "C:/Users/Diogo/Documents/FeatureExtractor/dataset/splits/experiment_train.csv")
#sampling_returns_same_table_given_same_query("google/gemma-2-2b-it", "C:/Users/Diogo/Documents/FeatureExtractor/dataset/splits/experiment_train.csv")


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
    def test_prefix_text(self):
        llm_client = TransformersLLMClient("google/gemma-2-2b-it")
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

    def test_statistics_serialization(self):
        llm_client = TransformersLLMClient("google/gemma-2-2b-it")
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

class TestSentenceTransformersEncoder:
    def test_encode(self):
        encoder = SentenceTransformersEncoder()

        result = encoder.encode(["hello", "world"])

        assert len(result) == 2
        assert len(result[0]) == encoder.get_dimension()
        assert len(result[1]) == encoder.get_dimension()

    def test_get_dimension(self):
        encoder = SentenceTransformersEncoder()
        assert encoder.get_dimension() == 384

class TestQdrantTableVectorStore():
    def test_load_table_with_numbers(self):
        encoder = SentenceTransformersEncoder()
        vector_store = QdrantTableVectorStore(encoder=encoder)

        seed_data = pd.DataFrame({
            "pitch_range": [12, 18, 25, 31, 14],
            "bpm": [80, 100, 120, 140, 90],
            "average_pitch": [60, 64, 67, 72, 58],
            "duration": [120, 180, 240, 300, 150],
            "difficulty": [2.1, 4.5, 6.3, 8.7, 3.2],
        })

        vector_store.load_table(seed_data)

        fetched_rows = vector_store.search_rows("random query", 50)

        assert len(fetched_rows) == 5

        for row in fetched_rows:
            assert len(row) == 5

            assert "pitch_range" in row
            assert "bpm" in row
            assert "average_pitch" in row
            assert "duration" in row
            assert "difficulty" in row

            # Verify whether row exists on the seed data's dataframe.
            assert (seed_data[list(row)] == pd.Series(row)).all(axis=1).any()
        
        fetched_columns = vector_store.search_columns("random query", 50)

        assert len(fetched_columns) == 5

        assert "pitch_range" in fetched_columns
        assert "bpm" in fetched_columns
        assert "average_pitch" in fetched_columns
        assert "duration" in fetched_columns
        assert "difficulty" in fetched_columns

    def test_search_rows_with_different_limits(self):
        encoder = SentenceTransformersEncoder()
        vector_store = QdrantTableVectorStore(encoder=encoder)

        seed_data = pd.DataFrame({
            "pitch_range": [12, 18, 25, 31, 14],
            "bpm": [80, 100, 120, 140, 90],
            "average_pitch": [60, 64, 67, 72, 58],
            "duration": [120, 180, 240, 300, 150],
            "difficulty": [2.1, 4.5, 6.3, 8.7, 3.2],
            "deviation": [52.1, 94.5, 16.3, 888.7, 43.2],
        })

        vector_store.load_table(seed_data)
        for i in range(1, 6):
            fetched_rows = vector_store.search_rows("random query", i)
            assert len(fetched_rows) == i

        fetched_rows = vector_store.search_rows("random query", 50)
        assert len(fetched_rows) == 5
        
    def test_search_rows_with_different_queries(self):
        encoder = SentenceTransformersEncoder()
        vector_store = QdrantTableVectorStore(encoder=encoder)

        seed_data = pd.DataFrame({
            "pitch_range": [12, 18, 25, 31, 14],
            "bpm": [80, 100, 120, 140, 90],
            "average_pitch": [60, 64, 67, 72, 58],
            "duration": [120, 180, 240, 300, 150],
            "difficulty": [2.1, 4.5, 6.3, 8.7, 3.2],
            "deviation": [52.1, 94.5, 16.3, 888.7, 43.2],
        })

        vector_store.load_table(seed_data)

        queries = [
            "What is machine learning?",
            "What is the capital of Japan?",
            "How can I bake a chocolate cake?",
            "Why do cats purr?",
            "What causes earthquakes?",
            "Explain how TCP works",
        ]

        results = [vector_store.search_rows(query, 2) for query in queries]
        for i, result in enumerate(results):
            for previous_result in results[:i]:
                assert result != previous_result

    def test_search_rows_with_equal_queries(self):
        encoder = SentenceTransformersEncoder()
        vector_store = QdrantTableVectorStore(encoder=encoder)
        
        seed_data = pd.DataFrame({
            "pitch_range": [12, 18, 25, 31, 14],
            "bpm": [80, 100, 120, 140, 90],
            "average_pitch": [60, 64, 67, 72, 58],
            "duration": [120, 180, 240, 300, 150],
            "difficulty": [2.1, 4.5, 6.3, 8.7, 3.2],
            "deviation": [52.1, 94.5, 16.3, 888.7, 43.2],
        })
        
        vector_store.load_table(seed_data)
        query  = "What is machine learning?"

        first_result = vector_store.search_rows(query, 2)
        for _ in range(10):
            assert vector_store.search_rows(query, 2) == first_result                      

    def test_search_columns_with_different_limits(self):
        encoder = SentenceTransformersEncoder()
        vector_store = QdrantTableVectorStore(encoder=encoder)

        seed_data = pd.DataFrame({
            "pitch_range": [12, 18, 25, 31, 14],
            "bpm": [80, 100, 120, 140, 90],
            "average_pitch": [60, 64, 67, 72, 58],
            "duration": [120, 180, 240, 300, 150],
            "difficulty": [2.1, 4.5, 6.3, 8.7, 3.2],
            "deviation": [52.1, 94.5, 16.3, 888.7, 43.2],
        })

        vector_store.load_table(seed_data)
        for i in range(1, 7):
            fetched_columns = vector_store.search_columns("random query", i)
            assert len(fetched_columns) == i

        fetched_columns = vector_store.search_columns("random query", 50)
        assert len(fetched_columns) == 6


    def test_search_columns_with_different_queries(self):
        encoder = SentenceTransformersEncoder()
        vector_store = QdrantTableVectorStore(encoder=encoder)

        seed_data = pd.DataFrame({
            "pitch_range": [12, 18, 25, 31, 14],
            "bpm": [80, 100, 120, 140, 90],
            "average_pitch": [60, 64, 67, 72, 58],
            "duration": [120, 180, 240, 300, 150],
            "difficulty": [2.1, 4.5, 6.3, 8.7, 3.2],
            "deviation": [52.1, 94.5, 16.3, 888.7, 43.2],
        })

        vector_store.load_table(seed_data)

        queries = [
            "What is machine learning?",
            "What is the capital of Japan?",
            "How can I bake a chocolate cake?",
            "Why do cats purr?",
            "What causes earthquakes?",
            "Explain how TCP works",
        ]
        results = [vector_store.search_columns(query, 2) for query in queries]
        for i, result in enumerate(results):
            for previous_result in results[:i]:
                assert result != previous_result

    def test_search_columns_with_equal_queries(self):
        encoder = SentenceTransformersEncoder()
        vector_store = QdrantTableVectorStore(encoder=encoder)
        
        seed_data = pd.DataFrame({
            "pitch_range": [12, 18, 25, 31, 14],
            "bpm": [80, 100, 120, 140, 90],
            "average_pitch": [60, 64, 67, 72, 58],
            "duration": [120, 180, 240, 300, 150],
            "difficulty": [2.1, 4.5, 6.3, 8.7, 3.2],
            "deviation": [52.1, 94.5, 16.3, 888.7, 43.2],
        })
        
        vector_store.load_table(seed_data)
        query  = "What is machine learning?"

        first_result = vector_store.search_columns(query, 2)
        for _ in range(10):
            assert vector_store.search_columns(query, 2) == first_result

    def test_search_rows_relevance_ordering(self):
        encoder = SentenceTransformersEncoder()
        vector_store = QdrantTableVectorStore(encoder=encoder)
        
        seed_data = pd.DataFrame({
            "topic": [
                "astronomy and space exploration",
                "Italian cooking and pasta recipes",
                "wildlife and tropical rainforests",
                "computer networking and internet protocols",
                "classical music and piano performance",
            ]
        })

        vector_store.load_table(seed_data)

        fetched_rows = vector_store.search_rows("How do routers send packets over the internet?", 5)
        assert fetched_rows[0]["topic"] == "computer networking and internet protocols"

        fetched_rows = vector_store.search_rows("What ingredients are traditionally used in pasta dishes?", 5)
        assert fetched_rows[0]["topic"] == "Italian cooking and pasta recipes"

        fetched_rows = vector_store.search_rows("How do telescopes allow us to study distant galaxies?", 5)
        assert fetched_rows[0]["topic"] == "astronomy and space exploration"

        fetched_rows = vector_store.search_rows("What animals live in tropical rainforests?", 5)
        assert fetched_rows[0]["topic"] == "wildlife and tropical rainforests"

        fetched_rows = vector_store.search_rows("How should a pianist interpret a classical sonata?", 5)
        assert fetched_rows[0]["topic"] == "classical music and piano performance"

    def test_search_columns_relevance_ordering(self):
        encoder = SentenceTransformersEncoder()
        vector_store = QdrantTableVectorStore(encoder=encoder)

        seed_data = pd.DataFrame({
            "astronomy": [
                "planets stars galaxies telescopes"
            ],
            "cooking": [
                "pasta tomato sauce parmesan",
            ],
            "animals": [
                "dogs cats pets domesticated animals",
            ],
            "networking": [
                "TCP IP routers packets internet",
            ],
            "music": [
                "guitar chords melody harmony",
            ],
        })

        vector_store.load_table(seed_data)

        fetched_columns = vector_store.search_columns("How does TCP send packets over the internet?", 5)
        assert fetched_columns[0] == "networking"

        fetched_columns = vector_store.search_columns("What ingredients are used to make chocolate cake?", 5)
        assert fetched_columns[0] == "cooking"

        fetched_columns = vector_store.search_columns("What animals live in tropical rainforests?", 5)
        assert fetched_columns[0] == "animals"

        fetched_columns = vector_store.search_columns("How do telescopes study distant galaxies?", 5)
        assert fetched_columns[0] == "astronomy"

        fetched_columns = vector_store.search_columns("How should a pianist perform a classical sonata?", 5)
        assert fetched_columns[0] == "music"

class TestTransformersLLMClient:
    @pytest.mark.parametrize("model", ["google/gemma-2-2b-it"])
    def test_prefix_prompt_matches_normal_prompt(self, model: str):
        llm_client = TransformersLLMClient(model_id=model)

        prefix = "Here is a table containing piano difficulty information:\n..."

        prompts = [
            prefix + "\nWhat is the difficulty of piece A?",
            prefix + "\nWhat is the difficulty of piece B?",
            prefix + "\nWhat is the difficulty of piece C?",
        ]

        llm_client.cache_prefix(prompts)

        for prompt in prompts:
            assert llm_client.prefix_prompt(prompt) == llm_client.prompt(prompt)

    @pytest.mark.parametrize("model", ["google/gemma-2-2b-it"])
    def test_cache_prefix_multiple_calls(self, model: str):
        llm_client = TransformersLLMClient(model_id=model)

        prefix = "Here is a table containing piano difficulty information:\n..."

        prompts = [
            prefix + "\nWhat is the difficulty of piece A?",
            prefix + "\nWhat is the difficulty of piece B?",
            prefix + "\nWhat is the difficulty of piece C?",
        ]

        llm_client.cache_prefix(prompts)

        new_prefix = "This is a piano difficulty prediction task."

        new_prompts = [
            new_prefix + "\nPredict piece A.",
            new_prefix + "\nPredict piece B.",
            new_prefix + "\nPredict piece C.",
        ]

        llm_client.cache_prefix(new_prompts)

        for new_prompt in new_prompts:
            assert llm_client.prefix_prompt(new_prompt) == llm_client.prompt(new_prompt)

    @pytest.mark.parametrize("model", ["google/gemma-2-2b-it"])
    def test_cache_prefix_multiple_calls_with_inference_in_between(self, model: str):
        llm_client = TransformersLLMClient(model_id=model)
        
        prefix = "Here is a table containing piano difficulty information:\n..."

        prompts = [
            prefix + "\nWhat is the difficulty of piece A?",
            prefix + "\nWhat is the difficulty of piece B?",
            prefix + "\nWhat is the difficulty of piece C?",
        ]

        llm_client.cache_prefix(prompts)

        for prompt in prompts:
            assert llm_client.prefix_prompt(prompt) == llm_client.prompt(prompt)

        new_prefix = "This is a piano difficulty prediction task."

        new_prompts = [
            new_prefix + "\nPredict piece A.",
            new_prefix + "\nPredict piece B.",
            new_prefix + "\nPredict piece C.",
        ]

        llm_client.cache_prefix(new_prompts)

        for new_prompt in new_prompts:
            assert llm_client.prefix_prompt(new_prompt) == llm_client.prompt(new_prompt)


    @pytest.mark.parametrize("model", ["google/gemma-2-2b-it"])
    def test_truncate_text_with_text_above_limit(self, model: str):
        llm_client = TransformersLLMClient(model_id=model)

        text = "Hello, world! This is a longer text."
        truncated_text = llm_client.truncate_text(text, 1)

        assert text != truncated_text
        assert len(text) > len(truncated_text)

    @pytest.mark.parametrize("model", ["google/gemma-2-2b-it"])
    def test_truncate_text_with_text_below_limit(self, model: str):
        llm_client = TransformersLLMClient(model_id=model)
        assert llm_client.truncate_text("Hello, world!", 500) == "Hello, world!"