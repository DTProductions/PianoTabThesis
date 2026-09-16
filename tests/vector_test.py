from inference_pipeline.vectors import QdrantTableVectorStore, SentenceTransformersEncoder
import pandas as pd
import pytest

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