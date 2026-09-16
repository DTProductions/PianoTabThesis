from inference_pipeline.vectors import QdrantTableVectorStore, SentenceTransformersEncoder
from inference_pipeline.llm import TransformersLLMClient
import pandas as pd
import pytest
from inference_pipeline.sampling import TableSampler
from inference_pipeline.serialization import table_to_markdown

class TestTableSampler:

    @pytest.mark.parametrize("model", ["google/gemma-2-2b-it", "Qwen/Qwen3-4B-Instruct-2507", "mistralai/Mistral-7B-Instruct-v0.2"])
    def test_sampler_returns_different_tables_with_different_queries(self, model: str):
        llm_client = TransformersLLMClient(model, False)
        encoder = SentenceTransformersEncoder()
        vector_store = QdrantTableVectorStore(encoder)
        sampler = TableSampler(llm_client, vector_store)

        seed_data = pd.DataFrame({
            "Brazilian capital": [
                "Which city is Brazil's capital?",
                "Chocolate cake uses flour and cocoa.",
                "Cats purr when they are content.",
                "Earthquakes are caused by tectonic movement.",
                "TCP provides reliable data transmission.",
                "Harmony combines different musical notes.",
            ],
            "Chocolate cake baking": [
                "Where is Brazil's capital?",
                "Baking chocolate cake requires an oven.",
                "Purring is a common cat behavior.",
                "Tectonic plates can cause earthquakes.",
                "TCP establishes connections between devices.",
                "Musical harmony creates pleasing combinations of notes.",
            ],
            "Cat purring": [
                "What city is Brazil's capital?",
                "Chocolate cake is made with cocoa.",
                "Cats produce a soft purring sound.",
                "Earthquakes result from movements in the Earth's crust.",
                "TCP controls the delivery of network data.",
                "Chords are an important part of musical harmony.",
            ],
            "Earthquake causes": [
                "Which city serves as Brazil's capital?",
                "Baking chocolate cake involves mixing ingredients.",
                "A cat's purr can indicate relaxation.",
                "Fault movements can trigger earthquakes.",
                "TCP retransmits lost network packets.",
                "Consonant notes can create harmonic sounds.",
            ],
            "TCP protocol": [
                "Where is the Brazilian capital?",
                "Chocolate cake needs time to bake.",
                "Cats often purr when they feel comfortable.",
                "Seismic activity can result from shifting plates.",
                "TCP manages reliable communication over networks.",
                "Harmony occurs when musical notes sound together.",
            ],
            "Musical harmony": [
                "What is Brazil's capital city?",
                "Chocolate cake baking follows a recipe.",
                "Purring is a characteristic sound of cats.",
                "Earthquakes occur when geological stress is released.",
                "TCP is a fundamental Internet protocol.",
                "Musical chords contribute to harmonic balance.",
            ],
        })
        vector_store.load_table(seed_data)

        queries = [
            "What is the capital of Brazil?",
            "How can I bake a chocolate cake?",
            "Why do cats purr?",
            "What causes earthquakes?",
            "Explain how TCP works",
            "What makes music sound harmonious?",
        ]

        results = [table_to_markdown(sampler.sample(query, 10000)) for query in queries]

        unique_results = set(results)

        assert len(unique_results) == len(queries)

    @pytest.mark.parametrize("model", ["google/gemma-2-2b-it", "Qwen/Qwen3-4B-Instruct-2507", "mistralai/Mistral-7B-Instruct-v0.2"])
    def test_sampler_returns_same_table_given_same_query(self, model: str):
        llm_client = TransformersLLMClient(model, False)
        encoder = SentenceTransformersEncoder()
        vector_store = QdrantTableVectorStore(encoder)
        sampler = TableSampler(llm_client, vector_store)

        seed_data = pd.DataFrame({
            "pitch_range": [12, 18, 25, 31, 14],
            "bpm": [80, 100, 120, 140, 90],
            "average_pitch": [60, 64, 67, 72, 58],
            "duration": [120, 180, 240, 300, 150],
            "difficulty": [2.1, 4.5, 6.3, 8.7, 3.2],
            "deviation": [52.1, 94.5, 16.3, 888.7, 43.2],
        })
        vector_store.load_table(seed_data)

        query = "How hard are Chopin's nocturnes?"

        unique_results = set()
        for _ in range(40):
            unique_results.add(table_to_markdown(sampler.sample(query, 10000)))

        assert len(unique_results) == 1

    @pytest.mark.parametrize("model", ["google/gemma-2-2b-it", "Qwen/Qwen3-4B-Instruct-2507", "mistralai/Mistral-7B-Instruct-v0.2"])
    def test_sampler_truncates_table(self, model: str):
        llm_client = TransformersLLMClient(model, False)
        encoder = SentenceTransformersEncoder()
        vector_store = QdrantTableVectorStore(encoder)
        sampler = TableSampler(llm_client, vector_store)

        seed_data = pd.DataFrame({
            "Brazilian capital": [
                "Which city is Brazil's capital?",
                "Chocolate cake uses flour and cocoa.",
                "Cats purr when they are content.",
                "Earthquakes are caused by tectonic movement.",
                "TCP provides reliable data transmission.",
                "Harmony combines different musical notes.",
            ],
            "Chocolate cake baking": [
                "Where is Brazil's capital?",
                "Baking chocolate cake requires an oven.",
                "Purring is a common cat behavior.",
                "Tectonic plates can cause earthquakes.",
                "TCP establishes connections between devices.",
                "Musical harmony creates pleasing combinations of notes.",
            ],
            "Cat purring": [
                "What city is Brazil's capital?",
                "Chocolate cake is made with cocoa.",
                "Cats produce a soft purring sound.",
                "Earthquakes result from movements in the Earth's crust.",
                "TCP controls the delivery of network data.",
                "Chords are an important part of musical harmony.",
            ],
            "Earthquake causes": [
                "Which city serves as Brazil's capital?",
                "Baking chocolate cake involves mixing ingredients.",
                "A cat's purr can indicate relaxation.",
                "Fault movements can trigger earthquakes.",
                "TCP retransmits lost network packets.",
                "Consonant notes can create harmonic sounds.",
            ],
            "TCP protocol": [
                "Where is the Brazilian capital?",
                "Chocolate cake needs time to bake.",
                "Cats often purr when they feel comfortable.",
                "Seismic activity can result from shifting plates.",
                "TCP manages reliable communication over networks.",
                "Harmony occurs when musical notes sound together.",
            ],
            "Musical harmony": [
                "What is Brazil's capital city?",
                "Chocolate cake baking follows a recipe.",
                "Purring is a characteristic sound of cats.",
                "Earthquakes occur when geological stress is released.",
                "TCP is a fundamental Internet protocol.",
                "Musical chords contribute to harmonic balance.",
            ],
        })
        vector_store.load_table(seed_data)

        query = "What makes music sound harmonious?"
        
        large_sample = sampler.sample(query, 10000)
        truncated_sample = sampler.sample(query, 100)

        assert not large_sample.equals(truncated_sample)
        assert large_sample.shape[0] > truncated_sample.shape[0]
