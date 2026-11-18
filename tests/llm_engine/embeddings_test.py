from llm_engine.embeddings.impl.sentence_transformers import SentenceTransformersEncoder

class TestSentenceTransformersEncoder:
    def test_single_encode(self):
        encoder = SentenceTransformersEncoder()
        
        result = encoder.encode("hello")
        
        assert len(result) == encoder.get_dimension()

    def test_batch_encode(self):
        encoder = SentenceTransformersEncoder()

        result = encoder.encode(["hello", "world"])

        assert len(result) == 2
        assert len(result[0]) == encoder.get_dimension()
        assert len(result[1]) == encoder.get_dimension()

    def test_default_get_dimension(self):
        encoder = SentenceTransformersEncoder()
        assert encoder.get_dimension() == 384
