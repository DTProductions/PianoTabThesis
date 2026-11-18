from sentence_transformers import SentenceTransformer
from llm_engine.embeddings.encoder import Encoder

class SentenceTransformersEncoder(Encoder):
    def __init__(self, model_name: str="sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def encode(self, data):
        return self.model.encode(data).tolist()

    def get_dimension(self):
        return self.model.get_embedding_dimension()