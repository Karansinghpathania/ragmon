from sentence_transformers import SentenceTransformer
from sentence_transformers import util
import numpy as np


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

class EmbeddingService:

    def __init__(self):
        self.model = SentenceTransformer(MODEL_NAME)

    def generate_embeddings(self , texts: list[str]) -> np.ndarray:
        if not texts:
            return []

        if any(not txt.strip() for txt in texts):
            raise ValueError("Texts can not contain empty strings")
        embeddings = self.model.encode(texts , convert_to_numpy=True)

        return embeddings




if __name__ == "__main__":
    service = EmbeddingService()

    sentences = [
        "I love eating apples.",
        "Apples are my favourite fruit.",
        "The server crashed during deployment."
    ]

    vectors = service.generate_embeddings(sentences)

    print("Shape:", vectors.shape)

    similarity_1 = util.cos_sim(
        vectors[0],
        vectors[1]
    )

    similarity_2 = util.cos_sim(
        vectors[0],
        vectors[2]
    )


    print("Similar sentences:", similarity_1.item())
    print("Unrelated sentences:", similarity_2.item())














