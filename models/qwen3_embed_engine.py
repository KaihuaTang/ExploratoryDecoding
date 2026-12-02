from sentence_transformers import SentenceTransformer

from models.paper_config import EMBEDDING_MODEL, EMBED_DEVICE


def _flash_attn_available() -> bool:
    try:
        import flash_attn  # noqa: F401
        return True
    except Exception:
        return False


class Qwen3EmbeddingEngine():
    def __init__(self, model_name=EMBEDDING_MODEL, device=EMBED_DEVICE):
        # Use flash_attention_2 if available, otherwise fall back to eager.
        attn_impl = "flash_attention_2" if str(device).startswith("cuda") and _flash_attn_available() else "eager"
        # Pin the model to `device` via SentenceTransformer's own `device` arg.
        # Do NOT route placement through model_kwargs={"device_map": device}: that
        # loads the weights on `device` but leaves SentenceTransformer's top-level
        # device unset, so its final `self.to(...)` defaults to cuda:0 and the model
        # ends up (re)allocated on GPU 0 regardless of `device` -- which OOMs the
        # moment another job is already holding GPU 0 (observed 2026-06-13).
        self.model = SentenceTransformer(
            model_name,
            device=device,
            model_kwargs={"attn_implementation": attn_impl},
            tokenizer_kwargs={"padding_side": "left"},
        )
        self.device = device

    def encode_queries(self, queries):
        """Encode queries using the 'query' prompt template."""
        return self.model.encode(queries, prompt_name="query")

    def encode_documents(self, documents):
        """Encode documents without any prompt template."""
        return self.model.encode(documents)

    def similarity(self, query_embeddings, document_embeddings):
        """Compute cosine similarity between query and document embeddings."""
        return self.model.similarity(query_embeddings, document_embeddings)


if __name__ == "__main__":
    # debug
    model_name = EMBEDDING_MODEL
    device = EMBED_DEVICE

    # Initialize the embedding engine
    engine = Qwen3EmbeddingEngine(
        model_name=model_name,
        device=device
    )

    # Test queries and documents
    queries = [
        "What is the capital of China?",
        "Explain gravity",
    ]
    documents = [
        "The capital of China is Beijing.",
        "Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects and is responsible for the movement of planets around the sun.",
    ]

    print("=" * 60)
    print(f"Model: {model_name}")
    print(f"Device: {device}")
    print(f"Queries: {queries}")
    print(f"Documents: {documents}")
    print("=" * 60)

    # Encode
    query_embeddings = engine.encode_queries(queries)
    document_embeddings = engine.encode_documents(documents)

    # Compute similarity
    sim = engine.similarity(query_embeddings, document_embeddings)

    print("\n" + "=" * 60)
    print("Embedding Complete!")
    print("=" * 60)
    print(f"Query embeddings shape: {query_embeddings.shape}")
    print(f"Document embeddings shape: {document_embeddings.shape}")
    print(f"Similarity matrix:\n{sim}")
