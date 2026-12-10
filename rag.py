"""A small, CPU-friendly retrieval-augmented generation example.

Install the runtime dependencies with:
    pip install pandas numpy torch transformers chromadb

The first call downloads the embedding and generation models from Hugging Face.
"""

from __future__ import annotations

import re
import uuid
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd


texts = [
    (
        "<Title: Solar Energy> Solar panels convert sunlight into "
        "electricity using photovoltaic cells.\n"
        "Homeowners can store excess solar power in batteries for nighttime use."
    ),
    (
        "<Title: Wind Power> Wind turbines generate electricity when "
        "moving air turns their blades.\n"
        "The strongest and most consistent wind resources are often found offshore."
    ),
    (
        "<Title: Ocean Conservation> Marine protected areas give "
        "vulnerable ocean habitats room to recover.\n"
        "Reducing plastic waste helps protect sea turtles, seabirds, and other wildlife."
    ),
    (
        "<Title: Healthy Soil> Compost adds organic matter and nutrients "
        "to garden soil.\n"
        "Cover crops reduce erosion and help maintain soil structure between harvests."
    ),
    (
        "<Title: Water Efficiency> Fixing leaking taps prevents "
        "clean water from being wasted.\n"
        "Drip irrigation delivers water directly to plant roots with less evaporation."
    ),
    (
        "<Title: Urban Trees> Street trees provide shade and cool "
        "neighborhoods during hot weather.\n"
        "Tree roots can absorb rainwater and reduce pressure on storm drains."
    ),
    (
        "<Title: Electric Transit> Electric buses produce no tailpipe "
        "pollution while operating.\n"
        "Frequent public transit can reduce traffic and emissions from private cars."
    ),
    (
        "<Title: Food Waste> Meal planning helps households buy only "
        "the food they expect to use.\n"
        "Food scraps can be composted instead of being sent to a landfill."
    ),
    (
        "<Title: Energy Storage> Grid batteries store electricity when "
        "supply is high and release it later.\n"
        "Stored renewable energy can help balance short-term changes in wind and solar output."
    ),
    (
        "<Title: Home Insulation> Insulation slows heat transfer through "
        "walls, roofs, and floors.\n"
        "A well-sealed home can stay comfortable while using less heating and cooling."
    ),
]

_TITLE_PATTERN = re.compile(r"^<Title:\s*(.*?)>")
_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_GENERATION_MODEL = "google/flan-t5-small"


@lru_cache(maxsize=1)
def _load_models() -> tuple[Any, Any, Any, Any, Any]:
    """Load and cache the small CPU models, tokenizers, and PyTorch module."""
    try:
        import torch
        from transformers import (
            AutoModel,
            AutoModelForSeq2SeqLM,
            AutoTokenizer,
        )
    except ImportError as error:
        raise ImportError(
            "RAG requires PyTorch and Transformers. Install them with "
            "`pip install torch transformers`."
        ) from error

    embedding_tokenizer = AutoTokenizer.from_pretrained(_EMBEDDING_MODEL)
    embedding_model = AutoModel.from_pretrained(_EMBEDDING_MODEL).to("cpu")
    generation_tokenizer = AutoTokenizer.from_pretrained(_GENERATION_MODEL)
    generation_model = AutoModelForSeq2SeqLM.from_pretrained(
        _GENERATION_MODEL
    ).to("cpu")

    embedding_model.eval()
    generation_model.eval()
    return (
        torch,
        embedding_tokenizer,
        embedding_model,
        generation_tokenizer,
        generation_model,
    )


def _embed(
    values: list[str], tokenizer: Any, model: Any, torch: Any
) -> np.ndarray:
    """Create normalized mean-pooled embeddings in small CPU batches."""
    vectors: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(values), 16):
            batch = tokenizer(
                values[start : start + 16],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            output = model(**batch)
            mask = batch["attention_mask"].unsqueeze(-1)
            pooled = (output.last_hidden_state * mask).sum(dim=1)
            pooled = pooled / mask.sum(dim=1).clamp(min=1)
            vectors.append(torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy())
    return np.concatenate(vectors, axis=0)


def rag(texts: list[str], user_query: str) -> str:
    """Retrieve the three most relevant text chunks and answer the query."""
    if not texts:
        raise ValueError("texts must contain at least one document.")
    if not user_query.strip():
        raise ValueError("user_query must not be empty.")

    try:
        import chromadb
    except ImportError as error:
        raise ImportError(
            "RAG requires ChromaDB. Install it with `pip install chromadb`."
        ) from error

    chunks: list[dict[str, str]] = []
    for document_index, document in enumerate(texts):
        title_match = _TITLE_PATTERN.match(document)
        if title_match is None:
            raise ValueError(
                f"Document {document_index} must start with "
                "'<Title: title>'."
            )

        title = title_match.group(1).strip()
        if not title:
            raise ValueError(f"Document {document_index} has an empty title.")

        lines = document.splitlines()
        lines[0] = _TITLE_PATTERN.sub("", lines[0], count=1).strip()
        for line in lines:
            chunk_text = line.strip()
            if chunk_text:
                chunks.append(
                    {
                        "chunk_id": str(uuid.uuid4()),
                        "chunk_text": chunk_text,
                        "metadata_title": title,
                    }
                )

    if not chunks:
        raise ValueError("No non-empty text chunks were found.")

    dataframe = pd.DataFrame(chunks)
    (
        torch,
        embedding_tokenizer,
        embedding_model,
        generation_tokenizer,
        generation_model,
    ) = _load_models()
    chunk_embeddings = _embed(
        dataframe["chunk_text"].tolist(), embedding_tokenizer, embedding_model, torch
    )
    dataframe["embedding"] = list(chunk_embeddings)

    client = chromadb.Client()
    collection_name = f"rag_{uuid.uuid4().hex}"
    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    try:
        collection.add(
            ids=dataframe["chunk_id"].tolist(),
            documents=dataframe["chunk_text"].tolist(),
            embeddings=chunk_embeddings.tolist(),
            metadatas=[
                {"metadata_title": title}
                for title in dataframe["metadata_title"].tolist()
            ],
        )
        query_embedding = _embed(
            [user_query], embedding_tokenizer, embedding_model, torch
        )[0]
        results = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(3, len(dataframe)),
            include=["documents", "metadatas"],
        )
    finally:
        client.delete_collection(name=collection_name)

    retrieved_documents = results["documents"][0]
    retrieved_metadata = results["metadatas"][0]
    print(f"\n\n\nRetrieved {len(retrieved_documents)} documents for the query '{user_query}':")
    for i, (document, metadata) in enumerate(zip(retrieved_documents, retrieved_metadata)):
        print(f"Document {i + 1} (Title: {metadata['metadata_title']}):\n{document}\n")
    context = "\n\n".join(
        f"Title: {metadata['metadata_title']}\nText: {document}"
        for document, metadata in zip(retrieved_documents, retrieved_metadata)
    )
    prompt = (
        "Answer the question using only the context below and rephrase it in a friendly manner. If the context does "
        "not contain the answer, say that you do not know.\n\n"
        f"Context:\n{context}\n\nQuestion: {user_query}\nAnswer:"
    )
    inputs = generation_tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )
    with torch.inference_mode():
        output = generation_model.generate(
            **inputs,
            max_new_tokens=128,
            num_beams=2,
            do_sample=False,
        )
    answer = generation_tokenizer.decode(output[0], skip_special_tokens=True).strip()
    if not answer:
        raise RuntimeError("The language model returned an empty answer.")
    print("\n\n\nFINAL RAG OUTPUT:")
    return answer


# Usage:
out = _load_models()
_embed([text.splitlines()[0] for text in texts], out[1], out[2], out[0])  # Precompute embeddings
print(rag(texts, "What are the main features and importance of ocean habitats?"))