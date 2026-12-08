import json
import os
import chromadb
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
CHROMA_DIR = "chroma_store"
COLLECTION_NAME = "help_center"


def main():
    with open("data/help_center.json", "r", encoding="utf-8") as f:
        docs = json.load(f)

    texts_only = [d["text"] for d in docs]
    indexed_strings = [f"{d['doc_id']}: {d['text']}" for d in docs]
    doc_ids = [d["doc_id"] for d in docs]
    metadatas = [{"category": d["doc_id"].split("-")[1]} for d in docs]  # 2 letters after ZPOL-

    max_raw_len = max(len(t) for t in texts_only)
    max_idx_len = max(len(s) for s in indexed_strings)
    print(f"Max length (text alone): {max_raw_len} | Max length ('<doc_id>: <text>'): {max_idx_len}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
    chunks = splitter.create_documents(indexed_strings)
    assert len(chunks) == len(docs), f"Expected 1 chunk per doc ({len(docs)}), got {len(chunks)}"
    print(f"RecursiveCharacterTextSplitter(chunk_size=300) produced {len(chunks)} chunks for {len(docs)} docs.")

    # Normalised embeddings
    embedder = SentenceTransformer(EMBED_MODEL_NAME)
    embeddings = embedder.encode(indexed_strings, normalize_embeddings=True)
    norms = np.linalg.norm(embeddings, axis=1)
    assert embeddings.shape == (len(docs), 384), f"Unexpected shape: {embeddings.shape}"
    assert np.allclose(norms, 1.0, atol=1e-6), "Embeddings are not unit length!"
    print(f"Embedding assertions passed: shape={embeddings.shape}, max norm dev={np.max(np.abs(norms - 1.0)):.2e}")

    # Persist in ChromaDB with cosine space
    os.makedirs(CHROMA_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
    )
    collection.add(
        ids=doc_ids,
        documents=indexed_strings,
        embeddings=embeddings.tolist(),
        metadatas=metadatas,
    )
    print(f"Chroma collection '{COLLECTION_NAME}' count: {collection.count()}")

    # Demonstrate metadata-filtered query (refund policies: category == 'RF')
    q_emb = embedder.encode(["How do I get a refund?"], normalize_embeddings=True).tolist()
    filtered_res = collection.query(
        query_embeddings=q_emb,
        n_results=3,
        where={"category": "RF"},
    )
    print("\nMetadata-filtered query (category='RF'):")
    for did, doc, dist in zip(filtered_res["ids"][0], filtered_res["documents"][0], filtered_res["distances"][0]):
        print(f"  {did} (sim={1.0 - dist:.4f}): {doc}")


if __name__ == "__main__":
    main()