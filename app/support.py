import json
import re
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHROMA_DIR = "chroma_store"
COLLECTION_NAME = "help_center"
REFUSAL_MSG = "I don't have information about that. Please contact support."
USE_LOCAL_LLM = False  # Set True to use Qwen/Qwen2.5-0.5B-Instruct on CPU

_embedder = None
_collection = None
_bm25 = None
_docs = None
_reranker = None
_llm_tok = None
_llm_model = None


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _load_resources():
    global _embedder, _collection, _bm25, _docs
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL_NAME)
    if _collection is None:
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        _collection = client.get_collection(COLLECTION_NAME)
    if _docs is None:
        with open("data/help_center.json", "r", encoding="utf-8") as f:
            raw = json.load(f)
        _docs = [{"doc_id": d["doc_id"], "text": f"{d['doc_id']}: {d['text']}"} for d in raw]
        _bm25 = BM25Okapi([_tokenize(d["text"]) for d in _docs])


def retrieve_dense(query: str, top_k: int = 10) -> list[tuple[str, str, float]]:
    _load_resources()
    q_emb = _embedder.encode([query], normalize_embeddings=True).tolist()
    res = _collection.query(query_embeddings=q_emb, n_results=top_k)
    return [
        (did, doc, 1.0 - dist)
        for did, doc, dist in zip(res["ids"][0], res["documents"][0], res["distances"][0])
    ]


def retrieve_bm25(query: str, top_k: int = 10) -> list[tuple[str, str, float]]:
    _load_resources()
    scores = _bm25.get_scores(_tokenize(query))
    ranked = sorted(
        [( _docs[i]["doc_id"], _docs[i]["text"], float(scores[i])) for i in range(len(_docs)) if scores[i] > 0],
        key=lambda x: x[2],
        reverse=True,
    )
    return ranked[:top_k]


def retrieve_hybrid(query: str, top_k: int = 10, k_rrf: int = 60) -> list[tuple[str, str, float]]:
    dense = retrieve_dense(query, top_k=10)
    bm25 = retrieve_bm25(query, top_k=10)
    rrf_scores: dict[str, float] = {}
    doc_texts: dict[str, str] = {}

    for rank, (did, doc, _) in enumerate(dense, start=1):
        rrf_scores[did] = rrf_scores.get(did, 0.0) + 1.0 / (k_rrf + rank)
        doc_texts[did] = doc
    for rank, (did, doc, _) in enumerate(bm25, start=1):
        rrf_scores[did] = rrf_scores.get(did, 0.0) + 1.0 / (k_rrf + rank)
        doc_texts[did] = doc

    fused = sorted(
        [(did, doc_texts[did], sc) for did, sc in rrf_scores.items()],
        key=lambda x: x[2],
        reverse=True,
    )
    return fused[:top_k]


def retrieve_rerank(query: str, top_k: int = 10) -> list[tuple[str, str, float]]:
    global _reranker
    hybrid = retrieve_hybrid(query, top_k=10)
    if _reranker is None:
        _reranker = CrossEncoder(RERANK_MODEL_NAME)
    pairs = [(query, doc) for _, doc, _ in hybrid]
    ce_scores = _reranker.predict(pairs)
    reranked = sorted(
        [(hybrid[i][0], hybrid[i][1], float(ce_scores[i])) for i in range(len(hybrid))],
        key=lambda x: x[2],
        reverse=True,
    )
    return reranked[:top_k]


def generate_text(prompt: str, max_new_tokens: int = 128) -> str:
    global _llm_tok, _llm_model
    if not USE_LOCAL_LLM:
        return ""  # Handled by deterministic caller stub
    if _llm_model is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model_id = "Qwen/Qwen2.5-0.5B-Instruct"
        _llm_tok = AutoTokenizer.from_pretrained(model_id)
        _llm_model = AutoModelForCausalLM.from_pretrained(model_id)
    messages = [{"role": "user", "content": prompt}]
    inputs = _llm_tok.apply_chat_template(messages, add_generation_prompt=True, return_dict=True, return_tensors="pt")
    out_ids = _llm_model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
    return _llm_tok.decode(gen_ids, skip_special_tokens=True).strip()


def answer(question: str, threshold: float = 0.35, retriever_fn=retrieve_rerank) -> dict:
    dense_hits = retrieve_dense(question, top_k=3)
    top_dense_sim = dense_hits[0][2] if dense_hits else 0.0

    if top_dense_sim < threshold:
        return {
            "answer": REFUSAL_MSG,
            "refused": True,
            "top_dense_sim": top_dense_sim,
            "sources": [],
        }

    hits = retriever_fn(question, top_k=3)
    context = "\n".join(doc for _, doc, _ in hits)
    sources = [did for did, _, _ in hits]

    if USE_LOCAL_LLM:
        with open("prompts/rag_answer.txt", "r", encoding="utf-8") as f:
            tmpl = f.read()
        ans = generate_text(tmpl.format(context=context, question=question))
    else:
        # Deterministic stub: return top retrieved policy text verbatim
        ans = hits[0][1]

    return {
        "answer": ans,
        "refused": False,
        "top_dense_sim": top_dense_sim,
        "sources": sources,
    }