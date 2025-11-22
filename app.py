import os
import json
import faiss
import numpy as np
import gradio as gr

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# ===================== CONFIG =====================
DATA_PATH = "data.jsonl"
INDEX_PATH = "faiss.index"

EMBED_MODEL = "intfloat/e5-base-v2"        # embedding mạnh cho Q/A
GEN_MODEL   = "google/flan-t5-base"        # có thể đổi "google/flan-t5-small" cho VPS yếu

TOP_K = 3                                  # lấy bao nhiêu context để RAG
MAX_NEW_TOKENS = 256
TEMPERATURE = 0.3
# ==================================================


# ---------- 1) Load jsonl ----------
def load_jsonl(path=DATA_PATH):
    docs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)

            q = obj.get("input", "").strip()
            a = obj.get("output", "").strip()

            # bỏ prefix "question:" nếu có
            if q.lower().startswith("question:"):
                q = q.split(":", 1)[1].strip()

            docs.append({
                "question": q,
                "answer": a,
                "text": f"Question: {q}\nAnswer: {a}"
            })
    return docs


# ---------- 2) Build hoặc Load FAISS ----------
def build_or_load_index(docs, embed_model_name=EMBED_MODEL):
    embedder = SentenceTransformer(embed_model_name)

    # Nếu đã có index thì load lại
    if os.path.exists(INDEX_PATH):
        index = faiss.read_index(INDEX_PATH)
        print(f"✅ Loaded FAISS index from {INDEX_PATH}")
        return embedder, index

    # Chưa có index -> build mới
    passages = [f"passage: {d['text']}" for d in docs]
    emb = embedder.encode(
        passages,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    ).astype("float32")

    dim = emb.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosine similarity vì đã normalize
    index.add(emb)

    faiss.write_index(index, INDEX_PATH)
    print(f"✅ Built & saved FAISS index to {INDEX_PATH}")

    return embedder, index


# ---------- 3) Retrieve top-k ----------
def retrieve(embedder, index, docs, query, k=TOP_K):
    q_emb = embedder.encode(
        [f"query: {query}"],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    scores, idx = index.search(q_emb, k)
    results = [docs[i] for i in idx[0]]
    return results, scores[0]


# ---------- 4) Prompt ----------
def build_prompt(context_docs, question):
    context_blocks = []
    for i, d in enumerate(context_docs, 1):
        context_blocks.append(f"{i}) {d['text']}")
    context = "\n\n".join(context_blocks)

    prompt = f"""
You are a helpful C++ tutor.
Use the context below to answer the question.
If the context is not relevant, say you don't know.

Context:
{context}

Question: {question}
Answer:
""".strip()

    return prompt


# ---------- 5) Load Flan-T5 generator ----------
def load_generator(model_name=GEN_MODEL):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        device_map="auto"   # tự dùng GPU nếu có
    )
    gen = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer
    )
    return gen


# ===================== INIT ON START =====================
print("🔄 Loading data...")
docs = load_jsonl(DATA_PATH)

print("🔄 Building/Loading FAISS index...")
embedder, index = build_or_load_index(docs)

print("🔄 Loading Flan-T5...")
gen = load_generator(GEN_MODEL)

print("✅ Chatbot backend ready!")
# =========================================================


# ---------- 6) Chat function cho Gradio ----------
def chat_fn(message, history):
    # RAG retrieve
    ctx_docs, scores = retrieve(embedder, index, docs, message, k=TOP_K)

    # Build prompt
    prompt = build_prompt(ctx_docs, message)

    # Generate answer
    out = gen(
        prompt,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=True,
        temperature=TEMPERATURE,
        repetition_penalty=1.1
    )[0]["generated_text"]

    return out


# ---------- 7) Gradio UI ----------
demo = gr.ChatInterface(
    fn=chat_fn,
    title="Flan-T5 RAG Chatbot",
    description="Trả lời theo file data.jsonl",
    examples=[
        "What is C++?",
        "Explain pass by value vs pass by reference.",
        "What is RAII in C++?"
    ],
)

# Quan trọng khi deploy: server_name="0.0.0.0"
demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
