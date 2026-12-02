"""Streamlit front end. Talks to the FastAPI service at KF_API_URL.

streamlit run src/knowledgeflow/ui/streamlit_app.py
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

API = os.environ.get("KF_API_URL", "http://localhost:8000").rstrip("/")
HEADERS = {"X-API-Key": os.environ["KF_API_KEY"]} if os.environ.get("KF_API_KEY") else {}

st.set_page_config(page_title="KnowledgeFlow", page_icon="📚", layout="wide")


def call(method: str, path: str, **kwargs):
    try:
        response = httpx.request(method, f"{API}{path}", headers=HEADERS, timeout=120, **kwargs)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        st.error(f"API error {exc.response.status_code}: {exc.response.text[:300]}")
    except httpx.HTTPError as exc:
        st.error(f"Cannot reach the API at {API}: {exc}")
    return None


st.title("📚 KnowledgeFlow")
st.caption(
    "Adaptive RAG over your documents: hybrid retrieval, reranking, context compression, citations and a faithfulness check."
)

health = call("GET", "/api/health")
with st.sidebar:
    st.header("Knowledge base")
    if health:
        st.write(f"**{health['documents']}** documents · **{health['chunks']}** chunks")
        st.caption(
            f"embedder `{health['embedder']}` · reranker `{health['reranker']}` · llm `{health['llm']}`"
        )
    uploads = st.file_uploader(
        "Upload PDF, DOCX, TXT or MD", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True
    )
    if uploads and st.button("Index documents", type="primary"):
        files = [("files", (u.name, u.getvalue(), u.type or "application/octet-stream")) for u in uploads]
        result = call("POST", "/api/documents", files=files)
        if result:
            st.success(f"Indexed {len(result['indexed'])} document(s)")
            for err in result["errors"]:
                st.warning(f"{err['file']}: {err['error']}")
            st.rerun()
    for doc in call("GET", "/api/documents") or []:
        cols = st.columns([5, 1])
        cols[0].caption(f"{doc['name']} · {doc['n_chunks']} chunks")
        if cols[1].button("✕", key=f"del-{doc['doc_id']}"):
            call("DELETE", f"/api/documents/{doc['doc_id']}")
            st.rerun()
    st.header("Pipeline")
    adaptive = st.toggle(
        "Adaptive strategy", value=True, help="Pick the retrieval plan from the question's complexity"
    )
    rerank = st.toggle("Reranking", value=True)
    compress = st.toggle("Context compression", value=True)
    top_k = st.slider("Passages (top-k)", 1, 12, 5)

if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])

question = st.chat_input("Ask a question about your documents")
if question:
    with st.chat_message("user"):
        st.write(question)
    payload = {
        "question": question,
        "top_k": top_k,
        "adaptive": adaptive,
        "rerank": rerank,
        "compress": compress,
        "history": [
            {"question": t["question"], "answer": t["answer"]} for t in st.session_state.history[-3:]
        ],
    }
    with st.chat_message("assistant"), st.spinner("Searching…"):
        result = call("POST", "/api/query", json=payload)
        if result:
            st.write(result["answer"])
            if result["citations"]:
                st.markdown("**Sources**")
                for c in result["citations"]:
                    page = f", page {c['page']}" if c["page"] else ""
                    with st.expander(f"[{c['n']}] {c['doc']} › {c['section']}{page}"):
                        st.write(c["snippet"])
            faith = result.get("faithfulness")
            cols = st.columns(4)
            cols[0].metric("Strategy", result["strategy"])
            cols[1].metric("Faithfulness", f"{faith['score']:.0%}" if faith else "n/a")
            cols[2].metric("Latency", f"{result['timings_ms'].get('total', 0):.0f} ms")
            cols[3].metric("Context tokens", result["tokens"].get("context", 0))
            if faith and any(not c["supported"] for c in faith["claims"]):
                st.warning(
                    "Some statements could not be verified against the sources: "
                    + "; ".join(c["claim"] for c in faith["claims"] if not c["supported"])
                )
            with st.expander("Pipeline trace"):
                st.json(
                    {
                        k: result[k]
                        for k in (
                            "analysis",
                            "rewritten",
                            "sub_queries",
                            "retrieved",
                            "compression",
                            "timings_ms",
                        )
                    }
                )
            st.session_state.history.append({"question": question, "answer": result["answer"]})
