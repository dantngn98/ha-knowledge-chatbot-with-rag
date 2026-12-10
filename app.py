"""Streamlit chat UI over RAGPipeline.answer(). Run: streamlit run app.py (needs .env)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st  

from omega_rag.config import RetrievalConfig, Settings  
from omega_rag.pipeline import Answer, RAGPipeline 

STATUS = {
    "answered": ":green[●] **Answered from the documents**",
    "not_found": ":orange[●] **Not found in the documents**",
    "dont_know": ":orange[●] **Model does not know**",
    "out_of_scope": ":violet[●] **Out of scope, escalate**",
    "ungrounded": ":red[●] **Ungrounded: no valid citation, treat as unverified**",
    "blocked": ":red[●] **Blocked by input guard**",
}
EXAMPLES = [
    "Is an UP receiver available for the Omega AI+ mRIC R?",
    "Which charger with an onboard battery fits the mRIC R, and what is its part number?",
    "Is Respiratory Rate available on Edge AI?",
    "What firmware version is required for Auracast on Omega AI?",
    "Should I fit my patient with a RIC 312 or an mRIC R?",
]


@st.cache_resource(show_spinner="Loading the index (the first run embeds the corpus)...")
def get_pipeline() -> RAGPipeline:
    pipe = RAGPipeline(Settings.from_env(), verbose=False)
    pipe.index(RetrievalConfig())
    return pipe


def render(a: Answer, show_context: bool) -> None:
    st.markdown(STATUS.get(a.status, f":red[●] **{a.status}**"))
    st.markdown(a.answer or "_(empty)_")
    unsupported = [f.split(":", 1)[1] for f in a.flags if f.startswith("unsupported_numbers:")]
    if unsupported:
        st.warning(f"Numbers not found in the cited sources: {unsupported[0]}. Check them against the document.")
    if a.call and a.call.error:
        st.caption(f"Error: {a.call.error}")
    if a.citations:
        st.markdown("**Sources:** " + "; ".join(f"[{c.id}] {c.file}, p. {c.page}" for c in a.citations))
    if show_context and a.sources:
        with st.expander(f"Context sent to the model ({len(a.sources)} blocks)"):
            for s in a.sources:
                st.markdown(f"**[{s.id}] {s.file}, p. {s.page}**")
                st.code(s.text, language=None, wrap_lines=True)
    if a.call:
        c = a.call
        st.caption(f"{a.total_s:.1f} s (retrieval {a.retrieval_s:.2f} s) · {c.input_tokens:,} in / "
                   f"{c.output_tokens:,} out tokens · ${c.cost_usd:.4f} · attempts {c.attempts}")


st.set_page_config(page_title="Omega AI+ Docs Assistant", page_icon="🎧")
st.title("Omega AI+ Documentation Assistant")

try:
    pipe = get_pipeline()
except Exception as e:  # missing .env, missing PDFs
    st.error(str(e))
    st.stop()

with st.sidebar:
    mode = st.radio("Retriever", ["hybrid", "dense", "none"], horizontal=True,
                    help="hybrid = BM25 + dense (RRF); dense = v1; none = prompting only")
    parent = st.checkbox("Send full source page", value=True)
    k = st.slider("Chunks retrieved (k)", 1, 10, 4)
    show_context = st.toggle("Show context sent to the model", value=True)
    b = pipe.budget
    st.progress(min(1.0, b.spent_usd / b.limit_usd) if b.limit_usd else 0.0,
                text=f"Budget: ${b.spent_usd:.4f} of ${b.limit_usd:.2f} ({b.calls} calls)")
    st.subheader("Try")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            st.session_state.queued = ex
    if st.button("Clear chat"):
        st.session_state.messages = []

cfg = RetrievalConfig(mode=mode, parent_page=parent, k=k)
st.session_state.setdefault("messages", [])
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        if m["role"] == "user":
            st.markdown(m["content"])
        else:
            render(m["answer"], show_context)

question = st.chat_input("Ask about Omega AI+ specs, features, accessories...") or st.session_state.pop("queued", None)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.spinner("Retrieving and answering..."):
        ans = pipe.answer(question, cfg)
    st.session_state.messages.append({"role": "assistant", "answer": ans})
    st.rerun()
