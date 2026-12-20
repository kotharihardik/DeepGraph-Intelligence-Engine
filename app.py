"""GraphFusion - Streamlit front end for document QA over a PDF.

    streamlit run app.py

Same pipeline as the benchmark runner: PDF -> paragraphs/sentences ->
DRG + Span Graph + Knowledge Graph -> fused-graph retrieval -> cited reader.
"""
import html
import json
import os
import tempfile

import streamlit as st

from parser.document import Document
from parser.pdf_parser import extract_document_with_tables
from parser.pipeline import GraphFusionQA

st.set_page_config(page_title="GraphFusion QA", layout="wide")
st.title("GraphFusion — graph-based document QA")
st.caption("Sentence graph (DRG) + Span graph + Knowledge graph, fused for multi-hop, "
           "evidence-cited answers.")


@st.cache_resource(show_spinner=False)
def load_qa(reader: str):
    return GraphFusionQA(reader=reader, context_paras=4)


def build_index(qa: GraphFusionQA, pdf_bytes: bytes):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_bytes)
        path = tmp.name
    try:
        pages = extract_document_with_tables(path).get("pages", [])
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    doc = Document.from_pdf_pages(pages)
    return qa.index(doc)


def export_graphs(idx, out_dir="graphs"):
    import networkx as nx
    os.makedirs(out_dir, exist_ok=True)
    for name, g in (("drg", idx.drg.graph), ("span_graph", idx.span.graph),
                    ("knowledge_graph", idx.kg.graph), ("fused_graph", idx.fused.graph)):
        clean = nx.Graph() if not g.is_directed() else nx.DiGraph()
        for n, d in g.nodes(data=True):
            clean.add_node(n, **{k: str(v) for k, v in d.items()})
        for u, v, d in g.edges(data=True):
            clean.add_edge(u, v, **{k: str(v_) for k, v_ in d.items()})
        nx.write_graphml(clean, os.path.join(out_dir, f"{name}.graphml"))
    return out_dir


with st.sidebar:
    st.header("Document")
    reader_kind = st.radio("Reader", ["llm", "extractive"], index=0,
                           help="LLM = local Ollama model with cited evidence; "
                                "extractive = SQuAD2 model, no LLM needed")
    up = st.file_uploader("PDF file", type="pdf")
    if up and st.button("Build graphs", type="primary", use_container_width=True):
        with st.spinner("Parsing PDF and building the three graphs..."):
            qa = load_qa(reader_kind)
            st.session_state.idx = build_index(qa, up.getvalue())
            st.session_state.pdf = up.name
        st.success("Graphs ready.")
    idx = st.session_state.get("idx")
    if idx is not None:
        st.subheader("Graphs")
        c1, c2 = st.columns(2)
        c1.metric("Sentences (DRG)", idx.drg.graph.number_of_nodes())
        c2.metric("DRG edges", idx.drg.graph.number_of_edges())
        c1.metric("Spans", len(idx.span.spans))
        c2.metric("KG triples", len(idx.kg.triples))
        st.caption(f"Fused graph: {idx.fused.stats()}")
        if st.button("Export graphs (GraphML)"):
            st.info(f"Written to {export_graphs(idx)}/")

idx = st.session_state.get("idx")
if idx is None:
    st.info("Upload a PDF in the sidebar and click **Build graphs**.")
    st.stop()

question = st.text_input("Question", placeholder="e.g. Who supervised the project and where did they study?")
if question:
    qa = load_qa(reader_kind)
    with st.spinner("Retrieving over the fused graph and reading..."):
        res = qa.answer(idx, question)
    doc = idx.doc
    st.subheader("Answer")
    st.markdown(f"<div style='padding:1rem;border-left:4px solid #4CAF50;font-size:1.2rem'>"
                f"{html.escape(res['answer'] or 'No answer found')}</div>", unsafe_allow_html=True)
    st.caption(f"Confidence {res['confidence']:.0%} · reasoning: {res['reasoning'] or '—'}")
    if res["error"]:
        st.warning(res["error"])

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Cited evidence")
        for sid in res["sp_sids"]:
            s = doc.sentences[sid]
            st.markdown(f"**{s.title}** — {s.text}")
        with st.expander("Full context given to the reader"):
            st.text(res["context"])
    with right:
        st.subheader("Reasoning over the graphs")
        st.write("Question entities:", ", ".join(res["question_entities"]) or "—")
        st.write("Bridge entities:", ", ".join(res["bridge_entities"]) or "—")
        st.write("Paragraph chain:", " → ".join(doc.paragraphs[p].title for p in res["chain"]))
        for p in res["graph_paths"]:
            if p["graph"] == "KG":
                st.markdown("KG: " + " · ".join(f"({h['subject']}) -[{h['relation']}]→ ({h['object']})"
                                                for h in p["hops"]))
            else:
                st.markdown(f"DRG {p['type']}: S{p['from']} ↔ S{p['to']} via *{p.get('via')}*")
        with st.expander("Timings (s)"):
            st.json({k: round(v, 3) for k, v in res["timings"].items()})
