import os
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="APRA Demo", layout="wide")
st.title("Autonomous Personal Research Assistant")
st.caption("OpenAI + arXiv retrieval + PDF figure extraction + figure-aware synthesis")

with st.sidebar:
    st.subheader("Settings")
    topic = st.text_input("Research topic", value="retrieval augmented generation for literature review automation")
    max_papers = st.slider("Max papers", 1, 15, 5)
    max_figs = st.slider("Max figures per paper", 0, 30, 10)
    show_evidence = st.checkbox("Show RAG evidence", value=False)
    run = st.button("Run Research", type="primary")
    st.divider()
    st.write("Backend:", BACKEND_URL)

st.session_state['show_evidence'] = show_evidence

if run:
    with st.spinner("Running pipeline (search → download → extract figures → summarize → synthesize)..."):
        resp = requests.post(
            f"{BACKEND_URL}/analyze",
            json={"topic": topic, "max_papers": max_papers, "max_figures_per_paper": max_figs},
            timeout=300
        )
        resp.raise_for_status()
        data = resp.json()
        st.session_state["result"] = data

data = st.session_state.get("result")

if not data:
    st.info("Enter a topic and click **Run Research**.")
    st.stop()

left, right = st.columns([0.35, 0.65], gap="large")

with left:
    st.subheader("Papers")
    papers = data.get("papers", [])
    titles = [f"[{p['paper']['paper_id']}] {p['paper']['title']}" for p in papers]
    idx = st.radio("Select a paper", list(range(len(titles))), format_func=lambda i: titles[i] if titles else "", index=0)
    selected = papers[idx] if papers else None

with right:
    tabs = st.tabs(["Summary", "Mini-review", "Figure Gallery"])
    with tabs[0]:
        if selected:
            p = selected["paper"]
            st.markdown(f"{p['title']}")
            st.write("**Authors:**", ", ".join(p.get("authors", [])[:12]) + (" ..." if len(p.get("authors", [])) > 12 else ""))
            st.write("**Year:**", p.get("year", "-"))
            st.write("**Paper ID:**", p.get("paper_id"))
            st.write("**PDF:**", p.get("pdf_url"))
            st.markdown("Abstract")
            st.write(p.get("abstract", ""))
            st.markdown("Summary")
            st.write(selected.get("summary", ""))
            kps = selected.get("key_points", [])
            if st.session_state.get('show_evidence', False):
                ev = selected.get('rag_evidence','')
                if ev:
                    with st.expander("RAG evidence used for this summary"):
                        st.code(ev)
                else:
                    st.caption("No RAG evidence available for this paper.")

            if kps:
                st.markdown("Key points")
                for kp in kps:
                    st.markdown(f"- {kp}")

    with tabs[1]:
        st.subheader("Mini literature review")
        st.write(data.get("mini_review", ""))
        if st.session_state.get('show_evidence', False):
            sev = data.get('synthesis_rag_evidence','')
            if sev:
                with st.expander("RAG evidence used for mini-review"):
                    st.code(sev)

        nf = data.get("notable_figures", [])
        if nf:
            st.markdown("#### Notable figures (quick links)")
            for f in nf[:10]:
                cap = f.get("caption") or "(figure extracted)"
                st.markdown(f"- **[{f['paper_id']}]** page {f['page']}: {cap} — {f['url']}")
    with tabs[2]:
        st.subheader("Figure Gallery")
        if selected:
            figs = selected.get("figures", [])
            if not figs:
                st.warning("No figures extracted for this paper (or max figures set to 0). Try another paper.")
            else:
                # show in rows of 3
                cols = st.columns(3)
                for i, fig in enumerate(figs[:12]):
                    with cols[i % 3]:
                        st.image(fig["url"], caption=f"Page {fig['page']}" + (f" — {fig.get('caption')}" if fig.get('caption') else ""), use_container_width=True)
