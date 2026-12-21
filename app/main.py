"""
CodeDNA — AI-Powered Codebase Genome Analyzer
Direct-Response SaaS Streamlit Frontend
"""
import streamlit as st
import os, sys, shutil, tempfile, hashlib, stat, base64

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from app.styles import THEME_CSS
from core.pipeline import analyze_repo, repo_name, STEPS

# ═══════════════════════════════════════════════════════════════════
# 1. PAGE CONFIGURATION
# ═══════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="CodeDNA — High-Converting SaaS Landing Page",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(THEME_CSS, unsafe_allow_html=True)

# ── Session State ──
for k, v in {"done": False, "units": [], "health": None, "evo": None, "res": None,
             "url": "", "name": "", "emb": None, "sp": None, "idx": None, "srch": None}.items():
    if k not in st.session_state: st.session_state[k] = v


# ═══════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════
# ── Vector engine ──
# The analysis pipeline lives in core/pipeline.py. It runs entirely in-process
# (local vector store + fastembed ONNX embeddings), so there is no database
# server to start and nothing to configure. Set VECTOR_BACKEND=endee to use
# an Endee server instead.
ENGINE_LABEL = "local vectors" if getattr(config, "VECTOR_BACKEND", "local") == "local" else "Endee"


@st.cache_data
def get_video_html(filepath):
    try:
        with open(filepath, "rb") as f:
            data = f.read()
        b64 = base64.b64encode(data).decode()
        return f'<video autoplay loop muted playsinline style="width:100%;height:100%;object-fit:cover;"><source src="data:video/mp4;base64,{b64}" type="video/mp4"></video>'
    except Exception as e:
        return f'<div style="color:red">🎬 Video Error: {e}</div>'

# ═══════════════════════════════════════════════════════════════════
# 1. NAVBAR (Minimal & Sticky)
# ═══════════════════════════════════════════════════════════════════
st.markdown('''<div class="c-navbar">
    <div class="c-logo">
        <span style="font-size:2rem;line-height:1">🧬</span>
        <span>CodeDNA</span>
    </div>
    <div class="c-nav-links">
        <a href="#features" class="c-nav-link">Features</a>
        <a href="#how-it-works" class="c-nav-link">How It Works</a>
        <a href="#faq" class="c-nav-link">FAQ</a>
    </div>
</div>''', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# 2. HERO SECTION & 7. DEMO
# ═══════════════════════════════════════════════════════════════════
hc1, hc2 = st.columns([1.1, 1], gap="large")

with hc1:
    st.markdown('''
    <div id="demo" style="padding: 60px 0 40px 0;">
        <h1 class="c-heading" style="font-size:3.5rem;letter-spacing:-1px;">Understand Any Codebase Without Reading Files</h1>
        <p class="c-text" style="font-size:1.25rem;margin-top:-8px;margin-bottom:32px;">
            Paste a public GitHub repo URL and get instant semantic search, health diagnostics, and a visual 2D codebase genome map.
        </p>
    </div>
    ''', unsafe_allow_html=True)
    
    st.markdown('<p class="c-heading" style="margin-bottom:8px">Try it free right now</p>', unsafe_allow_html=True)
    ri, bi = st.columns([3, 1])
    with ri: repo = st.text_input("repo_input", placeholder="https://github.com/pallets/flask", label_visibility="collapsed")
    with bi: btn = st.button("Analyze Repo", type="primary", use_container_width=True)

with hc2:
    vid_path = os.path.join(os.path.dirname(__file__), "..", "Animation.mp4")
    vid_html = get_video_html(vid_path)
    
    st.markdown(f'''
    <div style="padding: 60px 0 20px 0;">
        <div class="c-mockup">
            <div class="c-mockup-header">
                <div class="c-mockup-dot"></div><div class="c-mockup-dot"></div><div class="c-mockup-dot"></div>
            </div>
            <div class="c-mockup-body">
                {vid_html}
            </div>
        </div>
    </div>
    ''', unsafe_allow_html=True)

# ── Pipeline execution (The Actual Demo Output) ──
if btn and repo:
    st.markdown("---")
    if "github.com" not in repo:
        st.error("Please enter a valid public GitHub URL.")
    else:
        st.session_state.name = repo_name(repo)
        steps = STEPS
        keys = list(steps.keys())

        # A new analysis replaces the last one: drop the query and filters that
        # belonged to the previous repo (they can point at languages or unit
        # types the new repo does not have).
        for stale in ("sq_hero", "lang_pick", "type_pick", "top_k", "min_loc", "max_cx"):
            st.session_state.pop(stale, None)

        with st.status("Initializing CodeDNA Analysis...", expanded=True) as status_box:
            def on_step(s):
                pct = int(min(keys.index(s) / (len(keys) - 1), 1.0) * 100)
                status_box.update(label=f"[{pct}%] {steps[s]}", state="running")

            try:
                R = analyze_repo(repo, on_step)
                st.session_state.units = R["units"]
                st.session_state.health = R["health"]
                st.session_state.evo = R.get("evo")
                st.session_state.srch = R["searcher"]
                st.session_state.res = {
                    "name": R["name"],
                    "loc": R["loc"],
                    "lc": R["lc"],
                    "truncated": bool(R.get("truncated")),
                    "unit_count": len(R["units"]),
                }
                status_box.update(label="✅ Analysis Complete!", state="complete", expanded=False)
                st.session_state.done = True
            except Exception as e:
                st.session_state.done = False
                status_box.update(label=f"❌ Analysis failed: {e}", state="error")
                st.error(f"Analysis failed: {e}")


# ── Results ──
# This block renders from session state, never from the button press. A
# Streamlit widget interaction reruns the whole script with the button back to
# False, so keying the results (and the search box itself) on `btn` made the
# page reset to the landing section the moment anyone typed a query.
if st.session_state.done and st.session_state.health is not None:
    res = st.session_state.res or {}
    units = st.session_state.units or []
    searcher = st.session_state.srch
    st.markdown("---")
    st.success(f"✓ Successfully analyzed **{res.get('name', st.session_state.name)}**")
    if res.get("truncated"):
        st.info(
            f"This repo is large, so the analysis covered {res.get('unit_count', 0):,} code units "
            f"spread across its files (cap {config.MAX_ANALYSIS_UNITS:,})."
        )

    rd = st.session_state.health.to_dict()
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Code Units", res.get("unit_count", len(units)))
    col2.metric("Lines of Code", f"{res.get('loc', 0):,}")
    col3.metric("Languages", len(res.get("lc") or {}))
    col4.metric("Health Grade", rd["grade"])
    col5.metric("Health Score", f"{rd['overall_score']}/100")

    st.markdown("<br/>", unsafe_allow_html=True)
    t1, t2, t3 = st.tabs(["🔍 Semantic Search Demo", "🏥 Health Diagnostics", "📈 Architecture Map"])

    with t1:
        st.markdown("### Ask questions about the codebase")
        languages = sorted({u.language for u in units})
        unit_types = sorted({u.unit_type for u in units})
        max_complexity = max((u.complexity for u in units), default=1)

        q_col, lang_col, type_col = st.columns([2.4, 1, 1])
        sq = q_col.text_input(
            "Search query",
            key="sq_hero",
            placeholder="e.g. where is authentication handled",
        )
        lang_pick = lang_col.selectbox("Language", ["any"] + languages, key="lang_pick")
        type_pick = type_col.selectbox("Unit type", ["any"] + unit_types, key="type_pick")

        f1, f2, f3 = st.columns(3)
        top_k = f1.slider("Results", 3, 10, 5, key="top_k")
        min_loc = f2.number_input("Min lines", min_value=0, max_value=500, value=0, step=1, key="min_loc")
        max_cx = f3.slider("Max complexity", 1, max(max_complexity, 2), max(max_complexity, 2), key="max_cx")

        if sq and sq.strip() and searcher is not None:
            hits = searcher.hybrid_search(
                sq.strip(),
                units,
                top_k=int(top_k),
                language=None if lang_pick == "any" else lang_pick,
                unit_type=None if type_pick == "any" else type_pick,
                max_complexity=int(max_cx),
                min_loc=int(min_loc) or None,
            )
            active = []
            if lang_pick != "any":
                active.append(f"language = {lang_pick}")
            if type_pick != "any":
                active.append(f"unit type = {type_pick}")
            if int(max_cx) < max_complexity:
                active.append(f"complexity ≤ {int(max_cx)}")
            if min_loc:
                active.append(f"{int(min_loc)}+ lines")
            st.caption(" · ".join([f"“{sq.strip()}”"] + active + [f"{len(hits)} result(s)"]))
            if not hits:
                st.info("No code unit matched that query with these filters. Try removing a filter or shortening the query.")
            for hit in hits:
                unit = hit.unit
                with st.expander(f"{unit.name} — {unit.file_path}:{unit.start_line} · score {hit.score:.2f}"):
                    st.caption(
                        f"{unit.unit_type} · {unit.language} · {unit.loc} lines · complexity {unit.complexity}"
                    )
                    st.code(unit.code, language=unit.language)
        else:
            st.caption("Ask a question or paste an identifier to search the parsed code units.")

    with t2:
        st.markdown("### Anti-Pattern Detections")
        violations = getattr(st.session_state.health, "violations", [])
        if not violations:
            st.success("No major issues detected!")
        else:
            for issue in violations:
                st.warning(f"**{issue.pattern_name}** ({issue.severity}): {issue.description} in `{issue.code_unit_name}`")

    with t3:
        st.markdown("### Codebase Vector Projection (t-SNE)")
        st.markdown("Visualising dense AI representations of the repository structurally.")
        if st.session_state.evo and st.session_state.evo.get("points"):
            import pandas as pd
            import plotly.express as px
            df = pd.DataFrame(st.session_state.evo["points"])
            fig = px.scatter(
                df, x="x", y="y", color="type",
                hover_name="name", hover_data=["file", "complexity"],
                title="2D Semantic Mapping of Functions/Classes"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No genome map data generated for this repository.")


# ═══════════════════════════════════════════════════════════════════
# 3. SOCIAL PROOF
# ═══════════════════════════════════════════════════════════════════
st.markdown('''
<div class="c-social-proof">
    <p>RUNS ON OPEN SOURCE</p>
    <div class="c-social-logos">
        <span class="c-logo-placeholder">TREE-SITTER AST</span>
        <span class="c-logo-placeholder">BGE EMBEDDINGS</span>
        <span class="c-logo-placeholder">TF-IDF HYBRID</span>
        <span class="c-logo-placeholder">ENDEE</span>
        <span class="c-logo-placeholder">STREAMLIT</span>
    </div>
</div>
''', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# 4. OLD WAY VS NEW WAY
# ═══════════════════════════════════════════════════════════════════
st.markdown('''
<div class="c-section">
    <div class="c-section-title c-heading">There's a Better Way to Read Code</div>
    <div class="c-compare">
        <div class="c-compare-card c-card-old">
            <h3 class="c-heading">❌ The Old Way</h3>
            <ul class="c-compare-list">
                <li>Endless grep and Ctrl+F manual searching</li>
                <li>Staring at undocumented spaghetti legacy code</li>
                <li>Guessing architectural impacts of changes</li>
                <li>Spending hours onboarding to new repositories</li>
            </ul>
        </div>
        <div class="c-compare-card c-card-new">
            <h3 class="c-heading">✅ CodeDNA</h3>
            <ul class="c-compare-list">
                <li>Search codebase by semantic meaning instantly</li>
                <li>Automated anti-pattern and health diagnostics</li>
                <li>Visual vector projection of the entire architecture</li>
                <li>Understand massive repos in under 60 seconds</li>
            </ul>
        </div>
    </div>
</div>
''', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# 5. BENEFITS SECTION
# ═══════════════════════════════════════════════════════════════════
st.markdown('''
<div id="features" class="c-section" style="background:var(--bg); margin:0 -2.5rem; padding:80px 2.5rem;">
    <div class="c-section-title c-heading">Why You'll Love CodeDNA</div>
    <div class="c-benefits">
        <div class="c-benefit-card">
            <div class="c-benefit-icon">🧠</div>
            <div class="c-benefit-title">Semantic Retrieval</div>
            <div class="c-benefit-desc">No more regex. Ask "where is authentication handled?" and get exact matches using advanced sentence-transformer vectors.</div>
        </div>
        <div class="c-benefit-card">
            <div class="c-benefit-icon">🏥</div>
            <div class="c-benefit-title">Instant Health Grading</div>
            <div class="c-benefit-desc">Detect code smells, monolithic functions, and poor documentation instantly through vector similarity anti-patterns.</div>
        </div>
        <div class="c-benefit-card">
            <div class="c-benefit-icon">🌐</div>
            <div class="c-benefit-title">Cross-Language Support</div>
            <div class="c-benefit-desc">Write in Python, JS/TS, or Java? Our AST engine normalizes logic across languages natively.</div>
        </div>
    </div>
</div>
''', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# 6. HOW IT WORKS
# ═══════════════════════════════════════════════════════════════════
st.markdown('''
<div id="how-it-works" class="c-section">
    <div class="c-section-title c-heading">How It Works</div>
    <div class="c-steps">
        <div class="c-step">
            <div class="c-step-num c-heading">1</div>
            <div class="c-step-title">Clone & Parse</div>
            <div class="c-step-desc">Provide a GitHub URL. We clone it locally and extract functions and classes via Tree-Sitter AST.</div>
        </div>
        <div class="c-step">
            <div class="c-step-num c-heading">2</div>
            <div class="c-step-title">Embed & Index</div>
            <div class="c-step-desc">AI generates 384-dimensional dense vectors and TF-IDF sparse vectors, and indexes them in-process.</div>
        </div>
        <div class="c-step">
            <div class="c-step-num c-heading">3</div>
            <div class="c-step-title">Query & Visualize</div>
            <div class="c-step-desc">Instantly query the DB for meaning, generate health reports, and explore 2D t-SNE visual projections.</div>
        </div>
    </div>
</div>
''', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# 9. FAQ SECTION
# ═══════════════════════════════════════════════════════════════════
st.markdown('<div id="faq" class="c-section"><div class="c-section-title c-heading">Frequently Asked Questions</div>', unsafe_allow_html=True)
for q, a in [
    ("Is this right for me?", "If you regularly join new projects or deal with large undocumented codebases, CodeDNA will save you hours of tracing function calls."),
    ("How long does it take?", "Parsing and embedding takes about 30 seconds for a small repo (under 100 files) and a few minutes for massive codebases."),
    ("Do I need experience?", "No experience needed! Paste a URL, and we abstract away the embeddings, vector database, and search mechanics."),
    ("Is my code stored on your servers?", "No. The repository is downloaded to a temporary directory, parsed and indexed in memory, and nothing is kept after the analysis finishes."),
    ("Can I integrate it?", "Yes. CodeDNA is open source and built on Endee, so it is easy to fork and wire into CI/CD pipelines."),
]:
    with st.expander(q): st.write(a)
st.markdown('</div>', unsafe_allow_html=True)




# ═══════════════════════════════════════════════════════════════════
# 11. FOOTER
# ═══════════════════════════════════════════════════════════════════
st.markdown(f'''
<div class="c-footer">
    <div>
        <span class="c-heading" style="font-size:1.2rem;color:var(--text-main);margin-right:8px;">🧬 CodeDNA</span>
        <span>© 2026. All rights reserved.</span>
    </div>
    <div class="c-footer-links">
        <a href="#">Privacy Policy</a>
        <a href="#">Terms of Service</a>
        <a href="https://github.com/thevikramrajput/endee">GitHub</a>
        <a href="#">Contact</a>
    </div>
</div>
''', unsafe_allow_html=True)
