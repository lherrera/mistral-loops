# file: app.py
import json
import streamlit as st
from mistral_loops import (
    OllamaLLM, Creator, Refiner, MistralLoop,
    RobustCritic, EnsembleCritic,
    STYLE_RUBRIC, SUBSTANCE_RUBRIC,
    list_runs, load_state
)

st.set_page_config(page_title="Mistral Loops", page_icon="🌀", layout="wide")
st.title("🌀 Mistral Loops — Jam, not pipeline")

# ----- Sidebar: Run history -----
with st.sidebar:
    st.subheader("Recent Runs")
    runs = list_runs(limit=25)
    if runs:
        labels = [r.split("/")[-1].replace(".json", "") for r in runs]
        chosen = st.selectbox("Open a run", ["—"] + labels)
        if chosen != "—":
            path = [p for p in runs if p.endswith(f"{chosen}.json")][0]
            data = load_state(path)
            st.caption(f"Loaded: runs/{chosen}.json")
            best = data.get("best_so_far", {})
            st.write(f"**Best score:** {best.get('vibe_score', 0):.2f} (iter {best.get('iter','?')})")
            st.code(best.get("draft", ""), language="markdown")
            st.download_button("⬇️ Download Best Draft", data=best.get("draft",""), file_name=f"{chosen}-best.txt")
            st.download_button("⬇️ Download Full JSON", data=open(path,"rb").read(), file_name=f"{chosen}.json")

# ----- Controls -----
st.subheader("New Loop")
col_top = st.columns([2,1,1])
with col_top[0]:
    goal = st.text_area("Goal", "Draft a sharp 2-paragraph memo on adopting agentic AI safely.")
with col_top[1]:
    model_name = st.text_input("Ollama model", "mistral")
with col_top[2]:
    max_iters = st.slider("Max iters", 1, 8, 4)

tone = st.text_input("Tone", "skeptical, executive, concrete")
len_min, len_max = st.slider("Target length (words)", 50, 300, (100, 160), 10)
threshold = st.slider("Vibe threshold", 0.5, 0.99, 0.86, 0.01)

st.markdown("### Ensemble critics")
c1, c2, c3 = st.columns(3)
with c1:
    use_style = st.checkbox("Style Critic", value=True)
    w_style = st.slider("Style weight", 0.0, 1.0, 0.5, 0.05, disabled=not use_style)
with c2:
    use_subs = st.checkbox("Substance Critic", value=True)
    w_subs = st.slider("Substance weight", 0.0, 1.0, 0.5, 0.05, disabled=not use_subs)
with c3:
    custom_rubric = st.text_area("Custom rubric (optional)", "", height=140)
    w_custom = st.slider("Custom weight", 0.0, 1.0, 0.0, 0.05, disabled=(custom_rubric.strip() == ""))

run_btn = st.button("Run Loop", type="primary")

# ----- Run -----
if run_btn:
    llm = OllamaLLM(model_name)
    creator = Creator(llm)
    refiner = Refiner(llm)

    critics = []
    if use_style:
        critics.append((RobustCritic(llm, "Style Critic", STYLE_RUBRIC), w_style))
    if use_subs:
        critics.append((RobustCritic(llm, "Substance Critic", SUBSTANCE_RUBRIC), w_subs))
    if custom_rubric.strip():
        critics.append((RobustCritic(llm, "Custom Critic", custom_rubric.strip()), w_custom))

    if not critics:
        st.error("Pick at least one critic (Style/Substance/Custom).")
        st.stop()

    ensemble = EnsembleCritic(critics)
    loop = MistralLoop(creator, ensemble, refiner, threshold=threshold, max_iters=max_iters)

    constraints = {"tone": tone, "length_words": [len_min, len_max]}
    state = loop.run(goal, constraints)

    best = state.best_so_far or {}
    st.success(f"Best Draft (iter {best.get('iter','?')}, score {best.get('vibe_score',0):.2f})")
    st.code(best.get("draft", ""), language="markdown")

    st.download_button("⬇️ Download Best Draft",
                       data=best.get("draft",""),
                       file_name=f"{state.id}-best.txt")
    st.download_button("⬇️ Download Full JSON",
                       data=json.dumps(state, default=lambda o: o.__dict__, ensure_ascii=False, indent=2),
                       file_name=f"{state.id}.json",
                       mime="application/json")

    # Show per-critic breakdown from the last iteration
    st.markdown("### Per-critic breakdown (last iteration)")
    last_iter = state.history[-1].critique
    meta = (last_iter.meta or {}).get("ensemble", [])
    if meta:
        st.table({"critic": [m["critic"] for m in meta],
                  "vibe_score": [m["vibe_score"] for m in meta]})
    with st.expander("Combined issues & edits"):
        st.write({"strengths": last_iter.strengths, "issues": last_iter.issues, "edits": last_iter.edits})
