# Mistral Loops

Jam sessions for LLMs: Creator → Ensemble Critics → Refiner, with word-count guardrail + stability penalty.
- UI: Streamlit
- Inference: Ollama (Mistral)
- Storage: JSON run logs in `runs/`

## Quickstart
ollama pull mistral && ollama serve
uv run --with streamlit --with requests streamlit run app.py
