# file: mistral_loops.py
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional, Tuple
import json, uuid, re, os, time, math

# ---------- LLM ADAPTERS ----------
class LLM:
    def generate(self, prompt: str) -> str:
        raise NotImplementedError

class OllamaLLM(LLM):
    def __init__(self, model: str = "mistral", options: Optional[Dict[str, Any]] = None):
        self.model = model
        self.options = options or {}

    def generate(self, prompt: str) -> str:
        import requests
        payload = {"model": self.model, "prompt": prompt, "stream": False}
        if self.options: payload["options"] = self.options
        r = requests.post("http://localhost:11434/api/generate", json=payload, timeout=120)
        r.raise_for_status()
        return r.json()["response"].strip()

# ---------- PROMPTS ----------
CREATOR_TMPL = """You are the Creator. Goal: {goal}
Constraints: {constraints}

Write a single draft. No preamble. Stay within length."""
CRITIC_TMPL = """You are the {critic_name}. Evaluate the DRAFT using this rubric:

{rubric}

DRAFT:
```
{draft}
```

Return ONLY strict JSON:
{{
  "vibe_score": float,    // 0..1 overall according to your rubric
  "strengths": [string],
  "issues": [string],
  "edits": [string]
}}
If you cannot follow the rubric, still return valid JSON with your best effort. No markdown fences, no prose."""
REFINER_TMPL = """You are the Refiner. Improve the DRAFT using the combined CRITIC JSON (which already merges multiple critics).
Preserve the goal and constraints. Do not get longer than before unless asked.

DRAFT:
```
{draft}
```

COMBINED CRITIC JSON:
```
{critic_json}
```

Produce only the revised draft. No explanations."""

# ---------- DATA STRUCTURES ----------
@dataclass
class Critique:
    vibe_score: float
    strengths: List[str]
    issues: List[str]
    edits: List[str]
    meta: Optional[Dict[str, Any]] = None  # e.g., {"critic":"Style"}

@dataclass
class Iteration:
    iter: int
    draft: str
    critique: Critique

@dataclass
class LoopState:
    id: str
    goal: str
    constraints: Dict[str, Any]
    history: List[Iteration]
    best_so_far: Optional[Dict[str, Any]]

# ---------- PERSISTENCE ----------
RUNS_DIR = "runs"
def ensure_runs_dir(): os.makedirs(RUNS_DIR, exist_ok=True)
def save_state(state: LoopState) -> str:
    ensure_runs_dir()
    path = os.path.join(RUNS_DIR, f"{state.id}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(state), f, ensure_ascii=False, indent=2)
    return path
def list_runs(limit: int = 50) -> List[str]:
    ensure_runs_dir()
    files = [os.path.join(RUNS_DIR, f) for f in os.listdir(RUNS_DIR) if f.endswith(".json")]
    files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return files[:limit]
def load_state(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

# ---------- JSON HELPERS ----------
JSON_BLOCK = re.compile(r"\{.*\}", re.S)
def parse_json_loose(s: str) -> Dict[str, Any]:
    m = JSON_BLOCK.search(s)
    if not m: raise ValueError("No JSON found")
    return json.loads(m.group(0))

def clamp(x: float, lo=0.0, hi=1.0) -> float:
    try:
        return max(lo, min(hi, float(x)))
    except Exception:
        return 0.0

# ---------- AGENTS ----------
class Creator:
    def __init__(self, llm: LLM): self.llm = llm
    def __call__(self, goal: str, constraints: Dict[str, Any]) -> str:
        prompt = CREATOR_TMPL.format(goal=goal, constraints=json.dumps(constraints))
        return self.llm.generate(prompt)

class RobustCritic:
    """
    A reusable critic with a named rubric.
    Implements auto-retry to coerce valid JSON.
    """
    def __init__(self, llm: LLM, critic_name: str, rubric: str, max_retries: int = 3):
        self.llm = llm
        self.critic_name = critic_name
        self.rubric = rubric
        self.max_retries = max_retries

    def _format_prompt(self, draft: str) -> str:
        return CRITIC_TMPL.format(critic_name=self.critic_name, rubric=self.rubric, draft=draft)

    def _repair_prompt(self, bad_output: str) -> str:
        return f"""Reformat the following into STRICT JSON only (no code fences, no comments, no text). If fields are missing, infer sensible defaults.

RAW:
{bad_output}

Return ONLY JSON with keys: "vibe_score", "strengths", "issues", "edits"."""

    def __call__(self, draft: str) -> Critique:
        attempts = 0
        last_err = None
        text = self.llm.generate(self._format_prompt(draft))
        while attempts < self.max_retries:
            try:
                data = parse_json_loose(text)
                return Critique(
                    vibe_score=clamp(data.get("vibe_score", 0.0)),
                    strengths=list(data.get("strengths", [])),
                    issues=list(data.get("issues", [])),
                    edits=list(data.get("edits", [])),
                    meta={"critic": self.critic_name}
                )
            except Exception as e:
                last_err = e
                # Try a repair pass
                text = self.llm.generate(self._repair_prompt(text))
                attempts += 1
        # If still broken, degrade gracefully
        return Critique(
            vibe_score=0.0,
            strengths=[],
            issues=[f"{self.critic_name} could not produce valid JSON: {last_err}"],
            edits=[],
            meta={"critic": self.critic_name, "error": True}
        )

class EnsembleCritic:
    """
    Combine multiple critics with weights and merge feedback.
    score = normalized weighted mean; lists are merged (unique, stable order).
    """
    def __init__(self, critics: List[Tuple[RobustCritic, float]]):
        # critics: List of (critic_instance, weight)
        self.critics = critics

    def __call__(self, draft: str) -> Critique:
        parts: List[Critique] = []
        total_w = sum(max(0.0, w) for _, w in self.critics) or 1.0
        for critic, _ in self.critics:
            parts.append(critic(draft))

        # Weighted score
        score = 0.0
        for (critic, w), part in zip(self.critics, parts):
            score += max(0.0, w) * clamp(part.vibe_score)
        score /= total_w

        # Merge lists with stable de-dup
        def merge_unique(seqs: List[List[str]]) -> List[str]:
            seen, out = set(), []
            for seq in seqs:
                for item in seq:
                    if item not in seen:
                        seen.add(item); out.append(item)
            return out

        strengths = merge_unique([p.strengths for p in parts])
        issues    = merge_unique([p.issues    for p in parts])
        edits     = merge_unique([p.edits     for p in parts])

        meta = {
            "ensemble": [
                {"critic": p.meta.get("critic"), "vibe_score": p.vibe_score}
                for p in parts
            ]
        }
        return Critique(vibe_score=clamp(score), strengths=strengths, issues=issues, edits=edits, meta=meta)

class Refiner:
    def __init__(self, llm: LLM): self.llm = llm
    def __call__(self, draft: str, critic: Critique) -> str:
        prompt = REFINER_TMPL.format(draft=draft, critic_json=json.dumps(asdict(critic)))
        return self.llm.generate(prompt)

# ---------- LOOP ORCHESTRATOR ----------
class MistralLoop:
    def __init__(self, creator: Creator, critic, refiner: Refiner,
                 threshold: float = 0.85, max_iters: int = 5):
        self.creator, self.critic, self.refiner = creator, critic, refiner
        self.threshold, self.max_iters = threshold, max_iters

    def run(self, goal: str, constraints: Dict[str, Any]) -> LoopState:
        state = LoopState(
            id=str(uuid.uuid4()), goal=goal, constraints=constraints,
            history=[], best_so_far=None
        )
        draft = self.creator(goal, constraints)
        for t in range(1, self.max_iters + 1):
            critique = self.critic(draft)  # may be ensemble
            state.history.append(Iteration(iter=t, draft=draft, critique=critique))

            if (not state.best_so_far) or (critique.vibe_score > state.best_so_far["vibe_score"]):
                state.best_so_far = {"iter": t, "vibe_score": critique.vibe_score, "draft": draft}

            if critique.vibe_score >= self.threshold:
                break

            draft = self.refiner(draft, critique)

        save_state(state)
        return state

# ---------- Stock rubrics you can reuse ----------
STYLE_RUBRIC = """Score for: tone consistency, rhythm, specificity, and punch.
Guidelines:
- Prefer concise, concrete phrasing over fluff.
- Maintain target tone (e.g., witty, skeptical, executive).
- Penalize clichés, generic claims, and meandering intros.
Scoring: 0=off-brief, 0.5=mixed, 0.75=strong, 0.9+=publishable."""

SUBSTANCE_RUBRIC = """Score for: clarity of argument, actionable takeaways, and structure.
Guidelines:
- Lead with a clear point; support with 1–2 concrete specifics or metrics.
- Each paragraph should advance the argument; no filler.
- End with a crisp next step or implication.
Scoring: 0=off-brief, 0.5=mixed, 0.75=strong, 0.9+=publishable."""

# ---------- MAIN (optional CLI demo) ----------
if __name__ == "__main__":
    llm = OllamaLLM(model=os.getenv("MISTRAL_MODEL", "mistral"))
    creator = Creator(llm)
    style = RobustCritic(llm, critic_name="Style Critic", rubric=STYLE_RUBRIC)
    substance = RobustCritic(llm, critic_name="Substance Critic", rubric=SUBSTANCE_RUBRIC)
    ensemble = EnsembleCritic([(style, 0.5), (substance, 0.5)])
    refiner = Refiner(llm)

    loop = MistralLoop(creator, ensemble, refiner, threshold=0.86, max_iters=4)

    goal = "Write a 120-word intro on agentic AI for CIOs: witty, skeptical, practical."
    constraints = {"tone": "witty, skeptical, executive", "length_words": [100, 140]}
    state = loop.run(goal, constraints)

    print("\n=== Best Draft (iter {iter}, score {score:.2f}) ===".format(
        iter=state.best_so_far["iter"], score=state.best_so_far["vibe_score"]))
    print(state.best_so_far["draft"])
    print(f"\nSaved run: runs/{state.id}.json")
