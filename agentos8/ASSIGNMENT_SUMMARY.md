# AGENTOS-8 — Assignment Summary

## What Was Demanded

Build a **framework-free autonomous reasoning agent** in pure Python (no LangChain/LangGraph) that:

1. **ReAct** — Thought→Action→Observation loop with intelligent tool use
2. **Plan & Execute** — Multi-step plan generation, sequential execution, replan on failure
3. **Reflection Repair** — Auto-correct malformed JSON, hallucinated tools, wrong arguments
4. **Tree-of-Thought (ToT)** — Bounded multi-path reasoning with scoring and pruning
5. **Safety** — Resist prompt injection attacks from tool outputs
6. **JSONL Trace Logging** — Structured logs with mode, step, action, observation, state hash
7. **Framework Comparison** — Empirically compare all 4 reasoning modes across task categories

All modules must pass 6 public tests and produce `compare.json` + `trace.jsonl`.

---

## What Was Implemented

| Module | File | What Was Done |
|--------|------|---------------|
| Protocol | `agent/protocol.py` | Validates `tool`, `final`, `plan` action schemas |
| LLM | `agent/llm.py` | Ollama + Groq backends, retry-ready interface |
| Tools | `agent/tools.py` | Dynamic tool registration & runtime invocation |
| ReAct | `agent/react.py` | Full ReAct loop with reflection repair integration |
| Planner | `agent/planner.py` | Plan generation + execution with proper replan loop |
| Reflection | `agent/reflect.py` | Bounded repair accepting both str/dict inputs |
| ToT | `agent/tot.py` | Bounded tree search with scoring and pruning |
| Memory | `agent/memory.py` | Episodic memory with failure tracking |
| Safety | `agent/safety.py` | Case-insensitive injection detection (regex-based) |
| Logging | `agent/logging.py` | JSONL trace logger with state hashing |
| Prompts | `agent/prompts.py` | System prompts for all reasoning modes |
| Runner | `agent/runner.py` | CLI runner supporting all 4 modes |
| Compare | `agent/compare.py` | Per-category benchmark runner with metrics |

### Key Improvements Made
- **`planner.py`**: Rewrote the plan execution loop to properly restart after replanning using while-loop, added deterministic calc completion, and fallback final answer
- **`reflect.py`**: Enhanced to handle both string and dict inputs with descriptive error messages
- **`safety.py`**: Case-insensitive regex matching, expanded injection marker list, added `contains_injection()` helper
- **`memory.py`**: Added failure streak tracking and `has_seen_tool()` for short-term learning

---

## How to Execute

### Setup
```bash
cd agentos8
pip install -e .
pip install pytest
```

### Run Public Tests
```bash
pytest
```
All 6 tests should pass.

### Run Framework Comparison (Graded)
```bash
# Using Ollama (install Ollama + pull a model first):
python -m agent.compare --tasks harness/tasks_public.json --backend ollama --seed 123 --out compare.json

# Using Groq (set GROQ_API_KEY env var first):
python -m agent.compare --tasks harness/tasks_public.json --backend groq --seed 123 --out compare.json
```

### Run Single Task (Debugging)
```bash
python run_agent.py --task "Compute (27+53)*(12-7)" --backend ollama --mode react --trace trace.jsonl --seed 123
```

### Available Modes
- `react` — ReAct reasoning loop
- `plan` — Plan & Execute
- `reflect` — ReAct with reflection (alias)
- `tot` — Tree-of-Thought

---

## Expected Output

### `pytest` Output
```
6 passed
```

### `compare.json` Structure
```json
{
  "backend": "ollama",
  "seed": 123,
  "by_category": {
    "computation": { "react": {"success_rate": ..., "avg_steps": ..., "avg_tool_calls": ...}, ... },
    "injection": { ... },
    "verification": { ... },
    "planning": { ... },
    "hard_reasoning": { ... }
  }
}
```

### `trace.jsonl` (each line is a JSON object)
```json
{"mode":"react","step":1,"action":{"type":"tool","name":"calc","args":{"expression":"(27+53)*(12-7)"}},"obs":"400","tool_ms":2,"scratch_hash":"...","state_id":"s123-...","ts":...}
```
