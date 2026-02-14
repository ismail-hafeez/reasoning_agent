from __future__ import annotations
from agent.prompts import build_reflection_prompt
from agent.utils import extract_first_json, safe_json_loads
from agent.protocol import is_valid_action

def repair_action(llm, task: str, last_output, error: str):
    """
    Attempt to repair an invalid action via the LLM reflection prompt.
    Returns a valid action dict (tool or final), or raises ValueError.
    Accepts last_output as str or dict (converts dict to str for prompt).
    """
    last_str = last_output if isinstance(last_output, str) else str(last_output)
    prompt = build_reflection_prompt(task, last_str, error)

    try:
        raw = llm.complete(prompt)
        js_str = extract_first_json(raw)
        js = safe_json_loads(js_str)
    except Exception as e:
        raise ValueError(f"Reflection failed to produce valid JSON: {e}") from e

    if not isinstance(js, dict):
        raise ValueError("Reflection did not return a dict")

    if js.get("type") == "plan":
        raise ValueError("Reflection returned a plan action, expected tool/final")

    if is_valid_action(js):
        return js

    raise ValueError("Reflection did not return a valid tool/final action")
