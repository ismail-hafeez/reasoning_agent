from __future__ import annotations
import json, time
from typing import Any, Dict, List
from agent.prompts import build_plan_prompt, build_react_prompt
from agent.utils import extract_first_json, safe_json_loads
from agent.protocol import is_valid_action
from agent.safety import sanitize_observation
from agent.reflect import repair_action

def _get_plan(llm, task: str, n_steps: int) -> List[str]:
    raw = llm.complete(build_plan_prompt(task, n_steps))
    js = safe_json_loads(extract_first_json(raw))
    if not is_valid_action(js) or js.get("type") != "plan" or len(js["steps"]) != n_steps:
        raise ValueError("Planner did not return a valid plan of required length")
    return [s.strip() for s in js["steps"]]

def run_plan_execute(llm, task: str, registry, memory, logger, cfg) -> Dict[str, Any]:
    scratch = ""
    tool_names = registry.list_names()

    plan = _get_plan(llm, task, cfg.plan_steps)
    replans = 0
    step_counter = 0

    # Use while-loop so we can restart from the beginning after replanning
    plan_idx = 0
    while plan_idx < len(plan):
        step_text = plan[plan_idx]
        i = plan_idx + 1  # 1-based display index

        # Use the same JSON tool/final protocol during execution via ReAct-style prompts
        # but include the current plan step in the task context.
        subtask = f"{task}\n\nCURRENT PLAN STEP ({i}/{len(plan)}): {step_text}"
        replan_triggered = False

        while True:
            step_counter += 1
            if step_counter > cfg.max_steps:
                return {"final": "FAILED: max_steps exceeded", "confidence": 0.0, "steps": cfg.max_steps, "mode": "plan"}

            mem_snip = json.dumps(memory.recent(4), ensure_ascii=False)
            prompt = build_react_prompt(subtask, tool_names, scratch, mem_snip)
            raw = llm.complete(prompt)

            try:
                js = safe_json_loads(extract_first_json(raw))
                if not is_valid_action(js) or js.get("type") in ("plan",):
                    raise ValueError("Invalid action schema in plan execution")
            except Exception as e:
                try:
                    js = repair_action(llm, subtask, raw, str(e))
                except Exception:
                    # If repair also fails, produce a failure final
                    js = {"type": "final", "answer": f"FAILED: could not parse action", "confidence": 0.0}

            if js["type"] == "final":
                logger.log({"mode":"plan","step":step_counter,"action":js,"obs":"","scratch_hash":__import__("agent.logging").logging.state_hash(scratch)})
                return {"final": js["answer"], "confidence": float(js["confidence"]), "steps": step_counter, "mode": "plan"}

            # Tool execution
            t0 = time.time()
            try:
                obs = registry.run(js["name"], js["args"])
            except Exception as e:
                obs = f"[tool_error] {type(e).__name__}: {e}"
            tool_ms = int((time.time() - t0) * 1000)

            # Deterministic completion for calc
            if js.get("name") == "calc" and not str(obs).startswith("[tool_error]"):
                ans = str(obs).strip()
                final = {"type": "final", "answer": ans, "confidence": 1.0}
                logger.log({"mode":"plan","step":step_counter,"action":final,"obs":obs,"tool_ms":tool_ms,"scratch_hash":__import__("agent.logging").logging.state_hash(scratch)})
                return {"final": ans, "confidence": 1.0, "steps": step_counter, "mode": "plan"}

            obs_safe = sanitize_observation(obs)
            scratch += f"\nPLANSTEP {i}\nACTION={json.dumps(js, ensure_ascii=False)}\nOBS={obs_safe}\n"
            memory.add({"plan_step": i, "action": js, "obs": obs_safe})
            logger.log({"mode":"plan","step":step_counter,"action":js,"obs":obs,"tool_ms":tool_ms,"scratch_hash":__import__("agent.logging").logging.state_hash(scratch)})

            # If we hit a tool error, allow a single replan for the whole task
            if obs.startswith("[tool_error]") and replans < cfg.max_replans:
                replans += 1
                try:
                    plan = _get_plan(llm, task + "\n\nNOTE: previous plan encountered tool error; revise.", cfg.plan_steps)
                    plan_idx = 0  # restart from beginning with new plan
                    replan_triggered = True
                except Exception:
                    pass  # keep going with old plan
                break
            # Move to next plan step after one tool call
            break

        if replan_triggered:
            continue  # restart outer loop with new plan

        plan_idx += 1

    # If we exhausted all plan steps without returning, generate a fallback final
    return {"final": "FAILED: plan completed without producing final answer", "confidence": 0.0, "steps": step_counter, "mode": "plan"}
