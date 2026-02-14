from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List

@dataclass
class Memory:
    episodic: List[Dict[str, Any]] = field(default_factory=list)
    _failure_count: int = field(default=0, repr=False)

    def add(self, event: Dict[str, Any]) -> None:
        self.episodic.append(event)
        # Track repeated failures for short-term learning
        obs = str(event.get("obs", ""))
        if obs.startswith("[tool_error]") or "FAILED" in obs.upper():
            self._failure_count += 1
        else:
            self._failure_count = max(0, self._failure_count - 1)

    def recent(self, k: int = 6) -> List[Dict[str, Any]]:
        return self.episodic[-k:]

    @property
    def failure_streak(self) -> int:
        """Return current consecutive failure count."""
        return self._failure_count

    def has_seen_tool(self, tool_name: str) -> bool:
        """Check if the agent has already used a specific tool."""
        return any(
            (e.get("action") or {}).get("name") == tool_name
            for e in self.episodic
        )
