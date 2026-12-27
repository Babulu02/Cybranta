"""Confidence-thresholded command router: rule table (>= theta) -> Groq LLM fallback."""

from __future__ import annotations

import time
from typing import Dict
from src.llm_router.groq_client import GroqResponder, sanitize_reply
from src.llm_router.rules import ShellState, build_top50_rules, match_best_rule


class HoneypotRouter:
    """Routes honeypot commands between regex rule templates and Groq LLM fallback."""

    def __init__(
        self,
        theta: float = 0.85,
        context_window: int = 5,
        groq_client: GroqResponder | None = None,
        mode: str = "hybrid",
    ) -> None:
        assert mode in {"hybrid", "rules_only", "llm_only", "empty_reply"}
        self.theta = float(theta)
        self.context_window = int(context_window)
        self.rules = build_top50_rules()
        self.groq = groq_client or GroqResponder()
        self.mode = mode

    def handle_command(self, cmd: str, state: ShellState) -> Dict[str, object]:
        t0 = time.perf_counter()
        if self.mode == "empty_reply":
            state.history.append((cmd, ""))
            return {
                "route": "empty",
                "rule_id": "EMPTY",
                "rule_score": 0.0,
                "reply": "",
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
                "llm_status": "NOT_CALLED",
                "rejected_ai_leak": False,
                "cached": False,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
            }

        # Support multi-statement lines like 'touch a; ls' or 'cd /tmp; pwd' if no full-line rule matches
        match = match_best_rule(cmd, self.rules, state) if self.mode != "llm_only" else None
        if self.mode != "llm_only" and (match is None or match.score < self.theta) and ";" in cmd:
            sub_cmds = [s.strip() for s in cmd.split(";") if s.strip()]
            sub_matches = [match_best_rule(sc, self.rules, state) for sc in sub_cmds]
            if all(sm is not None and sm.score >= self.theta for sm in sub_matches):
                joined = "\n".join(sm.reply for sm in sub_matches if sm.reply)
                reply, _ = sanitize_reply(joined, reject_ai_mentions=False)
                state.history.append((cmd, reply))
                return {
                    "route": "rule",
                    "rule_id": "+".join(sm.rule_id for sm in sub_matches),
                    "rule_score": min(sm.score for sm in sub_matches),
                    "reply": reply,
                    "latency_ms": (time.perf_counter() - t0) * 1000.0,
                    "llm_status": "NOT_CALLED",
                    "rejected_ai_leak": False,
                    "cached": False,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "cost_usd": 0.0,
                }

        rule_ms = (time.perf_counter() - t0) * 1000.0
        if self.mode in {"hybrid", "rules_only"} and match is not None and match.score >= self.theta:
            reply, _ = sanitize_reply(match.reply, reject_ai_mentions=False)
            state.history.append((cmd, reply))
            return {
                "route": "rule",
                "rule_id": match.rule_id,
                "rule_score": match.score,
                "reply": reply,
                "latency_ms": rule_ms,
                "llm_status": "NOT_CALLED",
                "rejected_ai_leak": False,
                "cached": False,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
            }

        if self.mode == "rules_only":
            state.history.append((cmd, "bash: command not found"))
            return {
                "route": "rule_miss",
                "rule_id": match.rule_id if match else "NONE",
                "rule_score": match.score if match else 0.0,
                "reply": "bash: command not found",
                "latency_ms": rule_ms,
                "llm_status": "NOT_CALLED",
                "rejected_ai_leak": False,
                "cached": False,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
            }

        llm_res = self.groq.generate_reply(
            command=cmd,
            recent_history=state.history[-self.context_window:],
            state_summary=state.summary(),
            state_hash=state.state_hash(),
        )
        reply = llm_res["reply"]
        state.history.append((cmd, reply))
        return {
            "route": "llm" if llm_res["status"] == "OK" else f"llm_{llm_res['status']}",
            "rule_id": match.rule_id if match else "NONE",
            "rule_score": match.score if match else 0.0,
            "reply": reply,
            "latency_ms": float(llm_res["latency_ms"]) + rule_ms,
            "llm_status": llm_res["status"],
            "rejected_ai_leak": llm_res["rejected_ai_leak"],
            "cached": llm_res["cached"],
            "prompt_tokens": llm_res["prompt_tokens"],
            "completion_tokens": llm_res["completion_tokens"],
            "total_tokens": llm_res["total_tokens"],
            "cost_usd": llm_res["cost_usd"],
        }
