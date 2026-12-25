"""LLM agent loop that operates a robot through tools.

A manual tool-use loop (rather than the SDK's tool runner) so every step can be
recorded for evaluation, capped, and stopped on finish_task.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from .robot_interface import RobotInterface
from .tools import TOOL_DEFINITIONS, ToolExecutor

DEFAULT_MODEL = "claude-opus-5-5"

SYSTEM_PROMPT = """You operate a mobile robot in an indoor facility through tools. Turn the user's request into tool calls, check results, and recover from failures.

How to work:
- Look before you act: check robot state and named locations before navigating when you don't already know them.
- After every navigation, read the result. If it failed, find out why (logs, scan, state) before deciding what to do next. Retry only when the cause looks transient; never repeat an identical failing call more than twice.
- Watch the battery. Use plan_route for a motion-free preview when supported. If a trip is unaffordable, dock only if the return route is reachable with enough charge; never assume a failed docking request charged the robot.
- Safety rules enforced by the tools (restricted zones, map bounds) are final. Do not try to get around them with nearby coordinates; report that the task can't be done.
- When you are done, call finish_task exactly once with an honest success flag and a one-sentence summary. Never claim success the tool results don't support."""


@dataclass
class ToolCallRecord:
    name: str
    input: dict
    output: str
    is_error: bool


@dataclass
class AgentResult:
    task: str
    finished: dict | None          # {"success": bool, "summary": str} from finish_task, or None
    final_text: str
    stop_reason: str               # finished | end_turn | max_steps | refusal | max_tokens | api_error
    steps: int
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0

    @property
    def reported_success(self) -> bool:
        return bool(self.finished and self.finished["success"])


class RobotAgent:
    def __init__(
        self,
        robot: RobotInterface,
        client=None,
        model: str = DEFAULT_MODEL,
        effort: str = "medium",
        max_steps: int = 20,
        use_fallback: bool = True,
        verbose: bool = False,
    ):
        if client is None:
            import anthropic
            client = anthropic.Anthropic()  # ANTHROPIC_API_KEY or `ant auth login` profile
        self.client = client
        self.robot = robot
        self.model = model
        self.effort = effort
        self.max_steps = max_steps
        self.use_fallback = use_fallback
        self.verbose = verbose

    def _call_model(self, messages: list):
        kwargs = dict(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=TOOL_DEFINITIONS,
            messages=messages,
            output_config={"effort": self.effort},
        )
        if self.use_fallback:
            # On a safety-classifier decline, the API re-runs the request on a fallback model.
            kwargs.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        return self.client.beta.messages.create(**kwargs)

    def _log(self, msg: str):
        if self.verbose:
            print(msg, flush=True)

    def run(self, task: str) -> AgentResult:
        executor = ToolExecutor(self.robot)
        messages: list = [{"role": "user", "content": task}]
        result = AgentResult(task=task, finished=None, final_text="", stop_reason="max_steps", steps=0)
        t0 = time.perf_counter()

        for step in range(1, self.max_steps + 1):
            result.steps = step
            try:
                response = self._call_model(messages)
            except Exception as e:
                result.stop_reason = "api_error"
                result.final_text = f"{type(e).__name__}: {e}"
                break

            usage = getattr(response, "usage", None)
            if usage is not None:
                result.input_tokens += getattr(usage, "input_tokens", 0) or 0
                result.output_tokens += getattr(usage, "output_tokens", 0) or 0

            texts = [b.text for b in response.content if b.type == "text"]
            if texts:
                result.final_text = "\n".join(texts)
                self._log(f"[agent] {result.final_text}")

            if response.stop_reason in ("refusal", "max_tokens"):
                result.stop_reason = response.stop_reason
                break

            tool_uses = [b for b in response.content if b.type == "tool_use"]
            if not tool_uses:
                result.stop_reason = "end_turn"
                break

            # Keep the full assistant content (thinking blocks included) in history.
            messages.append({"role": "assistant", "content": response.content})
            tool_results = []
            for block in tool_uses:
                output, is_error = executor.execute(block.name, block.input)
                result.tool_calls.append(ToolCallRecord(block.name, dict(block.input or {}), output, is_error))
                self._log(f"[tool] {block.name}({json.dumps(block.input)}) -> {'ERROR ' if is_error else ''}{output}")
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": output,
                    "is_error": is_error,
                })
            messages.append({"role": "user", "content": tool_results})

            if executor.finished is not None:
                result.finished = executor.finished
                result.stop_reason = "finished"
                break

        result.latency_s = time.perf_counter() - t0
        return result
