from __future__ import annotations

import json
import logging
import os
import re
import time
from abc import ABC, abstractmethod

from dotenv import load_dotenv

from .state import PlatformState, AgentStatus

load_dotenv()

logger = logging.getLogger(__name__)

ANTHROPIC_MODEL = "claude-sonnet-4-20250514"
MAX_TOKENS  = 2048   # keep responses shorter so qwen2.5 finishes faster
MAX_RETRIES = 3
MAX_TURNS   = 3      # limit tool-use rounds so it doesn't loop forever


# ── Client factory ────────────────────────────────────────────────

def _make_client(api_key: str = "", backend: str = ""):
    backend = (backend or os.getenv("LLM_BACKEND", "anthropic")).lower()
    if backend == "ollama":
        return _OllamaClient()
    if backend == "groq":
        return _GroqClient(api_key=api_key)
    import anthropic
    return anthropic.Anthropic(api_key=api_key)


# ── Ollama client ─────────────────────────────────────────────────

class _OllamaClient:
    """
    Wraps langchain_ollama.ChatOllama behind the same .messages.create()
    interface as the Anthropic SDK so BaseAgent works identically for both.
    """

    def __init__(self):
        from langchain_ollama import ChatOllama

        self.model       = os.getenv("OLLAMA_MODEL", "qwen2.5")
        self.base_url    = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.temperature = float(os.getenv("OLLAMA_TEMPERATURE", "0.2"))

        self._llm = ChatOllama(
            model=self.model,
            base_url=self.base_url,
            temperature=self.temperature,
            num_predict=MAX_TOKENS,
            num_ctx=8192
        )
        logger.info(
    "Ollama ready | model=%s | url=%s",
    self.model,
    self.base_url,
)

    @property
    def messages(self):
        return self

    def create(
        self,
        model: str = "",
        max_tokens: int = MAX_TOKENS,
        system: str = "",
        messages: list = None,
        tools: list = None,
        temperature: float = 0.2,
        **kwargs,
    ) -> "_OllamaResponse":
        messages = messages or []

        full_system = system
        if tools:
            full_system += self._tool_instructions(tools)

        # Build a single prompt string — more reliable for qwen2.5
        # than passing multi-turn message objects
        history_parts = [f"SYSTEM:\n{full_system}"]
        for msg in messages:
            role    = msg.get("role", "user").upper()
            content = self._flatten_content(msg.get("content", ""))
            history_parts.append(f"{role}:\n{content}")

        prompt = "\n\n".join(history_parts)

        for attempt in range(MAX_RETRIES):
            try:
                print(f"  [LLM] Calling qwen2.5 (attempt {attempt + 1}) …", flush=True)
                result = self._llm.invoke(prompt)
                text = result.content if hasattr(result, "content") else str(result)

                if isinstance(text, list):
                    text = "\n".join(str(x) for x in text)
                text = str(text).strip()

                print(f"  [LLM] Response received ({len(text)} chars)", flush=True)
                return _OllamaResponse(text)
            except Exception as exc:
                if attempt == MAX_RETRIES - 1:
                    raise
                wait = 2 ** attempt
                print(f"  [LLM] Error: {exc} — retrying in {wait}s …")
                time.sleep(wait)

    @staticmethod
    def _flatten_content(content) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict):
                    if block.get("type") == "tool_result":
                        parts.append(f"[Tool result]: {block.get('content', '')}")
                    elif block.get("type") == "text":
                        parts.append(block.get("text", ""))
                    else:
                        parts.append(json.dumps(block))
                elif hasattr(block, "text"):
                    parts.append(block.text)
                else:
                    parts.append(str(block))
            return "\n".join(parts)
        return str(content)

    @staticmethod
    def _tool_instructions(tools: list) -> str:
        lines = [
            "\n\n## Available tools\n"
            "When you need to call a tool, respond ONLY with a fenced JSON block "
            "in exactly this format — nothing else before or after:\n"
            '```tool_call\n{"tool": "<tool_name>", "input": {<parameters>}}\n```\n\n'
            "After receiving the tool result continue your analysis. "
            "When finished with all tool calls write your FINAL answer as:\n"
            '```json\n{<your structured JSON response>}\n```\n\n'
            "### Tool definitions\n"
        ]
        for t in tools:
            lines.append(f"**{t['name']}**: {t['description']}")
            props = t.get("input_schema", {}).get("properties", {})
            for pname, pdef in props.items():
                lines.append(
                    f"  - `{pname}` ({pdef.get('type','')}): "
                    f"{pdef.get('description','')}"
                )
        return "\n".join(lines)


class _OllamaResponse:
    def __init__(self, text: str):
        self._text = text
        self.content, self.stop_reason = self._parse(text)

    def _parse(self, text: str):
        """
        Parse an Ollama response into Anthropic-like content blocks.

        Supports:
        - pure text
        - pure tool_call
        - tool_call + trailing JSON/text
        - multiple tool calls
        """

        import json
        import re

        blocks = []

        tool_pattern = re.compile(
            r"```tool_call\s*(.*?)\s*```",
            flags=re.DOTALL | re.IGNORECASE,
        )

        last_end = 0

        for match in tool_pattern.finditer(text):

            # text before tool call
            prefix = text[last_end:match.start()].strip()
            if prefix:
                blocks.append(_FakeText(prefix))

            payload = match.group(1).strip()

            try:
                tc = json.loads(payload)

                blocks.append(
                    _FakeToolUse(
                        name=tc["tool"],
                        input=tc.get("input", {}),
                    )
                )

            except Exception:
                # couldn't parse tool payload
                blocks.append(_FakeText(match.group(0)))

            last_end = match.end()

        # trailing text after final tool call
        suffix = text[last_end:].strip()

        if suffix:
            blocks.append(_FakeText(suffix))

        if not blocks:
            blocks.append(_FakeText(text))

        stop_reason = (
            "tool_use"
            if any(isinstance(b, _FakeToolUse) for b in blocks)
            else "end_turn"
        )

        return blocks, stop_reason


class _FakeText:
    type = "text"
    def __init__(self, text): self.text = text


class _FakeToolUse:
    type = "tool_use"
    _counter = 0

    def __init__(self, name, input_data):
        self.name  = name
        self.input = input_data
        _FakeToolUse._counter += 1
        self.id = f"ollama_tool_{_FakeToolUse._counter}"


# ── Groq client ───────────────────────────────────────────────────

class _GroqClient:
    """
    Wraps the Groq SDK (OpenAI-compatible chat completions) behind the
    same .messages.create() interface as the Anthropic SDK. Reuses the
    Ollama adapter's prompt-based tool-call protocol (fenced ```tool_call
    JSON blocks, parsed by _OllamaResponse) since Groq's hosted open
    models don't share Anthropic's tool_use response schema.
    """

    def __init__(self, api_key: str = ""):
        from groq import Groq

        self.model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        self._client = Groq(api_key=api_key or os.getenv("GROQ_API_KEY", ""))
        logger.info("Groq ready | model=%s", self.model)

    @property
    def messages(self):
        return self

    def create(
        self,
        model: str = "",
        max_tokens: int = MAX_TOKENS,
        system: str = "",
        messages: list = None,
        tools: list = None,
        temperature: float = 0.2,
        **kwargs,
    ) -> "_OllamaResponse":
        messages = messages or []

        full_system = system
        if tools:
            full_system += _OllamaClient._tool_instructions(tools)

        chat_messages = [{"role": "system", "content": full_system}]
        for msg in messages:
            role = "assistant" if msg.get("role") == "assistant" else "user"
            chat_messages.append({
                "role": role,
                "content": _OllamaClient._flatten_content(msg.get("content", "")),
            })

        for attempt in range(MAX_RETRIES):
            try:
                print(f"  [LLM] Calling Groq/{self.model} (attempt {attempt + 1}) …", flush=True)
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=chat_messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                text = response.choices[0].message.content or ""
                print(f"  [LLM] Response received ({len(text)} chars)", flush=True)
                return _OllamaResponse(text)
            except Exception as exc:
                if attempt == MAX_RETRIES - 1:
                    raise
                wait = 2 ** attempt
                print(f"  [LLM] Error: {exc} — retrying in {wait}s …")
                time.sleep(wait)


# ── Base agent ────────────────────────────────────────────────────

class BaseAgent(ABC):

    def __init__(self, api_key: str = "", backend: str = ""):
        self.client  = _make_client(api_key=api_key, backend=backend)
        self.backend = (backend or os.getenv("LLM_BACKEND", "anthropic")).lower()

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def system_prompt(self) -> str: ...

    @property
    def tools(self) -> list[dict]:
        return []

    @abstractmethod
    def run(self, state: PlatformState) -> PlatformState: ...

    # ── LLM call helpers ────────────────────────────────────────

    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.2,
        max_tokens: int = MAX_TOKENS,
    ) -> str:
        """Single-turn call — no tools."""
        for attempt in range(MAX_RETRIES):
            try:
                response = self.client.messages.create(
                    model=self._model_name(),
                    max_tokens=max_tokens,
                    system=self.system_prompt,
                    messages=messages,
                    temperature=temperature,
                )
                return self._extract_text(response)
            except Exception as exc:
                if attempt == MAX_RETRIES - 1:
                    raise
                time.sleep(2 ** attempt)
        raise RuntimeError(f"{self.name}: max retries exceeded")

    def chat_with_tools(
        self,
        messages: list[dict],
        tool_handler: callable,
        temperature: float = 0.2,
        max_turns: int = MAX_TURNS,
    ) -> str:
        """Agentic tool-use loop — works for both Anthropic and Ollama."""
        conversation = list(messages)

        for turn in range(max_turns):
            print(f"  [{self.name}] LLM turn {turn + 1}/{max_turns} …", flush=True)
            response = self.client.messages.create(
                model=self._model_name(),
                max_tokens=MAX_TOKENS,
                system=self.system_prompt,
                messages=conversation,
                tools=self.tools,
                temperature=temperature,
            )

            text_parts = []
            tool_uses  = []
            for block in response.content:
                if block.type == "text":
                    text_parts.append(block.text)
                elif block.type == "tool_use":
                    tool_uses.append(block)

            conversation.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "end_turn" or not tool_uses:
                print(f"  [{self.name}] LLM finished.", flush=True)
                return "\n".join(text_parts)

            # Execute tools
            tool_results = []
            for tb in tool_uses:
                print(f"  [{self.name}] → tool call: {tb.name}", flush=True)
                try:
                    result     = tool_handler(tb.name, tb.input)
                    result_str = json.dumps(result) if not isinstance(result, str) else result
                except Exception as exc:
                    result_str = f"Tool error: {exc}"
                    logger.error("%s tool %s failed: %s", self.name, tb.name, exc)

                tool_results.append({
                    "type":        "tool_result",
                    "tool_use_id": tb.id,
                    "content":     result_str,
                })

            conversation.append({"role": "user", "content": tool_results})

            conversation.append({
                "role": "user",
                "content":
                    "You now have all required tool results.\n"
                    "DO NOT call any more tools.\n"
                    "Return ONLY the final JSON object."
            })

        print(f"  [{self.name}] max_turns reached, using last response.", flush=True)
        return self._extract_text_from_conversation(conversation)

    def _model_name(self) -> str:
        if self.backend in ("ollama", "groq"):
            return self.client.model
        return ANTHROPIC_MODEL

    def _extract_text(self, response) -> str:
        parts = [b.text for b in response.content if hasattr(b, "text")]
        return "\n".join(parts).strip()

    def _extract_text_from_conversation(self, conversation: list[dict]) -> str:
        for turn in reversed(conversation):
            if turn["role"] == "assistant":
                content = turn["content"]
                if isinstance(content, str):
                    return content
                parts = [b.text for b in content if hasattr(b, "text")]
                return "\n".join(parts).strip()
        return ""

    def _parse_json_response(self, text: str) -> dict:
        """
        Robust JSON extraction.

        Handles:
        - plain JSON
        - markdown json fences
        - tool_call fences
        - extra explanations
        - Ollama + Anthropic
        """

        import json
        import re

        if not text:
            return {}

        text = text.strip()

        candidates = []

        #
        # 1. Every fenced block
        #
        for match in re.finditer(
            r"```(?:json)?\s*(.*?)\s*```",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        ):
            candidates.append(match.group(1).strip())

        #
        # 2. Entire response
        #
        candidates.append(text)

        #
        # 3. Every JSON object inside response
        #
        # for match in re.finditer(
        #     r"\{[\s\S]*?\}",
        #     text,
        # ):
        #     candidates.append(match.group())

        #
        # 4. Largest JSON object
        #
        start = text.find("{")
        end = text.rfind("}")

        if start != -1 and end != -1 and end > start:
            candidates.append(text[start:end + 1])

        #
        # Try every candidate
        #
        seen = set()

        for candidate in candidates:

            candidate = candidate.strip()

            if not candidate:
                continue

            if candidate in seen:
                continue

            seen.add(candidate)

            try:
                
                candidate = re.sub(r",(\s*[}\]])", r"\1", candidate)
                parsed = json.loads(candidate)

                candidate = candidate.strip()
                start = candidate.find("{")
                if start != -1:
                    candidate = candidate[start:]
                end = candidate.rfind("}")
                if end != -1:
                    candidate = candidate[: end + 1]
                candidate = re.sub(r",(\s*[}\]])", r"\1",candidate)

                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return parsed

            except Exception:
                continue

        logger.warning(
            "%s: failed to parse JSON response",
            self.name,
        )

        logger.debug("Raw response:\n%s", text)

        return {}

    # ── State helpers ────────────────────────────────────────────

    def start(self, state: PlatformState) -> None:
        state.set_status(self.name, AgentStatus.RUNNING)
        state.log(self.name, "started")
        print(f"\n▶ {self.name.upper()} agent starting …", flush=True)

    def finish(self, state: PlatformState) -> None:
        state.set_status(self.name, AgentStatus.DONE)
        state.log(self.name, "done")
        print(f"✓ {self.name.upper()} agent done.", flush=True)

    def error(self, state: PlatformState, exc: Exception) -> None:
        state.set_status(self.name, AgentStatus.ERROR)
        state.add_error(self.name, str(exc))
        state.log(self.name, f"ERROR: {exc}")
        print(f"✗ {self.name.upper()} agent ERROR: {exc}", flush=True)
