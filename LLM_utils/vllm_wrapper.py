import json
import os
import re
import time
from typing import Any, Dict, List, Optional

try:
    import httpx
except ModuleNotFoundError:  # pragma: no cover
    httpx = None


class VLLMWrapper:
    """
    Drop-in text wrapper similar to OllamaWrapper, backed by a vLLM OpenAI-compatible server.

    Expected server endpoint:
      - POST {VLLM_BASE_URL}/v1/chat/completions
    """

    def __init__(self, model_name: str, remove_think_tags: bool = True):
        if httpx is None:
            raise ModuleNotFoundError("Missing required package: httpx")

        self.model = model_name
        self.remove_think_tags = remove_think_tags
        self.base_url = os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
        self.api_key = os.environ.get("VLLM_API_KEY", "EMPTY")
        self.client_timeout = float(os.environ.get("VLLM_CLIENT_TIMEOUT", "300"))
        self.max_retries = int(os.environ.get("VLLM_MAX_RETRIES", "5"))
        self.num_predict_override = self._parse_num_predict()
        self.think_mode = self._parse_think_mode()
        self.debug_thinking = os.environ.get("VLLM_DEBUG_THINKING", "").strip().lower() in {"1", "true", "yes", "on"}
        try:
            self.max_context = int(os.environ.get("VLLM_MAX_CONTEXT", "0"))
        except ValueError:
            self.max_context = 0
        self.params = self._get_model_params(model_name)
        if self.num_predict_override is not None:
            self.params["max_tokens"] = self.num_predict_override
        self.call_log: list = []

    def _parse_num_predict(self) -> Optional[int]:
        # Reuse OLLAMA_* env var as fallback for easy migration.
        raw = os.environ.get("VLLM_MAX_TOKENS", "").strip() or os.environ.get("OLLAMA_NUM_PREDICT", "").strip()
        if not raw:
            return None
        try:
            value = int(raw)
        except ValueError:
            return None
        return value if value > 0 else None

    def _parse_think_mode(self):
        raw = os.environ.get("VLLM_THINK", "").strip().lower() or os.environ.get("OLLAMA_THINK", "").strip().lower()
        if not raw:
            return None
        if raw in {"0", "false", "off", "no"}:
            return False
        if raw in {"1", "true", "on", "yes"}:
            return True
        if raw in {"low", "medium", "high"}:
            return raw
        return None

    @staticmethod
    def _approx_tokens(text: str) -> int:
        return max(1, len(text) // 2)

    def _truncate_messages_for_context(self, messages: List[Dict[str, str]], max_context: int) -> List[Dict[str, str]]:
        if not messages:
            return messages
        system_content = messages[0].get("content", "")
        user_content = messages[1].get("content", "") if len(messages) > 1 else ""
        system_tokens = self._approx_tokens(system_content)
        # Leave a small buffer for tool/system tokens.
        max_user_tokens = max(1, max_context - system_tokens - 256)
        max_user_chars = max_user_tokens * 2
        if len(user_content) > max_user_chars:
            user_content = user_content[-max_user_chars:]
        # If still too long by approximation, shrink further.
        while self._approx_tokens(user_content) + system_tokens > max_context - 8 and len(user_content) > 0:
            user_content = user_content[len(user_content) // 2 :]
        trimmed = [{"role": "system", "content": system_content}]
        if len(messages) > 1:
            trimmed.append({"role": "user", "content": user_content})
        return trimmed

    def _get_model_params(self, model_name: str) -> Dict[str, Any]:
        model_lower = model_name.lower()
        if "deepseek-r1" in model_lower or "deepseek:" in model_lower:
            return {
                "temperature": 0.3,
                "top_p": 0.95,
                "max_tokens": 512,
            }
        return {
            "temperature": 0.2,
            "top_p": 0.9,
            "max_tokens": 256,
        }

    def _ensure_server_available(self, timeout_s: float = 3.0) -> None:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            with httpx.Client(timeout=timeout_s) as client:
                # vLLM usually serves this on OpenAI-compatible mode.
                client.get(f"{self.base_url}/v1/models", headers=headers)
        except Exception as _:
            raise ConnectionError(f"vLLM not reachable at {self.base_url}")

    def _chat_once(self, messages: List[Dict[str, str]], params: Dict[str, Any]) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "temperature": params.get("temperature"),
            "top_p": params.get("top_p"),
            "max_tokens": params.get("max_tokens"),
        }
        # Qwen3 uses "enable_thinking" (not "thinking") to control the think block.
        if self.think_mode is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": self.think_mode}

        with httpx.Client(timeout=self.client_timeout) as client:
            resp = client.post(f"{self.base_url}/v1/chat/completions", headers=headers, json=payload)
            if resp.status_code >= 400:
                detail = resp.text.strip()
                raise httpx.HTTPStatusError(
                    f"vLLM HTTP {resp.status_code} for {self.base_url}: {detail}",
                    request=resp.request,
                    response=resp,
                )
            data = resp.json()

        choices = data.get("choices") or []
        if not choices:
            return ""
        message = choices[0].get("message") or {}
        content = message.get("content", "")
        if isinstance(content, list):
            # OpenAI multimodal content format.
            text_parts = [part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text"]
            return "\n".join([p for p in text_parts if p]).strip()
        return str(content).strip()

    def _chat_with_retry(self, messages: List[Dict[str, str]], params: Dict[str, Any]) -> str:
        last_err = None
        current_messages = messages
        current_params = params.copy()
        for attempt in range(1, self.max_retries + 1):
            try:
                self._ensure_server_available(timeout_s=3.0)
                return self._chat_once(messages=current_messages, params=current_params)
            except Exception as e:
                last_err = e
                # Handle context window errors by trimming input and reducing max_tokens.
                msg = str(e)
                m = re.search(r"maximum context length is (\d+) tokens", msg)
                if m:
                    max_context = int(m.group(1))
                    current_messages = self._truncate_messages_for_context(current_messages, max_context)
                    est_input = sum(self._approx_tokens(m.get("content", "")) for m in current_messages)
                    max_completion = max(16, max_context - est_input - 8)
                    if "max_tokens" in current_params and current_params["max_tokens"]:
                        current_params["max_tokens"] = min(current_params["max_tokens"], max_completion)
                    else:
                        current_params["max_tokens"] = max_completion
                backoff = min(2 * attempt, 10)
                print(f"[VLLMWrapper] Chat attempt {attempt}/{self.max_retries} failed: {e}. Retrying in {backoff}s...")
                time.sleep(backoff)
        raise last_err

    def _chunk_context(self, text: str, max_tokens: int = 2048) -> List[str]:
        words = text.split()
        chunks = []
        current_chunk = []
        current_length = 0
        for word in words:
            word_length = len(word) // 4 + 1
            if current_length + word_length > max_tokens and current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = [word]
                current_length = word_length
            else:
                current_chunk.append(word)
                current_length += word_length
        if current_chunk:
            chunks.append(" ".join(current_chunk))
        return chunks

    def _clean_response(self, response_text: str) -> str:
        # Keep JSON intact if present.
        try:
            json.loads(response_text.strip())
            return response_text.strip()
        except json.JSONDecodeError:
            pass

        def extract_json_from_text(text: str) -> Optional[str]:
            brace_stack = []
            json_start = -1
            for i, char in enumerate(text):
                if char == "{":
                    if not brace_stack:
                        json_start = i
                    brace_stack.append(char)
                elif char == "}" and brace_stack:
                    brace_stack.pop()
                    if not brace_stack:
                        candidate = text[json_start : i + 1]
                        try:
                            json.loads(candidate)
                            return candidate
                        except json.JSONDecodeError:
                            continue
            return None

        json_candidate = extract_json_from_text(response_text)
        if json_candidate:
            return json_candidate

        cleaned = response_text
        cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r"<think>.*", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r"</?think[^>]*>", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(
            r"(?im)^\s*(thought|analysis|reasoning|plan|action|observation|final answer)\s*:\s*.*",
            "",
            cleaned,
        )
        m = re.search(r"(?is)\bANSWER:\s*(.*)", cleaned)
        if m:
            cleaned = m.group(1).strip()

        cleaned = re.sub(r"^[\.\:\-\s]+", "", cleaned)
        cleaned = re.sub(r"(?i)\bstep[s]?\s+\d+(?:\s*,\s*\d+)*\b", "earlier", cleaned)
        cleaned = re.sub(r"\bStoveBurner-\d+\b", "stove burner", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bCounterTop-\d+\b", "counter", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bSinkBasin-\d+\b", "sink", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bMug-\d+\b", "mug", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bPot-\d+\b", "pot", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(
            r"\b(toggle_on|toggle_off|put_on|put_in|navigate_to_obj|fill_water_at_object|pick_up)\b",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"(?i)\b(should|could|would|might|if\s+|next\s*time|alternative[s]?)\b.*?(?:[.!?]|$)", "", cleaned)
        cleaned = re.sub(
            r"[\"'`](pot|mug|plate|sink|counter|microwave|toaster|stove burner)[\"'`]",
            r"\1",
            cleaned,
            flags=re.IGNORECASE,
        )
        sents = re.split(r"(?<=[.!?])\s+", cleaned.strip())
        cleaned = " ".join(sents[:5]).strip()
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def _parse_and_execute_action(self, response_text: str, tools: Any) -> Optional[str]:
        action_pattern = r"Action:\s*(\w+)\s*\(([^)]*)\)"
        match = re.search(action_pattern, response_text)
        if not match:
            return None
        tool_name = match.group(1)
        args_str = match.group(2)

        if not hasattr(tools, tool_name):
            return f"Error: Tool '{tool_name}' not found."

        kwargs = {}
        if args_str.strip():
            try:
                for arg in args_str.split(","):
                    if "=" not in arg:
                        continue
                    key, value = arg.split("=", 1)
                    key = key.strip()
                    value = value.strip().strip("\"'")
                    if value.isdigit():
                        value = int(value)
                    elif value.lower() in ["true", "false"]:
                        value = value.lower() == "true"
                    kwargs[key] = value
            except Exception as e:
                return f"Error parsing arguments '{args_str}': {str(e)}"

        try:
            tool_method = getattr(tools, tool_name)
            result = tool_method(**kwargs)
            return str(result)
        except Exception as e:
            return f"Tool execution failed for {tool_name}: {str(e)}"

    def generate_with_tools(
        self, system_prompt: str, user_prompt: str, tools: Any, tool_descriptions: list, temperature: float = None
    ) -> str:
        conversation = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        params = self.params.copy()
        if temperature is not None:
            params["temperature"] = temperature

        system_chunks = self._chunk_context(system_prompt)
        if len(system_chunks) > 1:
            conversation[0]["content"] = system_chunks[0] + "\n[Context continues in conversation...]"

        response_text = ""
        for _ in range(5):
            response_text = self._clean_response(self._chat_with_retry(messages=conversation, params=params))
            conversation.append({"role": "assistant", "content": response_text})
            if "Action:" not in response_text:
                return response_text
            tool_result = self._parse_and_execute_action(response_text, tools)
            if tool_result is None:
                return response_text
            conversation.append({"role": "user", "content": f"Observation: {tool_result}"})
        return response_text

    def run(self, prompt: Dict[str, str], temperature: float = None, skip_cleaning: bool = False) -> str:
        params = self.params.copy()
        if temperature is not None:
            params["temperature"] = temperature

        system_content = prompt["system"]
        user_content = prompt["user"]
        if "deepseek-r1" in self.model.lower():
            user_content = user_content + "\n\nAfter your thinking, provide ONLY the direct answer with no extra formatting."

        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]
        if self.max_context:
            messages = self._truncate_messages_for_context(messages, self.max_context)

        _t0 = time.time()
        raw_content = self._chat_with_retry(messages=messages, params=params)
        _dur = time.time() - _t0
        self.call_log.append({'ts': _t0, 'dur': _dur, 'model': self.model})
        print(f"[VLLM] {self.model} {_dur:.2f}s")
        if self.debug_thinking:
            print(f"\n[VLLM_RAW:{self.model}]")
            print(raw_content)
            print("[/VLLM_RAW]\n")
        if skip_cleaning:
            return raw_content.strip()
        return self._clean_response(raw_content)
