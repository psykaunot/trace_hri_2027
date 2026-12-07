import os
import time
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI


class GeminiWrapper:
    def __init__(self, model_name: str = None):
        api_key = os.getenv("GOOGLE_API_KEY", "").strip()
        if not api_key:
            raise EnvironmentError("GOOGLE_API_KEY is not set. Export it before using Gemini backend.")
        self.model_name = (model_name or os.getenv("GEMINI_MODEL", "gemini-1.5-flash")).strip()
        self.llm = ChatGoogleGenerativeAI(
            model=self.model_name,
            temperature=0.0,
            timeout=None,
            max_retries=1,
        )
        self.call_log = []

    def run(self, prompt, temperature: float = None, skip_cleaning: bool = False):
        _ = temperature, skip_cleaning
        messages = [
            SystemMessage(content=prompt["system"]),
            HumanMessage(content=prompt["user"]),
        ]
        started_at = time.time()
        response = self.llm.invoke(messages)
        duration = time.time() - started_at
        self.call_log.append({"ts": started_at, "dur": duration, "model": self.model_name})
        print(f"[GEMINI] {self.model_name} {duration:.2f}s")
        return response.content
