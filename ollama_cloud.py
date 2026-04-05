"""Ollama Cloud Chat Client (DeepAgents-friendly, stateless)"""

import os
from typing import Iterator, List, Optional, Any

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult, ChatGeneration, ChatGenerationChunk
from langchain_core.runnables import RunnableBinding
from langchain_ollama import ChatOllama

load_dotenv()


class OllamaCloudChat(BaseChatModel):
    """Stateless LangChain-compatible Ollama Cloud chat model."""

    model: str = "gpt-oss:120b"
    temperature: float = 0.7
    _llm: Optional[ChatOllama] = None

    def __init__(self, model: str = "gpt-oss:120b", temperature: float = 0.7):
        super().__init__(model=model, temperature=temperature)
        self._init_llm()

    def _init_llm(self):
        api_key = os.getenv("OLLAMA_API_KEY")
        if not api_key:
            raise ValueError("OLLAMA_API_KEY not found")

        self._llm = ChatOllama(
            model=self.model,
            temperature=self.temperature,
            base_url=os.getenv("OLLAMA_BASE_URL", "https://ollama.com"),
            default_headers={"Authorization": f"Bearer {api_key}"},
        )

    @property
    def _llm_type(self) -> str:
        return "ollama-cloud"

    @property
    def lc_secrets(self) -> dict:
        return {"api_key": "OLLAMA_API_KEY"}

    # -----------------------------
    # Core generation
    # -----------------------------

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs,
    ) -> ChatResult:
        # bind_tools() 이후 _llm이 RunnableBinding이 되면,
        # _generate() 직접 호출 시 바인딩된 tools가 누락됨.
        # invoke()를 사용하면 RunnableBinding 체인을 통해 tools가 올바르게 전달됨.
        if isinstance(self._llm, RunnableBinding):
            ai_msg = self._llm.invoke(messages, stop=stop)
            return ChatResult(generations=[ChatGeneration(message=ai_msg)])
        return self._llm._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs,
    ) -> Iterator[ChatGenerationChunk]:
        if isinstance(self._llm, RunnableBinding):
            for chunk in self._llm.stream(messages, stop=stop):
                yield chunk
        else:
            yield from self._llm._stream(messages, stop=stop, run_manager=run_manager, **kwargs)

    # -----------------------------
    # Tool binding (IMMUTABLE)
    # -----------------------------

    def bind_tools(self, tools: List[Any], **kwargs) -> "OllamaCloudChat":
        """Return a NEW model instance with tools bound (immutable)."""
        new_model = OllamaCloudChat(
            model=self.model,
            temperature=self.temperature,
        )
        new_model._llm = self._llm.bind_tools(tools, **kwargs)
        return new_model

    # -----------------------------
    # Optional helpers
    # -----------------------------

    def set_model(self, model: str):
        self.model = model
        self._init_llm()


# Available cloud models
AVAILABLE_MODELS = {
    "gpt-oss-20b": "gpt-oss:20b",
    "gpt-oss-120b": "gpt-oss:120b",
    "deepseek-v3": "deepseek-v3.1:671b",
    "kimi-k2": "kimi-k2:1t-cloud",
    "qwen3-coder": "qwen3-coder:480b",
}