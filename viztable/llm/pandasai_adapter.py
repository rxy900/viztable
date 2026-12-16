
from __future__ import annotations

import logging
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

class PandasAIAdapter:

    def __init__(
        self,
        llm: Any = None,
        metadata_context: str = "",
        config: dict | None = None,
        host: str = "localhost",
        port: int = 11434,
        model: str | None = None,
    ):
        self._llm = llm
        self._metadata_context = metadata_context
        self._config = config or {}

        self._host = host
        self._port = port
        self._model = model

    def analyze_with_thinking(
        self,
        df: pd.DataFrame,
    ) -> tuple[str, str]:

        query = (
            "Analyse this dataset comprehensively. Include:\n"
            "1. Dataset summary (rows, columns, and key dimensions)\n"
            "2. Key statistical findings\n"
            "3. Notable patterns or outliers\n"
            "4. Recommendations for further investigation\n"
            "Format the answer in Markdown."
        )

        if self._metadata_context:
            query = (
                f"{self._metadata_context}\n\n"
                f"{query}"
            )

        try:
            agent = self._build_agent(df)

            answer = agent.chat(query)

            return self._normalise_answer(answer), ""

        except Exception as e:
            logger.exception("PandasAI analysis failed")
            return f"Analysis failed: {e}", ""

    def query_with_thinking(
        self,
        df: pd.DataFrame,
        question: str,
    ) -> tuple[str, str]:

        if self._metadata_context:
            question = (
                f"{self._metadata_context}\n\n"
                f"{question}"
            )

        try:
            agent = self._build_agent(df)

            answer = agent.chat(question)

            return self._normalise_answer(answer), ""

        except Exception as e:
            logger.exception("PandasAI query failed")
            return f"Query failed: {e}", ""

    def _build_agent(self, df: pd.DataFrame):

        from pandasai import Agent

        config = dict(self._config)

        if self._llm is not None:
            config["llm"] = self._llm

        elif "llm" not in config:
            config["llm"] = self._build_llm()

        return Agent(
            df,
            config=config,
        )

    def _build_llm(self):

        from pandasai_litellm import LiteLLM

        model = self._model or "ignore"

        return LiteLLM(
            model=f"openai/{model}",
            api_base=f"http://{self._host}:{self._port}/v1",
            api_key="local",
        )

    @staticmethod
    def _normalise_answer(answer: Any) -> str:

        if answer is None:
            return ""

        if isinstance(answer, str):
            return answer

        if isinstance(answer, pd.DataFrame):
            return answer.to_markdown(index=False)

        if isinstance(answer, pd.Series):
            return answer.to_frame().to_markdown()

        return str(answer)

    def new_conversation(self):
        return None

    def __repr__(self) -> str:
        return (
            f"PandasAIAdapter("
            f"model={self._model!r}, "
            f"host={self._host!r}, "
            f"port={self._port!r})"
        )

def build_pandasai(
    llm=None,
    metadata_context: str = "",
    config: dict | None = None,
    host: str = "localhost",
    port: int = 11434,
    model: str | None = None,
) -> PandasAIAdapter:

    return PandasAIAdapter(
        llm=llm,
        metadata_context=metadata_context,
        config=config,
        host=host,
        port=port,
        model=model,
    )
