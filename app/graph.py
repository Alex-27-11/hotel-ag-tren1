"""Сборка графа LangGraph: супервизор + специализированные агенты."""

from __future__ import annotations

import logging
import re
from typing import Any, Literal, cast

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph_supervisor import create_supervisor
from pydantic import BaseModel, Field

from app.agents import (
    AGENT_NAMES,
    BOOKING_AGENT,
    CONCIERGE_AGENT,
    INFO_AGENT,
    SUPERVISOR_PROMPT,
    build_chat_model,
    build_subagents,
)
from app.config import get_settings

logger = logging.getLogger(__name__)

# Супервизор + handoff + ReAct-циклы подагента: 12 шагов слишком мало даже
# для одной брони с проверкой доступности и созданием записи.
MAX_ITERATIONS = 25

# Префикс, который /api/chat добавляет к сообщению гостя (дата и имя).
CONTEXT_PREFIX_RE = re.compile(r"^\[Сегодня: \d{4}-\d{2}-\d{2}\](?: \[Гость: [^\]\n]*\])?\s*\n?")

ROUTER_INSTRUCTION = (
    "Определи следующий шаг для текущего диалога. Если последняя реплика профильного "
    "агента уже полностью отвечает на запрос гостя — выбери FINISH. Если гость ещё ждёт "
    "ответа — выбери подходящего агента. Не вызывай агента повторно по тому же вопросу."
)


class RouteDecision(BaseModel):
    """Решение супервизора о следующем шаге."""

    next_agent: Literal["booking_agent", "info_agent", "concierge_agent", "FINISH"] = Field(
        description="Кому передать запрос, либо FINISH, если ответ уже готов."
    )
    reason: str = Field(description="Короткое обоснование выбора.")


class HotelState(MessagesState):
    """Состояние графа: история сообщений и выбранный маршрут."""

    route: str


def content_to_text(content: Any) -> str:
    """Приводит content сообщения (строка или список блоков) к тексту."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text") or block.get("content")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return str(content or "")


def extract_reply(result: dict[str, Any]) -> str:
    """Достаёт финальный текст ответа из состояния графа."""
    for message in reversed(result.get("messages", [])):
        if isinstance(message, AIMessage):
            text = content_to_text(message.content).strip()
            if text:
                return text
    return "Не удалось сформировать ответ. Попробуйте переформулировать вопрос."


def strip_context_prefix(text: str) -> str:
    """Убирает служебный префикс с датой/именем из сообщения гостя."""
    return CONTEXT_PREFIX_RE.sub("", text, count=1)


def extract_agents(result: dict[str, Any]) -> list[str]:
    used: list[str] = []
    for message in result.get("messages", []):
        name = getattr(message, "name", None)
        if name in AGENT_NAMES and name not in used:
            used.append(name)
    return used


def _build_supervisor_graph(checkpointer: Any = None):
    """Вариант из плана: langgraph-supervisor.create_supervisor."""
    supervisor_llm = build_chat_model("supervisor")
    workflow = create_supervisor(
        agents=build_subagents(),
        model=supervisor_llm,
        prompt=SUPERVISOR_PROMPT,
        output_mode="full_history",
        add_handoff_back_messages=True,
        supervisor_name="supervisor",
    )
    logger.info("Граф собран через create_supervisor.")
    return workflow.compile(checkpointer=checkpointer)


def _build_manual_graph(checkpointer: Any = None):
    """Ручной супервизор: явный роутер через structured output (fallback-режим)."""
    subagents = {agent.name: agent for agent in build_subagents()}
    # with_structured_output возвращает Runnable[..., dict | BaseModel], поэтому
    # уточняем тип явно: Pylance иначе не видит поля RouteDecision.
    router_llm = cast(
        "Runnable[Any, RouteDecision]",
        build_chat_model("supervisor").with_structured_output(RouteDecision),
    )

    def supervisor_node(state: HotelState) -> dict[str, Any]:
        # Gemini не поддерживает «prefilling»: последняя реплика в запросе должна быть
        # от пользователя, поэтому после истории агентов добавляем служебную инструкцию.
        decision = router_llm.invoke(
            [
                SystemMessage(content=SUPERVISOR_PROMPT),
                *state["messages"],
                HumanMessage(content=ROUTER_INSTRUCTION),
            ]
        )
        return {"route": decision.next_agent}

    def make_agent_node(name: str, agent: Any):
        def node(state: HotelState) -> dict[str, Any]:
            history = state["messages"]
            result = agent.invoke({"messages": history})
            new_messages = result["messages"][len(history) :]
            tagged = []
            for message in new_messages:
                if isinstance(message, AIMessage) and not message.name:
                    tagged.append(message.model_copy(update={"name": name}))
                else:
                    tagged.append(message)
            return {"messages": tagged}

        return node

    builder = StateGraph(HotelState)
    builder.add_node("supervisor", supervisor_node)
    for name, agent in subagents.items():
        builder.add_node(name, make_agent_node(name, agent))

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        lambda state: state.get("route", "FINISH"),
        {
            BOOKING_AGENT: BOOKING_AGENT,
            INFO_AGENT: INFO_AGENT,
            CONCIERGE_AGENT: CONCIERGE_AGENT,
            "FINISH": END,
        },
    )
    for name in subagents:
        builder.add_edge(name, "supervisor")

    logger.info("Граф собран в ручном режиме (AGENT_ORCHESTRATOR=manual).")
    return builder.compile(checkpointer=checkpointer)


def build_graph(checkpointer: Any = None):
    """Возвращает скомпилированный граф в выбранном режиме."""
    checkpointer = checkpointer or MemorySaver()
    settings = get_settings()
    if settings.is_supervisor_mode:
        return _build_supervisor_graph(checkpointer)
    return _build_manual_graph(checkpointer)


__all__ = [
    "AGENT_NAMES",
    "BOOKING_AGENT",
    "CONCIERGE_AGENT",
    "INFO_AGENT",
    "MAX_ITERATIONS",
    "build_graph",
    "content_to_text",
    "extract_agents",
    "extract_reply",
    "strip_context_prefix",
]
