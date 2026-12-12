from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.graph import content_to_text, extract_agents, extract_reply, strip_context_prefix


def test_extract_reply_uses_last_text_message():
    result = {
        "messages": [
            HumanMessage(content="Привет"),
            AIMessage(content=""),
            AIMessage(content="Заезд с 14:00", name="info_agent"),
            AIMessage(content="Готово", name="supervisor"),
        ]
    }
    assert extract_reply(result) == "Готово"


def test_extract_reply_falls_back_when_empty():
    assert "Не удалось сформировать ответ" in extract_reply({"messages": []})
    assert "Не удалось сформировать ответ" in extract_reply(
        {"messages": [AIMessage(content="   ")]}
    )


def test_extract_agents_deduplicates_and_filters():
    result = {
        "messages": [
            HumanMessage(content="Привет"),
            AIMessage(content="", name="booking_agent"),
            ToolMessage(content="ok", tool_call_id="1", name="check_room_availability"),
            AIMessage(content="Готово", name="booking_agent"),
            AIMessage(content="Ответ", name="supervisor"),
        ]
    }
    assert extract_agents(result) == ["booking_agent"]


def test_strip_context_prefix():
    assert strip_context_prefix("[Сегодня: 2026-11-13]\nВо сколько заезд?") == "Во сколько заезд?"
    assert (
        strip_context_prefix("[Сегодня: 2026-11-13] [Гость: Иван Петров]\nЗабронируйте номер")
        == "Забронируйте номер"
    )
    assert strip_context_prefix("Просто сообщение") == "Просто сообщение"
    assert strip_context_prefix("Текст [Сегодня: 2026-11-13] внутри") == (
        "Текст [Сегодня: 2026-11-13] внутри"
    )


def test_content_to_text_handles_blocks():
    assert content_to_text("строка") == "строка"
    assert content_to_text([{"type": "text", "text": "блок"}]) == "блок"
    assert content_to_text(["а", "б"]) == "а\nб"
    assert content_to_text(None) == ""
