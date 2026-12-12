from __future__ import annotations

from app.rag import _parse_sections, load_chunks, normalize, split_text


def test_split_text_respects_size_and_keeps_content():
    text = "Первый абзац про отель. " * 12 + "\n\n" + "Второй абзац про бассейн. " * 12
    chunks = split_text(text, size=120, overlap=20)

    assert len(chunks) > 1
    assert all(len(chunk) <= 120 for chunk in chunks)
    assert all(chunk.strip() for chunk in chunks)
    joined = " ".join(chunks)
    assert "Первый абзац" in joined
    assert "Второй абзац" in joined


def test_split_text_hard_splits_long_paragraph():
    text = "слово " * 100
    chunks = split_text(text, size=60, overlap=10)
    assert len(chunks) > 1
    assert all(len(chunk) <= 60 for chunk in chunks)


def test_parse_sections_uses_headers():
    text = (
        "# Правила отеля\n\n"
        "Вводный текст.\n\n"
        "## Заезд\nЗаезд с 14:00.\n\n"
        "## Выезд\nВыезд до 12:00.\n"
    )
    sections = dict(_parse_sections(text))
    assert sections["Заезд"].startswith("Заезд с 14:00")
    assert sections["Выезд"].startswith("Выезд до 12:00")
    # Текст до первого ## наследует заголовок документа.
    assert sections["Правила отеля"].startswith("Вводный текст")


def test_parse_sections_supports_subsections():
    text = "# Документ\n\n## Спа\nВводный текст.\n\n### Сауна\nРаботает до 22:00.\n"
    sections = dict(_parse_sections(text))
    assert sections["Спа — Сауна"].startswith("Работает до 22:00")
    assert sections["Спа"].startswith("Вводный текст")


def test_load_chunks_embeds_section_title():
    chunks = load_chunks()
    assert all(chunk["embed_text"].startswith(chunk["section"]) for chunk in chunks)
    assert all(chunk["text"] in chunk["embed_text"] for chunk in chunks)


def test_load_chunks_matches_readme():
    chunks = load_chunks()
    # Цель портфолио: 15–20 файлов и 150–250 чанков при размере 600–800 символов.
    assert 150 <= len(chunks) <= 250
    assert all(chunk["text"].strip() for chunk in chunks)
    sources = {chunk["source"] for chunk in chunks}
    assert 15 <= len(sources) <= 20
    assert "00_profile.md" in sources
    assert "06_faq.md" in sources


def test_normalize_returns_unit_vector():
    vector = normalize([3.0, 4.0])
    assert abs(sum(value * value for value in vector) - 1.0) < 1e-9
    assert normalize([0.0, 0.0]) == [0.0, 0.0]
