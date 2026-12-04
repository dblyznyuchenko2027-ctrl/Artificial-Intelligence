"""Колекція документів: читання, метадані, поділ на фрагменти.

Це єдине місце, яке знає, як влаштовані файли в `docs/`: де в них
метадані, як розмічено текст, за якими межами його ділити. Решта
застосунку працює з готовими фрагментами (`Chunk`) і не читає файлів.

Розбір блоку метаданих реалізовано: це формат файлів, а не предмет
роботи. Поділ на фрагменти — заготовка: розмір, межі, перекриття і те,
що саме потрапляє в кожен фрагмент, — рішення з розділу 2 практичної
роботи.
"""

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DOCS_DIR = Path(__file__).parent.parent / "docs"

# Параметри поділу — відправна точка, а не рекомендація. У чому їх
# рахувати (символи, слова, токени моделі) і як застосовувати, коли
# ділите за заголовками, — ваше рішення.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "600"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))


@dataclass
class Chunk:
    """Фрагмент документа — одиниця індексування й пошуку.

    `text` — те, що перетворюється на вектор і показується в результатах.
    `source` — імʼя файлу, з якого взято фрагмент.
    `metadata` — поля з блоку метаданих файлу (title, category, product,
    audience, updated, status) плюс те, що ви вирішите додати самі:
    заголовок розділу, порядковий номер фрагмента, позицію в документі.
    Фільтри пошуку працюють саме з цим словником.
    """

    text: str
    source: str
    metadata: dict = field(default_factory=dict)


def parse_front_matter(raw: str) -> tuple[dict, str]:
    """Відокремити блок метаданих від тексту документа.

    Блок — рядки `ключ: значення` між двома рядками `---` на початку
    файлу. Повертає словник метаданих і решту тексту. Порожні значення
    (`product:` без нічого) стають порожнім рядком. Якщо блоку немає —
    порожній словник і текст як є.
    """
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw
    metadata: dict = {}
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            body = "\n".join(lines[i + 1:]).lstrip("\n")
            return metadata, body
        if ":" in line:
            key, _, value = line.partition(":")
            metadata[key.strip()] = value.strip()
    return {}, raw


def load_documents(docs_dir: Path = DOCS_DIR) -> list[tuple[str, dict, str]]:
    """Прочитати всі документи колекції.

    Повертає список трійок (імʼя файлу, метадані, текст) для кожного
    `*.md` у папці, крім `README.md` — він описує колекцію, а не є її
    частиною. Порядок — за іменем файлу, щоб індекс будувався однаково
    від запуску до запуску.
    """
    documents = []
    for path in sorted(docs_dir.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        metadata, body = parse_front_matter(path.read_text(encoding="utf-8"))
        documents.append((path.name, metadata, body))
    return documents


_H2 = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
_H1 = re.compile(r"^#\s+.+?$", re.MULTILINE)
_TABLE_SEP = re.compile(r"^\|?[\s:|-]+\|?$")
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")


def _is_table(block: str) -> bool:
    lines = [ln for ln in block.splitlines() if ln.strip()]
    return bool(lines) and all(ln.lstrip().startswith("|") for ln in lines)


def _pack(pieces: list[str], limit: int, joiner: str) -> list[str]:
    """Жадібно склеїти шматки в групи не довші за `limit`."""
    out: list[str] = []
    cur = ""
    for piece in pieces:
        if cur and len(cur) + len(joiner) + len(piece) > limit:
            out.append(cur)
            cur = piece
        else:
            cur = piece if not cur else cur + joiner + piece
    if cur:
        out.append(cur)
    return out


def _hard_cut(text: str, limit: int) -> list[str]:
    """Останній засіб: різати за пробілом перед межею."""
    parts = []
    while len(text) > limit:
        cut = text.rfind(" ", 0, limit)
        cut = cut if cut > limit // 2 else limit
        parts.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        parts.append(text)
    return parts


def _split_table(block: str, limit: int) -> list[str]:
    """Таблицю ріжемо за рядками, а шапку повторюємо в кожному шматку —
    рядок «Львів | вул. Городоцька…» без шапки не каже, що є що."""
    lines = [ln for ln in block.splitlines() if ln.strip()]
    head_len = 2 if len(lines) > 1 and _TABLE_SEP.match(lines[1].strip()) else 1
    head, rows = lines[:head_len], lines[head_len:]
    pieces: list[str] = []
    cur = list(head)
    for row in rows:
        if len(cur) > head_len and len("\n".join(cur + [row])) > limit:
            pieces.append("\n".join(cur))
            cur = head + [row]
        else:
            cur.append(row)
    if len(cur) > head_len or not rows:
        pieces.append("\n".join(cur))
    return pieces


def _split_block(block: str, limit: int) -> list[str]:
    """Розкласти один блок (абзац, список, таблицю) на шматки ≤ limit."""
    block = block.strip()
    if len(block) <= limit:
        return [block]
    if _is_table(block):
        return _split_table(block, limit)
    lines = block.splitlines()
    if len(lines) > 1:  # список або кілька рядків: межі — рядки
        flat = [p for ln in lines for p in _split_block(ln, limit)]
        return _pack(flat, limit, "\n")
    sentences = _SENTENCE_END.split(block)  # один довгий абзац: межі — речення
    flat = [q for sent in sentences for q in
            (_hard_cut(sent, limit) if len(sent) > limit else [sent])]
    return _pack(flat, limit, " ")


def _sections(body: str) -> list[tuple[str, str]]:
    """Розбити текст за заголовками другого рівня: [(заголовок, текст)].
    Те, що стоїть до першого `##` (після `# Назва`), — розділ без заголовка."""
    body = _H1.sub("", body, count=1) if body.lstrip().startswith("# ") else body
    matches = list(_H2.finditer(body))
    if not matches:
        return [("", body.strip())]
    sections = [("", body[: matches[0].start()].strip())]
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        sections.append((m.group(1).strip(), body[m.end():end].strip()))
    return [(h, t) for h, t in sections if t]


def _compose(title: str, heading: str, body: str) -> str:
    """Текст фрагмента: назва документа + розділ + уривок. Саме це кодується
    в вектор, індексується за словами й показується користувачеві."""
    head = []
    if title:
        head.append(f"Документ: {title}")
    if heading:
        head.append(f"Розділ: {heading}")
    return ("\n".join(head) + "\n\n" + body) if head else body


def split(text: str, source: str, metadata: dict) -> list[Chunk]:
    """Поділити текст документа на фрагменти.

    Правило: межа — розділ (`##`). Розділ, що вміщується в CHUNK_SIZE
    символів, — один фрагмент. Довший ріжемо за абзацами/рядками списку
    (таблицю — за рядками з повтором шапки), а за потреби — за реченнями,
    і пакуємо шматки жадібно; останній абзац попереднього фрагмента
    переходить у наступний, якщо він ≤ CHUNK_OVERLAP символів.

    CHUNK_SIZE рахується в символах тіла фрагмента, без префікса
    «Документ/Розділ» (≈80–100 символів). 600 символів ≈ 200 токенів
    моделі — із запасом під 512-токенну межу multilingual-e5-small.
    """
    title = metadata.get("title", "")
    size = max(CHUNK_SIZE, 100)
    overlap = max(0, min(CHUNK_OVERLAP, size // 2))
    drafts: list[tuple[str, str]] = []  # (розділ, тіло)

    for heading, body in _sections(text):
        blocks = [b for b in re.split(r"\n\s*\n", body) if b.strip()]
        pieces = [p for b in blocks for p in _split_block(b, size)]
        groups: list[list[str]] = []
        cur: list[str] = []
        cur_len = 0
        for piece in pieces:
            add = len(piece) + (2 if cur else 0)
            if cur and cur_len + add > size:
                groups.append(cur)
                last = cur[-1]
                carry = (overlap and len(last) <= overlap
                         and not last.lstrip().startswith("|")
                         and len(last) + 2 + len(piece) <= size)
                cur, cur_len = ([last], len(last)) if carry else ([], 0)
                add = len(piece) + (2 if cur else 0)
            cur.append(piece)
            cur_len += add
        if cur:
            groups.append(cur)
        drafts += [(heading, "\n\n".join(g)) for g in groups]

    chunks = []
    for n, (heading, body) in enumerate(drafts, start=1):
        meta = dict(metadata)
        meta.update({"heading": heading, "chunk": n, "chunks": len(drafts)})
        chunks.append(Chunk(text=_compose(title, heading, body), source=source, metadata=meta))
    return chunks


def collection_fingerprint(docs_dir: Path = DOCS_DIR) -> str:
    """Відбиток вмісту колекції: якщо файли змінилися після побудови
    індексу, відбиток зміниться, і застосунок попередить, що індекс застарів."""
    digest = hashlib.sha256()
    for path in sorted(docs_dir.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def load_chunks(docs_dir: Path = DOCS_DIR) -> list[Chunk]:
    """Прочитати колекцію й повернути всі її фрагменти."""
    chunks: list[Chunk] = []
    for source, metadata, body in load_documents(docs_dir):
        chunks.extend(split(body, source, metadata))
    return chunks
