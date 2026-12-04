"""Пошук за ключовими словами — точка порівняння для семантичного.

Той самий набір фрагментів, той самий формат влучень (`Hit`), ті самі
фільтри — інший спосіб ранжувати. Без цього модуля не буде з чим
порівнювати семантичний пошук, а без порівняння — не буде відповіді на
питання, чи він узагалі потрібен для цієї колекції.

Функції нижче — заготовки. Реалізуйте їх самі, ухваливши рішення:

* як розбивати текст на слова: що робити з регістром, розділовими
  знаками, апострофом у «звʼязок», числами й артикулами на кшталт
  `OR-X2-BLK`;
* чи зводити слова до основи — і чим, якщо так; без цього «повернути»
  й «повернення» для пошуку різні слова;
* чим ранжувати: кількістю збігів, TF-IDF, BM25 (пакет `rank_bm25`
  вже в залежностях);
* у яких одиницях оцінка й чи можна її порівнювати з оцінкою
  семантичного пошуку.
"""

import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .documents import Chunk
from .index import DEFAULT_TOP_K, Hit, SearchError, filter_mask

# Довжина «основи» для кириличних слів: слово обрізається до перших N літер.
# Це груба заміна стемера (бібліотек для української тут немає): «повернути»
# і «повернення» → «повер», «навушники» і «навушнки» (описка) → «навуш».
# 0 — без зведення (для експерименту в compare/).
STEM_LEN = int(os.getenv("KEYWORD_STEM_LEN", "5"))
K1 = float(os.getenv("BM25_K1", "1.5"))
B = float(os.getenv("BM25_B", "0.75"))

_WORD = re.compile(r"\w+(?:-\w+)*")
_APOSTROPHE = re.compile(r"(?<=\w)['’ʼ`](?=\w)")
_CYRILLIC = re.compile(r"^[а-яіїєґ]+$")


@dataclass
class KeywordIndex:
    """BM25-індекс: частоти слів у кожному фрагменті, кількість фрагментів
    зі словом (df) та довжини фрагментів."""

    chunks: list[Chunk]
    extra: dict = field(default_factory=dict)


def tokenize(text: str) -> list[str]:
    """Нижній регістр; апостроф усередині слова прибираємо («звʼязок» =
    «звязок»); слово — літери/цифри, дефіс усередині лишає складений токен
    цілим (`or-x2-blk`) і додає його частини (`or`, `x2`, `blk`), щоб
    знаходило і за повним артикулом, і за шматком. Кириличні слова
    зводяться до основи (STEM_LEN)."""
    text = _APOSTROPHE.sub("", text.casefold())
    tokens: list[str] = []
    for word in _WORD.findall(text):
        parts = [word] + (word.split("-") if "-" in word else [])
        for part in parts:
            if STEM_LEN and len(part) > STEM_LEN and _CYRILLIC.match(part):
                part = part[:STEM_LEN]
            tokens.append(part)
    return tokens


def build(chunks: list[Chunk]) -> KeywordIndex:
    """Індекс за словами з тих самих фрагментів (з префіксом «Документ/Розділ»)."""
    tfs = [Counter(tokenize(c.text)) for c in chunks]
    df: Counter = Counter()
    for tf in tfs:
        df.update(tf.keys())
    lengths = np.array([sum(tf.values()) for tf in tfs], dtype=np.float64)
    avgdl = float(lengths.mean()) if len(lengths) else 0.0
    return KeywordIndex(chunks=chunks, extra={"tfs": tfs, "df": df,
                                              "lengths": lengths, "avgdl": avgdl})


def search(
    index: KeywordIndex,
    query: str,
    top_k: int = DEFAULT_TOP_K,
    filters: dict | None = None,
) -> list[Hit]:
    """BM25 (Okapi). Оцінка — сума по словах запиту idf × насичена частота,
    з поправкою на довжину фрагмента. Одиниці — «папуги» BM25: залежать від
    колекції й запиту, а не від шкали [-1, 1], тож з косинусом їх порівнювати
    не можна (для злиття — RRF за рангами або нормалізація оцінок).
    Фільтри — ті самі й до ранжування; фрагменти без жодного збігу
    (оцінка 0) у видачу не потрапляють."""
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise SearchError("top_k має бути цілим числом ≥ 1")
    terms = list(dict.fromkeys(tokenize(query)))  # унікальні, у порядку появи
    if not terms:
        return []
    mask = filter_mask(index.chunks, filters)
    tfs, df = index.extra["tfs"], index.extra["df"]
    lengths, avgdl = index.extra["lengths"], index.extra["avgdl"]
    n = len(index.chunks)
    scores = np.zeros(n)
    for term in terms:
        if term not in df:
            continue
        idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
        for i in np.flatnonzero(mask):
            f = tfs[i].get(term, 0)
            if f:
                norm = K1 * (1 - B + B * lengths[i] / avgdl)
                scores[i] += idf * f * (K1 + 1) / (f + norm)
    order = [i for i in np.argsort(-scores, kind="stable") if mask[i] and scores[i] > 0]
    return [Hit(chunk=index.chunks[i], score=float(scores[i])) for i in order[:top_k]]
