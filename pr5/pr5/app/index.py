"""Векторний індекс: зберігання векторів фрагментів і пошук найближчих.

Індекс — це вектори всіх фрагментів, самі фрагменти з метаданими й назва
моделі, якою вектори отримано. Він будується окремою командою
(`ingest.py`) і зберігається на диску, а застосунок при старті лише
читає його: перераховувати ембедінги колекції на кожен запуск — марна
трата часу, а на кожен запит — тим паче.

Веб-рівень (`app/main.py`) звертається сюди з вектором запиту й отримує
список влучень із оцінкою схожості. Звідки береться вектор — не справа
індексу; що показувати клієнтові — не його справа теж.

Функції нижче — заготовки. Реалізуйте їх самі, ухваливши рішення з
розділу 2 практичної роботи:

* яку міру схожості взяти й що зробити з векторами перед порівнянням;
* як шукати: перебір усіх векторів (для сотень фрагментів — цілком
  доречно) чи бібліотека наближеного пошуку;
* у якому вигляді зберігати індекс на диску і що обовʼязково покласти
  поруч із векторами, щоб потім не переплутати, чиї вони;
* де застосовувати фільтри за метаданими — до ранжування чи після — і що
  станеться з top-k у кожному з варіантів;
* що робити з кількома фрагментами одного документа у видачі;
* чи потрібен поріг схожості й звідки взяти його значення.
"""

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from .documents import CHUNK_OVERLAP, CHUNK_SIZE, Chunk

load_dotenv()

INDEX_DIR = Path(__file__).parent.parent / "index"

# Скільки результатів повертати за замовчуванням і чи відсікати слабкі.
# Порожній поріг означає «без порога».
DEFAULT_TOP_K = int(os.getenv("SEARCH_TOP_K", "5"))
_threshold = os.getenv("SIMILARITY_THRESHOLD", "").strip()
SIMILARITY_THRESHOLD: float | None = float(_threshold) if _threshold else None


@dataclass
class Hit:
    """Одне влучення пошуку: фрагмент і оцінка його схожості із запитом."""

    chunk: Chunk
    score: float


@dataclass
class SearchIndex:
    """Індекс у памʼяті.

    `vectors` — масив (кількість фрагментів × розмірність); рядок i
    відповідає `chunks[i]`. `model_name` — модель, якою отримано вектори:
    без неї індекс, збудований однією моделлю, мовчки шукатиме векторами
    іншої.
    """

    chunks: list[Chunk]
    vectors: np.ndarray
    model_name: str
    extra: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.chunks)


class IndexNotBuilt(Exception):
    """Індексу на диску немає або він пошкоджений; текст — що робити."""


class SearchError(ValueError):
    """Некоректні параметри пошуку (фільтр, top-k, вектор). Текст зрозумілий
    користувачеві, веб-рівень віддає його як є."""


FORMAT_VERSION = 1
_ANY = "*"


def build(chunks: list[Chunk], vectors: np.ndarray, model_name: str,
          extra: dict | None = None) -> SearchIndex:
    """Зібрати індекс: перевірити форму й нормалізувати вектори.

    Нормалізація до одиничної довжини робить косинусну схожість
    скалярним добутком: пошук — одне множення матриці на вектор.
    """
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise ValueError(f"векторів {vectors.shape} не відповідає {len(chunks)} фрагментам")
    if not chunks:
        raise ValueError("немає жодного фрагмента — перевірте папку docs/")
    if not model_name:
        raise ValueError("назва моделі обовʼязкова")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("є нульовий вектор")
    meta = {"dim": int(vectors.shape[1]), "count": len(chunks),
            "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    meta.update(extra or {})
    return SearchIndex(chunks=chunks, vectors=vectors / norms,
                       model_name=model_name, extra=meta)


def save(index: SearchIndex, path: Path = INDEX_DIR) -> None:
    """Зберегти: vectors.npy (float32), chunks.json (фрагменти з метаданими),
    meta.json (назва моделі, розмірність, параметри поділу, відбиток docs/)."""
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "vectors.npy", index.vectors)
    (path / "chunks.json").write_text(
        json.dumps([asdict(c) for c in index.chunks], ensure_ascii=False, indent=1),
        encoding="utf-8")
    meta = {"format": FORMAT_VERSION, "model_name": index.model_name, **index.extra}
    (path / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def load(path: Path = INDEX_DIR) -> SearchIndex:
    """Прочитати індекс. Усі проблеми — `IndexNotBuilt` з порадою."""
    hint = "виконайте python ingest.py"
    files = [path / n for n in ("vectors.npy", "chunks.json", "meta.json")]
    if not all(f.exists() for f in files):
        raise IndexNotBuilt(f"індекс не збудовано — {hint}")
    try:
        meta = json.loads(files[2].read_text(encoding="utf-8"))
        raw = json.loads(files[1].read_text(encoding="utf-8"))
        vectors = np.load(files[0])
        chunks = [Chunk(**c) for c in raw]
    except Exception as exc:  # noqa: BLE001
        raise IndexNotBuilt(f"індекс пошкоджено ({type(exc).__name__}) — {hint}") from exc
    if meta.get("format") != FORMAT_VERSION or not meta.get("model_name"):
        raise IndexNotBuilt(f"невідомий формат індексу — {hint}")
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise IndexNotBuilt(f"вектори й фрагменти не збігаються — {hint}")
    extra = {k: v for k, v in meta.items() if k not in ("format", "model_name")}
    return SearchIndex(chunks=chunks, vectors=vectors.astype(np.float32),
                       model_name=meta["model_name"], extra=extra)


def filterable_fields(chunks: list[Chunk]) -> list[str]:
    """Поля, за якими можна фільтрувати: метадані фрагментів і `source`."""
    fields = {"source"}
    for c in chunks:
        fields.update(c.metadata)
    return sorted(fields)


def filter_mask(chunks: list[Chunk], filters: dict | None) -> np.ndarray:
    """Булева маска дозволених фрагментів. Умови поєднуються через І;
    значення порівнюється без урахування регістру; список значень —
    «будь-яке з». Порожнє значення або `*` — без обмеження.
    Невідоме поле — `SearchError` (а не мовчки порожня видача)."""
    mask = np.ones(len(chunks), dtype=bool)
    if not filters:
        return mask
    known = filterable_fields(chunks)
    for key, wanted in filters.items():
        if key not in known:
            raise SearchError(f"невідоме поле фільтра «{key}»; доступні: {', '.join(known)}")
        values = wanted if isinstance(wanted, (list, tuple)) else [wanted]
        values = {str(v).strip().casefold() for v in values}
        if not values or values & {"", _ANY}:
            continue
        for i, c in enumerate(chunks):
            if mask[i]:
                have = c.source if key == "source" else c.metadata.get(key, "")
                mask[i] = str(have).strip().casefold() in values
    return mask


def search(
    index: SearchIndex,
    query_vector: np.ndarray,
    top_k: int = DEFAULT_TOP_K,
    filters: dict | None = None,
    threshold: float | None = SIMILARITY_THRESHOLD,
) -> list[Hit]:
    """top-k за косинусною схожістю.

    Фільтри застосовуються ДО ранжування: top-k береться серед дозволених
    фрагментів. Якщо фільтрувати після, з k найкращих загальних міг би
    лишитися нуль — хоча дозволені фрагменти є й лише ранжуються нижче.
    Поріг застосовується до вже відфільтрованих і може повернути менше за k
    (або нічого — «у базі цього немає»).
    """
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise SearchError("top_k має бути цілим числом ≥ 1")
    query_vector = np.asarray(query_vector, dtype=np.float32)
    if query_vector.shape != (index.vectors.shape[1],):
        raise SearchError(
            f"розмірність запиту {query_vector.shape} не збігається з індексом "
            f"({index.vectors.shape[1]}): модель інша — перебудуйте індекс")
    norm = np.linalg.norm(query_vector)
    if norm == 0:
        raise SearchError("нульовий вектор запиту")
    mask = filter_mask(index.chunks, filters)
    candidates = np.flatnonzero(mask)
    if candidates.size == 0:
        return []
    scores = index.vectors[candidates] @ (query_vector / norm)
    order = np.argsort(-scores, kind="stable")
    hits: list[Hit] = []
    for pos in order:
        score = float(scores[pos])
        if threshold is not None and score < threshold:
            break  # далі оцінки лише менші
        hits.append(Hit(chunk=index.chunks[candidates[pos]], score=score))
        if len(hits) >= top_k:
            break
    return hits
