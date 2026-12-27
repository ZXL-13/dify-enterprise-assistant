"""知识库服务：文档解析 → 按小节分块(chunk) → 中文 bigram + BM25 检索 → 按分类过滤。

对应 Dify 里的「知识库」：Dify 负责上传文档、分段、向量化；这里用零依赖的 BM25 复刻同样的流程。
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from .data.kb_docs import DOCS

_ASCII_WORD = re.compile(r"[a-z0-9]+")
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
_CATEGORY_RE = re.compile(r"^分类[:：]\s*(\w+)")


def tokenize(text: str) -> list[str]:
    text = (text or "").lower()
    tokens = _ASCII_WORD.findall(text)
    for run in _CJK_RUN.findall(text):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    return tokens


@dataclass
class Chunk:
    id: str
    doc: str  # 文档标题（不含 .md）
    category: str  # hr / it / finance / admin
    section: str  # 小节标题
    text: str
    tokens: list[str] = field(default_factory=list)

    @property
    def citation(self) -> str:
        return f"《{self.doc}》· {self.section}"


class KnowledgeBase:
    def __init__(self, docs: dict[str, str] | None = None, top_k: int = 3, min_score: float = 0.8) -> None:
        self.top_k = top_k
        self.min_score = min_score
        self.chunks: list[Chunk] = []
        self._load(docs if docs is not None else DOCS)
        self._build_index()

    # ---------- 文档解析 / 分段 ----------
    def _load(self, docs: dict[str, str]) -> None:
        for filename, raw in docs.items():
            title = filename.rsplit(".", 1)[0]
            category = "general"
            sections: list[tuple[str, str]] = []
            cur_title, buf = None, []

            for line in raw.splitlines():
                s = line.strip()
                if s.startswith("# ") and not s.startswith("## "):
                    title = s[2:].strip()
                elif _CATEGORY_RE.match(s):
                    category = _CATEGORY_RE.match(s).group(1)
                elif s.startswith("## "):
                    if cur_title:
                        sections.append((cur_title, "\n".join(buf).strip()))
                    cur_title, buf = s[3:].strip(), []
                elif s:
                    buf.append(s)
            if cur_title:
                sections.append((cur_title, "\n".join(buf).strip()))

            for i, (sec, body) in enumerate(sections, 1):
                if not body:
                    continue
                self.chunks.append(Chunk(id=f"{filename}#{i}", doc=title, category=category,
                                         section=sec, text=body, tokens=tokenize(f"{sec} {body}")))

    def _build_index(self) -> None:
        self._df: dict[str, int] = {}
        for c in self.chunks:
            for t in set(c.tokens):
                self._df[t] = self._df.get(t, 0) + 1
        self._n = len(self.chunks)
        self._avgdl = sum(len(c.tokens) for c in self.chunks) / max(1, self._n)

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        return math.log(1 + (self._n - df + 0.5) / (df + 0.5))

    def _score(self, q_tokens: list[str], chunk: Chunk) -> float:
        k1, b = 1.5, 0.75
        tf: dict[str, int] = {}
        for t in chunk.tokens:
            tf[t] = tf.get(t, 0) + 1
        dl = len(chunk.tokens)
        score = 0.0
        for q in set(q_tokens):
            f = tf.get(q, 0)
            if f:
                score += self._idf(q) * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / self._avgdl))
        return score

    # ---------- 检索 ----------
    def search(self, query: str, category: str | None = None, top_k: int | None = None,
               min_score: float | None = None) -> list[dict]:
        q = (query or "").strip()
        if not q:
            return []
        q_tokens = tokenize(q)
        top_k = top_k or self.top_k
        min_score = self.min_score if min_score is None else min_score
        cat = category if category and category != "general" else None
        results = []
        for chunk in self.chunks:
            if cat and chunk.category != cat:
                continue
            s = self._score(q_tokens, chunk)
            if s >= min_score:
                results.append({"chunk": chunk, "score": round(s, 3)})
        results.sort(key=lambda r: -r["score"])
        return results[:top_k]

    def stats(self) -> dict:
        by_cat: dict[str, int] = {}
        for c in self.chunks:
            by_cat[c.category] = by_cat.get(c.category, 0) + 1
        return {"documents": len({c.doc for c in self.chunks}), "chunks": len(self.chunks), "by_category": by_cat}