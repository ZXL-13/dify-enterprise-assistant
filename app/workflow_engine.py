"""本地工作流引擎：解析并执行 YAML DSL（Dify 工作流的精简版）。

支持的节点：start / question-classifier / knowledge-retrieval / if-else / llm / answer / end。
变量引用语法 `{{node_id.field}}`；每次执行返回完整 trace（每个节点的输入输出与耗时）。
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .knowledge_base import KnowledgeBase
from .llm import OfflineLLM

DEFAULT_DSL = Path(__file__).resolve().parents[1] / "workflows" / "enterprise_assistant.yml"
_VAR_RE = re.compile(r"\{\{\s*([\w\u4e00-\u9fff]+)\.([\w\u4e00-\u9fff]+)\s*\}\}")
NODE_TYPES = {"start", "question-classifier", "knowledge-retrieval", "if-else", "llm", "answer", "end"}
METRIC_FIELDS = {"top_score", "hit_count", "confidence", "result"}


class WorkflowError(Exception):
    pass


@dataclass
class WorkflowResult:
    answer: str
    category: str = "general"
    category_name: str = ""
    confidence: float = 0.0
    sources: list[str] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    tokens: int = 0
    latency_ms: int = 0
    provider: str = "offline-template"


class WorkflowEngine:
    def __init__(self, dsl_path: str | Path | None = None, kb: KnowledgeBase | None = None,
                 llm=None, dsl: dict | None = None) -> None:
        path = Path(dsl_path or DEFAULT_DSL)
        self.dsl: dict = dsl if dsl is not None else yaml.safe_load(path.read_text(encoding="utf-8"))
        self.nodes: dict[str, dict] = {n["id"]: n for n in self.dsl["workflow"]["graph"]["nodes"]}
        self.start_id = self._validate()
        self.kb = kb or KnowledgeBase()
        self.llm = llm or OfflineLLM()

    # ---------- 校验 ----------
    def _validate(self) -> str:
        nodes = self.nodes
        if not nodes:
            raise WorkflowError("工作流没有任何节点")
        starts = [nid for nid, n in nodes.items() if n.get("type") == "start"]
        if len(starts) != 1:
            raise WorkflowError(f"工作流必须有且仅有一个 start 节点，当前 {len(starts)} 个")
        for nid, n in nodes.items():
            typ = n.get("type")
            if typ not in NODE_TYPES:
                raise WorkflowError(f"节点 {nid} 类型不支持：{typ}")
            for ref_key in ("next", "then", "else"):
                ref = n.get(ref_key)
                if ref and ref not in nodes:
                    raise WorkflowError(f"节点 {nid} 的 {ref_key} 指向不存在的节点 {ref}")
            if typ == "end" and n.get("next"):
                raise WorkflowError(f"end 节点 {nid} 不能再有 next")
        if not any(n.get("type") == "answer" for n in nodes.values()):
            raise WorkflowError("工作流至少需要一个 answer 节点")
        return starts[0]

    # ---------- 变量渲染 ----------
    @staticmethod
    def _render(template: str, variables: dict) -> str:
        if template is None:
            return ""

        def repl(m: re.Match) -> str:
            node_id, field_name = m.group(1), m.group(2)
            value = (variables.get(node_id) or {}).get(field_name, "")
            if value is None:
                return ""
            if isinstance(value, float):
                return f"{value:.3f}"
            return str(value)

        return _VAR_RE.sub(repl, str(template))

    # ---------- 节点实现 ----------
    @staticmethod
    def _classify(node: dict, query: str) -> dict:
        classes = node.get("classes", [])
        low = query.lower()
        best_cls, best_hits = None, []
        for cls in classes:
            hits = [k for k in cls.get("keywords", []) if k and str(k).lower() in low]
            if len(hits) > len(best_hits):
                best_cls, best_hits = cls, hits
        if best_cls is None or not best_hits:
            default_id = node.get("default", "general")
            best_cls = next((c for c in classes if c["id"] == default_id), classes[0] if classes else {"id": "general", "name": "通用问答"})
            return {"category": best_cls["id"], "category_name": best_cls["name"], "confidence": 0.35, "matched": []}
        return {"category": best_cls["id"], "category_name": best_cls["name"], "confidence": round(min(0.95, 0.6 + 0.1 * len(best_hits)), 2), "matched": best_hits}

    def _retrieve(self, node: dict, variables: dict) -> dict:
        query = self._render(node.get("query", "{{start.query}}"), variables).strip()
        category = self._render(node.get("category", ""), variables).strip() or None
        top_k = int(node.get("top_k", 3))
        # 先取全部候选（不做阈值过滤），由下游 if-else 根据 top_score 决定分支
        hits = self.kb.search(query, category=category, top_k=top_k, min_score=0.0)
        chunks = [{"id": h["chunk"].id, "doc": h["chunk"].doc, "section": h["chunk"].section,
                   "text": h["chunk"].text, "score": h["score"], "citation": h["chunk"].citation,
                   "category": h["chunk"].category} for h in hits]
        context = "\n".join(f"[{i}] {c['citation']}（相关度 {c['score']}）\n{c['text']}" for i, c in enumerate(chunks, 1))
        sources = [f"《{c['doc']}》· {c['section']}" for c in chunks if c["score"] >= 1.0][:2]
        return {"chunks": chunks, "context": context or "（无检索结果）",
                "top_score": chunks[0]["score"] if chunks else 0.0, "hit_count": len(chunks),
                "sources": ("📖 参考：" + "；".join(sources)) if sources else ""}

    @staticmethod
    def _eval_condition(cond: dict, variables: dict) -> bool:
        var = WorkflowEngine._render(str(cond.get("variable", "")), variables).strip()
        op = cond.get("operator", "==")
        target = cond.get("value")
        try:
            left: Any = float(var)
            right: Any = float(target)
        except (TypeError, ValueError):
            left, right = var, str(target)
        try:
            if op == ">=":
                return left >= right
            if op == ">":
                return left > right
            if op == "<=":
                return left <= right
            if op == "<":
                return left < right
            if op == "==":
                return left == right
            if op == "!=":
                return left != right
            if op == "contains":
                return str(right) in str(left)
        except TypeError:
            return False
        raise WorkflowError(f"不支持的运算符：{op}")

    # ---------- 执行 ----------
    def run(self, query: str, user_id: str = "anonymous", max_steps: int = 20) -> WorkflowResult:
        t_start = time.perf_counter()
        variables: dict[str, dict] = {}
        trace: list[dict] = []
        tokens = 0
        provider = getattr(self.llm, "provider", "offline-template")
        node_id: str | None = self.start_id
        steps = 0

        while node_id:
            steps += 1
            if steps > max_steps:
                raise WorkflowError(f"工作流执行超过 {max_steps} 步，可能存在环路")
            node = self.nodes[node_id]
            typ = node["type"]
            t0 = time.perf_counter()
            branch_next: str | None = None

            if typ == "start":
                out = {"query": query, "user_id": user_id}
            elif typ == "question-classifier":
                out = self._classify(node, query)
            elif typ == "knowledge-retrieval":
                out = self._retrieve(node, variables)
            elif typ == "if-else":
                ok = all(self._eval_condition(c, variables) for c in node.get("conditions", []))
                out = {"result": ok}
                branch_next = node.get("then") if ok else node.get("else")
            elif typ == "llm":
                system = self._render(node.get("system", ""), variables)
                prompt = self._render(node.get("prompt", ""), variables)
                res = self.llm.generate(system, prompt, variables)
                tokens += res.total_tokens
                provider = res.provider
                out = {"text": res.text, "provider": res.provider, "tokens": res.total_tokens}
            elif typ == "answer":
                out = {"answer": self._render(node.get("answer", ""), variables).strip()}
            else:  # end
                out = {}

            elapsed = round((time.perf_counter() - t0) * 1000, 1)
            variables[node_id] = out
            trace.append({"node_id": node_id, "title": node.get("title", typ), "type": typ,
                          "output": self._summarize(typ, out), "elapsed_ms": elapsed})

            if typ == "end":
                break
            node_id = branch_next if typ == "if-else" else node.get("next")

        answer = ""
        for nid in reversed(list(variables)):
            if self.nodes[nid]["type"] == "answer" and variables[nid].get("answer"):
                answer = variables[nid]["answer"]
                break
        cls = variables.get("classify", {})
        ret = variables.get("retrieve", {})
        sources = [c["citation"] + f"（{c['score']}）" for c in ret.get("chunks", []) if c["score"] >= 1.0][:3]
        return WorkflowResult(answer=answer, category=cls.get("category", "general"),
                              category_name=cls.get("category_name", ""), confidence=cls.get("confidence", 0.0),
                              sources=sources, trace=trace, tokens=tokens,
                              latency_ms=round((time.perf_counter() - t_start) * 1000), provider=provider)

    @staticmethod
    def _summarize(typ: str, out: dict) -> Any:
        if typ == "answer":
            text = out.get("answer", "")
            return text if len(text) <= 120 else text[:120] + "…"
        if typ == "llm":
            text = out.get("text", "")
            return {"provider": out.get("provider"), "tokens": out.get("tokens"),
                    "text": text if len(text) <= 120 else text[:120] + "…"}
        if typ == "knowledge-retrieval":
            return {"top_score": out.get("top_score"), "hit_count": out.get("hit_count"),
                    "top_citation": (out.get("chunks") or [{}])[0].get("citation") if out.get("chunks") else None}
        if typ == "question-classifier":
            return {k: out.get(k) for k in ("category", "category_name", "confidence", "matched")}
        if typ == "if-else":
            return {"result": out.get("result")}
        return out