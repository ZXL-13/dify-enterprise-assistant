"""本地工作流引擎测试：完整链路、分支、变量渲染、DSL 校验。"""
import pytest

from app.workflow_engine import WorkflowEngine, WorkflowError

ROOT_NODES = [
    {"id": "start", "type": "start", "title": "开始", "next": "classify"},
    {"id": "classify", "type": "question-classifier", "title": "分类", "default": "general",
     "classes": [{"id": "hr", "name": "人事", "keywords": ["年假"]}, {"id": "general", "name": "通用", "keywords": []}],
     "next": "retrieve"},
    {"id": "retrieve", "type": "knowledge-retrieval", "title": "检索", "query": "{{start.query}}",
     "category": "{{classify.category}}", "top_k": 3, "next": "check"},
    {"id": "check", "type": "if-else", "title": "判断", "conditions": [{"variable": "{{retrieve.top_score}}", "operator": ">=", "value": 1.0}],
     "then": "generate", "else": "fallback"},
    {"id": "generate", "type": "llm", "title": "生成", "system": "sys", "prompt": "问题：{{start.query}}\n{{retrieve.context}}", "next": "final"},
    {"id": "fallback", "type": "llm", "title": "兜底", "system": "sys", "prompt": "问题：{{start.query}}\n知识库没有检索到依据，请说明", "next": "final"},
    {"id": "final", "type": "answer", "title": "输出", "answer": "{{generate.text}}{{fallback.text}}\n{{retrieve.sources}}", "next": "end"},
    {"id": "end", "type": "end", "title": "结束"},
]


def make_engine(nodes=None) -> WorkflowEngine:
    return WorkflowEngine(dsl={"workflow": {"graph": {"nodes": nodes or ROOT_NODES}}})


def test_full_hr_path():
    res = make_engine().run("年假有几天？没休完可以转到明年吗")
    assert res.category == "hr" and res.category_name == "人事"
    assert "年假" in res.answer and "5 天" in res.answer and "结转" in res.answer
    assert res.sources and "员工请假与考勤制度" in res.sources[0]
    assert res.tokens > 0 and res.provider == "offline-template"
    node_ids = [t["node_id"] for t in res.trace]
    assert node_ids == ["start", "classify", "retrieve", "check", "generate", "final", "end"]
    assert "{{" not in res.answer


def test_fallback_path_when_no_evidence():
    res = make_engine().run("今天食堂中午吃什么")
    node_ids = [t["node_id"] for t in res.trace]
    assert res.category == "general"
    assert "fallback" in node_ids and "generate" not in node_ids
    assert "没有查到" in res.answer
    assert res.sources == []


def test_retrieve_is_filtered_by_category():
    # "年假" 属于 hr；若分类器把问题分到 general，就不做分类过滤
    res = make_engine().run("年假")
    retrieve = next(t for t in res.trace if t["node_id"] == "retrieve")
    assert retrieve["output"]["hit_count"] >= 1


def test_variable_render_handles_missing_fields():
    eng = make_engine()
    assert eng._render("A{{no_such.field}}B", {}) == "AB"
    assert eng._render("{{x.score}}", {"x": {"score": 1.23456}}) == "1.235"


def test_validation_errors():
    with pytest.raises(WorkflowError):
        make_engine(nodes=[{"id": "a", "type": "answer", "answer": "hi", "next": "a"}])  # 没有 start
    with pytest.raises(WorkflowError):
        make_engine(nodes=[{"id": "s", "type": "start", "next": "z"}])  # next 不存在
    with pytest.raises(WorkflowError):
        make_engine(nodes=[{"id": "s", "type": "start", "next": "t"}, {"id": "t", "type": "magic"}])  # 未知类型
    with pytest.raises(WorkflowError):
        make_engine(nodes=[{"id": "s", "type": "start", "next": "e"}, {"id": "e", "type": "end", "next": "s"}])  # end 有 next


def test_loop_guard():
    nodes = [
        {"id": "start", "type": "start", "next": "a"},
        {"id": "a", "type": "answer", "answer": "loop", "next": "a"},
    ]
    with pytest.raises(WorkflowError):
        make_engine(nodes).run("hi", max_steps=5)


def test_default_dsl_runs_finance_question():
    res = WorkflowEngine().run("去上海出差住宿标准是多少？")
    assert res.category == "finance"
    assert "500" in res.answer and "350" in res.answer
    assert res.sources and "差旅标准" in res.sources[0]