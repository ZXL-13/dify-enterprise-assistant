"""知识库（分段 + 检索）与分类器测试。"""
from app import nlu, sentiment
from app.knowledge_base import KnowledgeBase, tokenize


def test_kb_parse_and_chunk_stats():
    kb = KnowledgeBase()
    stats = kb.stats()
    assert stats["documents"] == 5
    assert stats["chunks"] == 19
    assert stats["by_category"] == {"hr": 8, "it": 4, "finance": 4, "admin": 3}


def test_kb_search_annual_leave():
    kb = KnowledgeBase()
    top = kb.search("年假有几天，没休完可以转到明年吗")[0]
    assert top["chunk"].section == "年假"
    assert top["chunk"].doc == "员工请假与考勤制度"
    assert top["chunk"].category == "hr"


def test_kb_search_travel_standard_with_category_filter():
    kb = KnowledgeBase()
    hits = kb.search("出差住宿标准是多少", category="finance")
    assert hits and hits[0]["chunk"].section == "差旅标准"
    # 限定 hr 分类时不应返回 finance 的内容
    assert all(h["chunk"].category == "hr" for h in kb.search("出差住宿标准", category="hr"))


def test_kb_search_it_and_admin():
    kb = KnowledgeBase()
    assert kb.search("VPN 连不上怎么办")[0]["chunk"].section == "VPN 与远程办公"
    assert kb.search("会议室怎么预订", category="admin")[0]["chunk"].section == "会议室预订"


def test_kb_unrelated_query_keeps_low_score():
    kb = KnowledgeBase()
    hits = kb.search("今天食堂中午吃什么", min_score=0.0)
    assert not hits or hits[0]["score"] < 1.0


def test_tokenize_mixed():
    tokens = tokenize("VPN密码")
    assert "vpn" in tokens and "密码" in tokens


def test_nlu_classify():
    assert nlu.classify("年假还有几天")["category"] == "hr"
    assert nlu.classify("VPN 连不上了")["category"] == "it"
    assert nlu.classify("差旅住宿能报销多少")["category"] == "finance"
    assert nlu.classify("你好呀")["category"] == "general"


def test_sentiment():
    assert sentiment.analyze("谢谢，问题解决了")[0] == "positive"
    assert sentiment.analyze("VPN 一直连不上，太差劲了")[0] == "negative"
    assert sentiment.analyze("请问年假有几天")[0] == "neutral"