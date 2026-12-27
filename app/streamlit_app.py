"""Streamlit 界面：本地工作流引擎 / Dify API 双模式对话 + 工作流 trace + 参考来源 + 服务台数据。

启动：streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.chat_service import ChatService  # noqa: E402
from app.config import Settings  # noqa: E402

st.set_page_config(page_title="企业智能体助手 · Dify 工作流", page_icon="🏢", layout="wide")

EXAMPLES = [
    ("人事 · 年假", "年假有几天？没休完可以转到明年吗"),
    ("人事 · 病假", "病假需要医院证明吗？病假工资怎么发"),
    ("IT · VPN", "VPN 连不上怎么办，服务器地址是什么"),
    ("IT · 设备", "电脑蓝屏了怎么报修，备用机怎么借"),
    ("财务 · 差旅", "去上海出差住宿标准是多少，餐补一天多少"),
    ("财务 · 报销", "报销流程是什么，发票抬头有什么要求"),
    ("行政 · 会议室", "会议室怎么预订，能订几个小时"),
    ("兜底 · 知识库没有", "今天食堂中午吃什么"),
    ("通用 · 无分类词", "你好，你能帮我做什么"),
]


@st.cache_resource
def get_service() -> ChatService:
    return ChatService(Settings.from_env())


svc = get_service()

with st.sidebar:
    st.header("⚙️ 运行设置")
    user_id = st.text_input("员工 ID", value="u001")
    dify_ok = bool(getattr(svc.dify, "configured", False))
    mode_label = st.radio(
        "回答引擎",
        ["自动（Dify 可用则用 Dify，否则本地工作流）", "本地工作流引擎（YAML DSL）", "Dify API"],
        index=0,
        help="Dify API 需要在 .env 配置 DIFY_API_KEY；本地工作流引擎无需配置即可运行。",
    )
    mode = {"自动": "auto", "本地": "local", "Dify": "dify"}[[k for k in ("自动", "本地", "Dify") if mode_label.startswith(k)][0]]
    st.caption(f"Dify API Key：{'已配置 ✅' if dify_ok else '未配置（.env 填 DIFY_API_KEY）'}")
    st.caption(f"LLM Provider：`{getattr(svc.engine.llm, 'provider', 'offline-template')}`")
    st.caption(f"工作流：`{Path(svc.settings.workflow_path).name}`")
    kb_stats = svc.engine.kb.stats()
    st.caption(f"知识库：{kb_stats['documents']} 篇文档 / {kb_stats['chunks']} 个分段 {kb_stats['by_category']}")

    if st.button("🔄 新会话", use_container_width=True):
        st.session_state.conversation_id = None
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("📊 服务台数据")
    stats = svc.stats()
    c1, c2 = st.columns(2)
    c1.metric("会话数", stats["conversations"])
    c2.metric("消息数", stats["messages"])
    c1.metric("累计 Tokens", stats["total_tokens"])
    c2.metric("平均耗时", f"{stats['avg_latency_ms']} ms")
    if stats["intent_distribution"]:
        st.caption("意图分布：" + "、".join(f"{k}×{v}" for k, v in stats["intent_distribution"].items()))

    st.divider()
    st.subheader("🧪 示例问题")
    for label, q in EXAMPLES:
        if st.button(f"{label}｜{q[:14]}…", key=f"ex_{q}", use_container_width=True):
            st.session_state.queued_input = q

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("🏢 企业智能体助手 · Dify 工作流")
st.caption("问题分类(question-classifier) → 知识库检索(knowledge-retrieval) → 条件分支(if-else) → 大模型生成(llm) → 回答(answer)")

for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar="🧑‍💼" if m["role"] == "user" else "🏢"):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            meta = m.get("meta", {})
            st.caption(f"分类：{meta.get('intent_name')}（{meta.get('intent')}，置信度 {meta.get('confidence')}）｜"
                       f"情感：{meta.get('sentiment')}｜Tokens：{meta.get('tokens')}｜耗时：{meta.get('latency_ms')} ms｜"
                       f"模式：{meta.get('mode')}（{meta.get('provider')}）")
            if meta.get("trace"):
                with st.expander("查看工作流执行链路（trace）"):
                    for step in meta["trace"]:
                        st.markdown(f"**{step.get('title')}** `{step.get('type')}` · {step.get('elapsed_ms', 0)} ms")
                        st.code(str(step.get("output")), language=None)

prompt = st.chat_input("向企业助手提问：请假、报销、VPN、会议室……") or st.session_state.pop("queued_input", None)

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑‍💼"):
        st.markdown(prompt)
    with st.chat_message("assistant", avatar="🏢"):
        with st.spinner("工作流执行中…"):
            reply = svc.send(user_id, prompt, conversation_id=st.session_state.conversation_id, mode=mode)
        st.session_state.conversation_id = reply.conversation_id
        st.markdown(reply.reply)
        st.caption(f"分类：{reply.intent_name}（{reply.intent}，置信度 {reply.confidence}）｜情感：{reply.sentiment}｜"
                   f"Tokens：{reply.tokens}｜耗时：{reply.latency_ms} ms｜模式：{reply.mode}（{reply.provider}）")
        if reply.sources:
            st.caption("📚 引用来源：" + "；".join(reply.sources))
        if reply.trace:
            with st.expander("查看工作流执行链路（trace）"):
                for step in reply.trace:
                    st.markdown(f"**{step.get('title')}** `{step.get('type')}` · {step.get('elapsed_ms', 0)} ms")
                    st.code(str(step.get("output")), language=None)
    st.session_state.messages.append({"role": "assistant", "content": reply.reply, "meta": reply.to_dict()})
    st.rerun()