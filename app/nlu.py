"""NLU 意图识别（给消息打意图标签用；工作流里的 question-classifier 节点是同一套思路）。"""
from __future__ import annotations

CATEGORIES: dict[str, dict] = {
    "hr": {"name": "人事制度", "keywords": ["请假", "年假", "病假", "事假", "调休", "考勤", "打卡", "工资", "社保", "公积金",
                                          "试用期", "转正", "入职", "离职", "体检", "商保", "产假", "婚假"]},
    "it": {"name": "IT 支持", "keywords": ["VPN", "vpn", "密码", "邮箱", "打印机", "网络", "wifi", "Wi-Fi", "电脑", "笔记本",
                                          "软件", "账号", "蓝屏", "会议室", "投屏", "门禁", "设备", "报修", "分机"]},
    "finance": {"name": "财务报销", "keywords": ["报销", "发票", "差旅", "住宿", "餐补", "借款", "备用金", "打款", "付款",
                                              "预算", "出差", "冲账", "抬头", "税号"]},
    "admin": {"name": "行政服务", "keywords": ["会议室预订", "工卡", "门禁卡", "访客", "快递", "办公用品", "前台"]},
}
DEFAULT_CATEGORY = "general"


def classify(text: str) -> dict:
    """返回 {category, category_name, confidence, matched}。"""
    low = (text or "").lower()
    best_cat, best_hits = None, []
    for cat, cfg in CATEGORIES.items():
        hits = [k for k in cfg["keywords"] if k.lower() in low]
        if len(hits) > len(best_hits):
            best_cat, best_hits = cat, hits
    if not best_cat or not best_hits:
        return {"category": DEFAULT_CATEGORY, "category_name": "通用问答", "confidence": 0.35, "matched": []}
    conf = min(0.95, 0.6 + 0.1 * len(best_hits))
    return {"category": best_cat, "category_name": CATEGORIES[best_cat]["name"], "confidence": round(conf, 2), "matched": best_hits}