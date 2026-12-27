"""全局配置：全部来自环境变量 / 仓库根目录 .env（无第三方依赖的极简 .env 读取）。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_dotenv(path: str | Path | None = None) -> None:
    """把 .env 里的 KEY=VALUE 读进 os.environ（不覆盖已存在的变量）。"""
    env_file = Path(path or ROOT / ".env")
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


@dataclass
class Settings:
    dify_api_key: str = ""
    dify_base_url: str = "https://api.dify.ai/v1"
    dify_dataset_id: str = ""
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"
    db_path: str = str(ROOT / "data" / "assistant.db")
    workflow_path: str = str(ROOT / "workflows" / "enterprise_assistant.yml")

    @property
    def dify_configured(self) -> bool:
        return bool(self.dify_api_key)

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        return cls(
            dify_api_key=os.getenv("DIFY_API_KEY", ""),
            dify_base_url=os.getenv("DIFY_BASE_URL", "https://api.dify.ai/v1"),
            dify_dataset_id=os.getenv("DIFY_DATASET_ID", ""),
            deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", ""),
            deepseek_base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
            db_path=os.getenv("ASSISTANT_DB_PATH", str(ROOT / "data" / "assistant.db")),
            workflow_path=os.getenv("WORKFLOW_PATH", str(ROOT / "workflows" / "enterprise_assistant.yml")),
        )