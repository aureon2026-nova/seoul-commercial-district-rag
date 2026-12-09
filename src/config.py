from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    raw: dict

    @classmethod
    def load(cls) -> "Settings":
        with (ROOT / "config" / "settings.yaml").open(encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        if raw.get("free_only") is not True:
            raise RuntimeError("This project requires free_only=true.")
        return cls(raw)

    def path(self, key: str) -> Path:
        return ROOT / self.raw["paths"][key]

    def env(self, name: str, required: bool = True) -> str | None:
        # 1. 로컬 환경변수 및 .env 파일 우선 확인
        value = os.getenv(name)

        # 2. 값이 없으면 Streamlit Cloud Secrets 확인
        if not value:
            try:
                import streamlit as st
                value = st.secrets.get(name)
            except Exception:
                value = None

        if value is not None:
            value = str(value)

        if required and not value:
            raise RuntimeError(
                f"Missing {name}. Configure it in .env or Streamlit Secrets."
            )
        return value   

    def model(self, env_name: str, section: str, key: str) -> str:
        value = self.env(env_name, required=False) or self.raw[section][key]
        allowlists = {
            "LLM_MODEL": {"gemini-3.5-flash-lite"},
            "EMBEDDING_MODEL": {"gemini-embedding-001"},
        }
        if value not in allowlists.get(env_name, set()):
            raise RuntimeError(f"{env_name} is outside the approved free-model allowlist: {value}")
        return value

    def require_free_ack(self, name: str, expected: str) -> None:
        if self.env(name, required=False) != expected:
            raise RuntimeError(
                f"Before API use, verify the account is on the free tier and set {name}={expected} in .env. "
                "This application will not upgrade billing or switch to a paid provider."
            )

    def require_gemini_provider(self) -> None:
        provider = (self.env("LLM_PROVIDER", required=False) or "gemini").lower()
        if provider != "gemini":
            raise RuntimeError("Only LLM_PROVIDER=gemini is allowed in this free-only project.")


SETTINGS = Settings.load()
