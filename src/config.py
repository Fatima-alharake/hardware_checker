from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass
class AppConfig:
    neo4j_uri: str = field(default_factory=lambda: os.getenv("NEO4J_URI", "bolt://localhost:7687").strip())
    neo4j_user: str = field(default_factory=lambda: os.getenv("NEO4J_USER", "neo4j").strip())
    neo4j_password: str = field(default_factory=lambda: os.getenv("NEO4J_PASSWORD", "password").strip())
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip())

    @property
    def sample_specs_dir(self) -> Path:
        return PROJECT_ROOT / "data" / "sample_specs"