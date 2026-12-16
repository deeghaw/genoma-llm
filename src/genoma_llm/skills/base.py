"""Contrato comum para habilidades executáveis."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SkillSpec:
    id: str
    name: str
    description: str
    capabilities: tuple[str, ...]
    requirements: tuple[str, ...]
    examples: tuple[str, ...]
    status: str = "disponivel"


@dataclass
class SkillResult:
    text: str
    evidence: list[str] = field(default_factory=list)
    success: bool = True
    confidence: float = 1.0
    metadata: dict = field(default_factory=dict)


class Skill:
    spec: SkillSpec

    def run(self, value: str) -> SkillResult:
        raise NotImplementedError
