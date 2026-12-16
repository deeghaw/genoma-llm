"""Roteamento cognitivo para habilidades locais."""
from __future__ import annotations

from .intent import IntentClassifier
from .skills import SkillCatalog, SkillResult
from .skills.math import looks_like_math


class SkillRouter:
    def __init__(self, catalog: SkillCatalog,
                 classifier: IntentClassifier | None = None) -> None:
        self.catalog = catalog
        self.classifier = classifier or IntentClassifier()

    def math_candidate(self, text: str) -> bool:
        return (
            self.classifier.classify(text).intent == "tarefa_matematica"
            or looks_like_math(text)
        )

    def run_math(self, text: str) -> SkillResult:
        return self.catalog.execute("matematica", text)

    def run_research(self, text: str) -> SkillResult:
        return self.catalog.execute("pesquisa", text)
