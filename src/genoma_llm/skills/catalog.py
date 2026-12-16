"""Catálogo de habilidades e registro local de desempenho."""
from __future__ import annotations

import json
import math
import threading
from datetime import datetime, timezone
from pathlib import Path

from .base import Skill, SkillResult, SkillSpec
from .math import MathSkill
from .research import LocalResearchSkill


_FUTURE_SKILLS = (
    SkillSpec(
        "programacao", "Programação",
        "Leitura e interpretação de código, ainda em desenvolvimento.",
        ("explicacao_de_codigo", "analise_de_algoritmos", "diagnostico_de_erros"),
        ("análise estática; execução de testes ainda não habilitada",),
        ("Explique este algoritmo",), status="em_desenvolvimento",
    ),
    SkillSpec(
        "organizacao", "Organização",
        "Listas, tarefas e acompanhamento de objetivos, ainda em desenvolvimento.",
        ("listas", "tarefas", "planejamento"),
        ("memória de objetivos local",),
        ("Organize minhas tarefas",), status="em_desenvolvimento",
    ),
)


class SkillCatalog:
    def __init__(self, skills: list[Skill], metrics_path: str | Path) -> None:
        self._skills = {skill.spec.id: skill for skill in skills}
        self.metrics_path = Path(metrics_path)
        self._lock = threading.RLock()
        self._metrics = self._read_metrics()

    def _read_metrics(self) -> dict:
        if not self.metrics_path.exists():
            return {}
        try:
            payload = json.loads(self.metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(
                f"Não foi possível ler métricas de habilidades: {error}"
            ) from error
        if not isinstance(payload, dict):
            raise RuntimeError("O arquivo de métricas de habilidades está inválido.")
        return payload

    def _save_metrics(self) -> None:
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.metrics_path.with_suffix(self.metrics_path.suffix + ".tmp")
        try:
            temporary.write_text(
                json.dumps(self._metrics, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            temporary.replace(self.metrics_path)
        except OSError:
            temporary.unlink(missing_ok=True)
            raise

    def execute(self, skill_id: str, value: str) -> SkillResult:
        if skill_id not in self._skills:
            raise ValueError(f"Habilidade indisponível: {skill_id}")
        skill = self._skills[skill_id]
        if not isinstance(value, str) or not value.strip() or len(value) > 1000:
            raise ValueError("A entrada precisa conter de 1 a 1.000 caracteres.")
        try:
            result = skill.run(value)
            if (not isinstance(result, SkillResult)
                    or not isinstance(result.text, str) or not result.text.strip()
                    or not isinstance(result.evidence, list)
                    or not all(isinstance(item, str) for item in result.evidence)
                    or not isinstance(result.success, bool)
                    or isinstance(result.confidence, bool)
                    or not isinstance(result.confidence, (int, float))
                    or not math.isfinite(result.confidence)
                    or not 0 <= result.confidence <= 1
                    or not isinstance(result.metadata, dict)):
                raise TypeError(f"A habilidade {skill_id} retornou saída inválida.")
            try:
                json.dumps(result.metadata, allow_nan=False)
            except (TypeError, ValueError) as error:
                raise TypeError(
                    f"A habilidade {skill_id} retornou metadados inválidos."
                ) from error
        except Exception as error:
            self._record(skill_id, value, False, str(error))
            raise
        self._record(skill_id, value, result.success, result.text)
        return result

    def _record(self, skill_id: str, value: str, success: bool, result: str) -> None:
        with self._lock:
            item = self._metrics.setdefault(skill_id, {
                "tests": 0, "successes": 0, "history": [],
            })
            item["tests"] += 1
            item["successes"] += int(success)
            item["history"].append({
                "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "success": success,
                "input": value[:200],
                "summary": result[:300],
            })
            item["history"] = item["history"][-50:]
            self._save_metrics()

    def list_skills(self) -> list[dict]:
        output = []
        for skill_id, skill in self._skills.items():
            spec = skill.spec
            metric = self._metrics.get(skill_id, {})
            tests = metric.get("tests", 0)
            successes = metric.get("successes", 0)
            rate = successes / tests if tests else None
            mastery = (
                "dominio estimado" if tests >= 10 and rate >= 0.85
                else "em desenvolvimento" if tests
                else "não avaliado"
            )
            output.append({
                "id": spec.id,
                "name": spec.name,
                "description": spec.description,
                "capabilities": list(spec.capabilities),
                "requirements": list(spec.requirements),
                "examples": list(spec.examples),
                "status": spec.status,
                "mastery": mastery,
                "tests": tests,
                "success_rate": rate,
                "history": list(metric.get("history", []))[-10:],
            })
        for spec in _FUTURE_SKILLS:
            output.append({
                "id": spec.id,
                "name": spec.name,
                "description": spec.description,
                "capabilities": list(spec.capabilities),
                "requirements": list(spec.requirements),
                "examples": list(spec.examples),
                "status": spec.status,
                "mastery": "em desenvolvimento",
                "tests": 0,
                "success_rate": None,
                "history": [],
            })
        return output


def build_default_catalog(
    metrics_path: str | Path = "data/skills/metrics.json",
    corpus_dir: str | Path = "data/wiki",
) -> SkillCatalog:
    return SkillCatalog(
        [MathSkill(), LocalResearchSkill(corpus_dir=corpus_dir)],
        metrics_path=metrics_path,
    )
