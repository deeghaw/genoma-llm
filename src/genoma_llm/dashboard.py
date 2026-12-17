"""Interface local para acompanhar e operar o ciclo de vida da Maria."""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import traceback
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

from genoma_llm.classroom import (
    DEFAULT_MODEL,
    GeminiAPIError,
    GeminiTutor,
    LearningSession,
)
from genoma_llm.classroom_training import (
    checkpoint_version,
    train_on_lessons,
)
from genoma_llm.skill_router import SkillRouter
from genoma_llm.skills import SkillCatalog, build_default_catalog
from genoma_llm.skills.research import LocalResearchSkill


PROJECT_ROOT = Path(__file__).resolve().parents[2]
UI_FILE = PROJECT_ROOT / "ui" / "index.html"
PRESETS = {"leve", "metade", "crescimento"}
CHECKPOINTS = {
    f"checkpoint-{preset}.pt" for preset in PRESETS
} | {
    "checkpoint-experiencia.pt",
    "checkpoint-dialogo.pt",
    "checkpoint-semantico.pt",
}
V5_CHECKPOINT_RE = re.compile(r"^checkpoint-v5[\w.-]*\.pt$")
GENOME_V5_RE = re.compile(r"^genome-v5[\w.-]*\.json$")
FORAGE_MODES = {"curadoria", "gutenberg", "titulos", "busca", "arquivo",
                "dump"}
WIKIMEDIA_PROJECTS = {"wikipedia", "wikisource", "wikibooks"}
DEFAULT_CORPUS_SOURCE = "pt.wikipedia.org"


def _integer(payload: dict, key: str, default: int,
             minimum: int, maximum: int) -> int:
    value = payload.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} precisa ser um número inteiro.")
    if not minimum <= value <= maximum:
        raise ValueError(f"{key} precisa estar entre {minimum} e {maximum}.")
    return value


def _preset(payload: dict) -> str:
    value = payload.get("preset", "metade")
    if not isinstance(value, str) or value not in PRESETS:
        raise ValueError("Preset inválido.")
    return value


def _number(payload: dict, key: str, default: float,
            minimum: float, maximum: float) -> float:
    value = payload.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} precisa ser um número.")
    if not minimum <= value <= maximum:
        raise ValueError(f"{key} precisa estar entre {minimum} e {maximum}.")
    return value


def _checkpoint_signature(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def _v5_checkpoint_names() -> set[str]:
    """Checkpoints V5 existentes em data/ (checkpoint-v5*.pt)."""
    try:
        return {
            path.name
            for path in (PROJECT_ROOT / "data").glob("checkpoint-v5*.pt")
            if path.is_file()
        }
    except OSError:
        return set()


def _v5_checkpoint(payload: dict, default: str = "checkpoint-v5.pt") -> str:
    name = payload.get("checkpoint", default)
    if not isinstance(name, str) or not V5_CHECKPOINT_RE.fullmatch(name):
        raise ValueError("Checkpoint V5 inválido.")
    return name


def _genome_v5(payload: dict) -> str | None:
    """Genoma V5 pedido; None = o run_v5 usa o genoma padrão."""
    name = payload.get("genome")
    if name in (None, ""):
        return None
    if not isinstance(name, str) or not GENOME_V5_RE.fullmatch(name):
        raise ValueError("Genoma V5 inválido.")
    return name


def _checkpoint(payload: dict, preset: str) -> str:
    name = payload.get("checkpoint", f"checkpoint-{preset}.pt")
    if not isinstance(name, str) or name not in CHECKPOINTS:
        raise ValueError("Checkpoint inválido.")
    return name


def _practice_checkpoint(payload: dict, preset: str) -> str:
    """Origem de experiência/diálogo: aceita corpos V4 e V5."""
    name = payload.get("checkpoint", f"checkpoint-{preset}.pt")
    if not isinstance(name, str):
        raise ValueError("Checkpoint inválido.")
    if name in CHECKPOINTS or V5_CHECKPOINT_RE.fullmatch(name):
        return name
    raise ValueError("Checkpoint inválido.")


def _text(payload: dict, key: str, default=None, maximum: int = 500,
          required: bool = True) -> str:
    value = payload.get(key, default)
    if value is None:
        if required:
            raise ValueError(f"{key} precisa ser informado.")
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{key} precisa ser texto.")
    value = value.strip()
    if required and not value:
        raise ValueError(f"{key} não pode ficar vazio.")
    if len(value) > maximum or "\n" in value or "\r" in value:
        raise ValueError(f"{key} é longo demais ou contém quebra de linha.")
    return value


def _wikimedia_project(payload: dict) -> str:
    value = payload.get("source", "wikipedia")
    if not isinstance(value, str) or value not in WIKIMEDIA_PROJECTS:
        raise ValueError("Projeto Wikimedia inválido.")
    return value


def build_chat_prompt(messages: list, start: bool = False) -> str:
    """Monta o prompt do chat no mesmo formato ensinado em run_dialogue."""
    if not isinstance(messages, list) or len(messages) > 8:
        raise ValueError("Envie de 0 a 8 mensagens recentes para a conversa.")
    if start and messages:
        raise ValueError("Para a Maria iniciar, envie a conversa vazia.")
    if not start and not messages:
        raise ValueError("Envie de 1 a 8 mensagens recentes para a conversa.")
    parts = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in {
            "user", "assistant"
        }:
            raise ValueError("Papel de mensagem inválido.")
        content = message.get("content")
        if not isinstance(content, str) or len(content) > 1000:
            raise ValueError("Cada mensagem deve ter até 1.000 caracteres.")
        speaker = "Usuário" if message["role"] == "user" else "Maria"
        parts.append(f"{speaker}: {content.strip()}\n")
    if start:
        return "Maria:"
    if messages[-1].get("role") != "user":
        raise ValueError("A última mensagem precisa ser do usuário.")
    return "".join(parts) + "Maria:"


def build_command(action: str, payload: dict) -> list[str]:
    """Monta argumentos fixos para scripts permitidos, sem shell."""
    if not isinstance(payload, dict):
        raise ValueError("Os parâmetros precisam ser um objeto JSON.")

    if action == "evolve":
        return [
            sys.executable, "run_evolve.py",
            "--populacao", str(_integer(payload, "population", 6, 2, 16)),
            "--geracoes", str(_integer(payload, "generations", 3, 1, 10)),
            "--passos", str(_integer(payload, "steps", 150, 10, 2000)),
        ]
    if action == "train_v5":
        novo = payload.get("novo", False)
        resume = payload.get("resume", False)
        if not isinstance(novo, bool) or not isinstance(resume, bool):
            raise ValueError("novo e resume precisam ser booleanos.")
        if novo and resume:
            raise ValueError("novo e resume são excludentes.")
        genome_name = _genome_v5(payload)
        genome_path = (PROJECT_ROOT / "data" / genome_name
                       if genome_name else None)
        command = [sys.executable, "run_v5.py"]
        if genome_path is not None and genome_path.is_file():
            command += ["--genome", str(Path("data") / genome_name)]
        command += [
            "--budget-mib", str(_number(payload, "budget_mib", 64.0,
                                        4.0, 512.0)),
            "--steps", str(_integer(payload, "steps", 500, 10, 20000)),
            "--token-budget", str(_integer(payload, "token_budget", 16384,
                                           1024, 131072)),
            "--vram-frac", str(_number(payload, "vram_frac", 0.9,
                                       0.3, 0.98)),
            "--checkpoint", str(Path("data") / _v5_checkpoint(payload)),
        ]
        if payload.get("grad_checkpoint") is True:
            command.append("--grad-checkpoint")
        if novo:
            command.append("--novo")
        elif resume:
            command.append("--resume")
        return command
    if action == "evolve_v5":
        command = [
            sys.executable, "run_evolve_v5.py",
            "--populacao", str(_integer(payload, "population", 4, 2, 12)),
            "--geracoes", str(_integer(payload, "generations", 2, 1, 8)),
            "--passos", str(_integer(payload, "steps", 60, 10, 1000)),
            "--budget-mib", str(_number(payload, "budget_mib", 16.0,
                                         4.0, 128.0)),
            "--token-budget", str(_integer(payload, "token_budget", 8192,
                                           2048, 32768)),
            "--vram-frac", str(_number(payload, "vram_frac", 0.85,
                                       0.3, 0.98)),
            "--exemplos-semanticos", str(_integer(
                payload, "semantic_examples", 256, 1, 3000)),
            "--casos-semanticos", str(_integer(
                payload, "semantic_cases", 16, 1, 83)),
            "--peso-semantica", str(_number(
                payload, "semantic_weight", 1.5, 0.0, 10.0)),
        ]
        if payload.get("grad_checkpoint") is True:
            command.append("--grad-checkpoint")
        return command
    if action == "grow":
        out_name = payload.get("out")
        if out_name in (None, ""):
            stem = _v5_checkpoint(payload).removesuffix(".pt")
            out_name = f"{stem}-grown.pt"
        if not isinstance(out_name, str) or not V5_CHECKPOINT_RE.fullmatch(out_name):
            raise ValueError("Checkpoint de saída inválido.")
        command = [
            sys.executable, "run_grow.py",
            "--checkpoint", str(Path("data") / _v5_checkpoint(payload)),
            "--add-layers", str(_integer(payload, "add_layers", 2, 0, 32)),
            "--add-experts", str(_integer(payload, "add_experts", 0, 0, 2)),
            "--add-context", str(_integer(payload, "add_context", 0, 0, 1024)),
            "--seed", str(_integer(payload, "seed", 0, 0, 100000)),
            "--out", str(Path("data") / out_name),
        ]
        moe_experts = _integer(payload, "moe_experts", 0, 0, 32)
        if moe_experts:
            command += [
                "--moe-experts", str(moe_experts),
                "--moe-topk", str(_integer(payload, "moe_topk", 1, 1, 4)),
            ]
        return command
    if action == "grow_train":
        # Crescimento contínuo: expande o corpo e já retoma o treino
        # no descendente, numa única tarefa encadeada (run_grow_train).
        command = [
            sys.executable, "run_grow_train.py",
            "--checkpoint", str(Path("data") / _v5_checkpoint(payload)),
            "--add-layers", str(_integer(payload, "add_layers", 0, 0, 32)),
            "--add-experts", str(_integer(payload, "add_experts", 0, 0, 2)),
            "--add-context", str(_integer(payload, "add_context", 0, 0, 1024)),
            "--seed", str(_integer(payload, "seed", 0, 0, 100000)),
            "--steps", str(_integer(payload, "steps", 500, 10, 20000)),
            "--budget-mib", str(_number(payload, "budget_mib", 128.0,
                                        4.0, 512.0)),
            "--token-budget", str(_integer(payload, "token_budget", 16384,
                                           1024, 131072)),
            "--vram-frac", str(_number(payload, "vram_frac", 0.9,
                                       0.3, 0.98)),
        ]
        moe_experts = _integer(payload, "moe_experts", 0, 0, 32)
        if moe_experts:
            command += [
                "--moe-experts", str(moe_experts),
                "--moe-topk", str(_integer(payload, "moe_topk", 1, 1, 4)),
            ]
        if payload.get("grad_checkpoint") is True:
            command.append("--grad-checkpoint")
        return command
    if action == "curriculum":
        return [
            sys.executable, "run_curriculum.py",
            "--exercicios", str(_integer(payload, "exercises", 20000, 100, 100000)),
        ]
    if action == "train":
        preset = _preset(payload)
        create_new = payload.get("new", False)
        if not isinstance(create_new, bool):
            raise ValueError("new precisa ser booleano.")
        if create_new:
            return [
                sys.executable, "run_v4.py", "--preset", preset, "--novo",
            ]
        checkpoint = _checkpoint(payload, preset)
        return [
            sys.executable, "run_v4.py", "--preset", preset,
            "--checkpoint", str(Path("data") / checkpoint), "--manter-corpo",
        ]
    if action == "experience":
        preset = _preset(payload)
        checkpoint = _practice_checkpoint(payload, preset)
        return [
            sys.executable, "run_experience.py", "--preset", preset,
            "--checkpoint", str(Path("data") / checkpoint),
            "--saida", str(Path("data") / checkpoint),
            "--rodadas", str(_integer(payload, "rounds", 5, 1, 20)),
            "--problemas", str(_integer(payload, "problems", 40, 1, 500)),
            "--tentativas", str(_integer(payload, "attempts", 8, 1, 32)),
        ]
    if action == "dialogue":
        preset = _preset(payload)
        checkpoint = _practice_checkpoint(payload, preset)
        return [
            sys.executable, "run_dialogue.py", "--preset", preset,
            "--checkpoint", str(Path("data") / checkpoint),
            "--saida", str(Path("data") / checkpoint),
            "--passos", str(_integer(payload, "steps", 400, 50, 2000)),
        ]
    if action == "semantic":
        preset = _preset(payload)
        checkpoint = _practice_checkpoint(payload, preset)
        return [
            sys.executable, "run_semantic.py", "--preset", preset,
            "--checkpoint", str(Path("data") / checkpoint),
            "--saida", str(Path("data") / checkpoint),
            "--passos", str(_integer(payload, "steps", 300, 10, 2000)),
            "--exemplos", str(_integer(payload, "examples", 3000, 100, 20000)),
        ]
    if action == "forage":
        mode = payload.get("mode")
        if not isinstance(mode, str) or mode not in FORAGE_MODES:
            raise ValueError("Modo de aquisição inválido.")
        if mode == "arquivo":
            path_value = _text(payload, "path", maximum=500)
            if path_value.startswith("-"):
                raise ValueError("Caminho de arquivo inválido.")
            path = Path(path_value)
            if not path.is_absolute():
                path = PROJECT_ROOT / path
            if not path.is_file():
                raise FileNotFoundError(
                    f"Arquivo não encontrado: {path_value}")
            return [
                sys.executable, "run_forage.py",
                "--arquivo", str(path),
                "--titulo", _text(payload, "title", maximum=200),
                "--licenca", _text(payload, "license", maximum=200),
                "--autor", _text(payload, "author", default="", maximum=200,
                                  required=False),
                "--min-caracteres", "200",
            ]
        if mode == "dump":
            return [
                sys.executable, "run_dump.py",
                "--limite-caracteres", str(_integer(
                    payload, "limit", 50_000_000,
                    1_000_000, 1_000_000_000)),
            ]
        limit = _integer(payload, "limit", 10, 1, 200)
        if mode == "gutenberg":
            return [
                sys.executable, "run_forage.py", "--gutenberg",
                "--limite", str(limit),
            ]
        project = _wikimedia_project(payload)
        command = [sys.executable, "run_forage.py"]
        if mode == "curadoria":
            command.append("--curadoria")
        elif mode == "titulos":
            command.extend([
                "--titulos", _text(payload, "titles", maximum=2000),
            ])
        else:
            command.extend([
                "--busca", _text(payload, "query", maximum=200),
            ])
        command.extend(["--limite", str(limit), "--fonte", project])
        return command
    raise ValueError("Ação desconhecida.")


def hidden_neuron_count(shape) -> int:
    """Estima neurônios ocultos por camada (largura residual + FFN)."""
    return shape.n_layer * (shape.d_model + shape.ffn_dim)


def read_corpus_status(manifest_path: Path) -> dict:
    """Resume o manifest local sem carregar os textos do acervo."""
    summary = {
        "texts": 0,
        "chars": 0,
        "sources": [],
        "recent": [],
        "updated_at": None,
    }
    try:
        stat = manifest_path.stat()
    except OSError:
        return summary
    source_texts: dict[str, int] = {}
    source_chars: dict[str, int] = {}
    recent = deque(maxlen=5)
    try:
        with manifest_path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except (TypeError, ValueError):
                    continue
                if not isinstance(entry, dict):
                    continue
                source = entry.get("source") or DEFAULT_CORPUS_SOURCE
                if not isinstance(source, str):
                    source = DEFAULT_CORPUS_SOURCE
                try:
                    chars = int(entry.get("chars") or 0)
                except (TypeError, ValueError):
                    chars = 0
                source_texts[source] = source_texts.get(source, 0) + 1
                source_chars[source] = source_chars.get(source, 0) + chars
                recent.append({
                    "title": entry.get("title") or "(sem título)",
                    "source": source,
                    "chars": chars,
                    "retrieved_at": entry.get("retrieved_at"),
                })
    except OSError:
        return summary
    summary["texts"] = sum(source_texts.values())
    summary["chars"] = sum(source_chars.values())
    summary["sources"] = [
        {"source": source, "texts": source_texts[source],
         "chars": source_chars[source]}
        for source in sorted(source_texts,
                             key=lambda name: (-source_chars[name], name))
    ]
    summary["recent"] = list(reversed(recent))
    summary["updated_at"] = datetime.fromtimestamp(
        stat.st_mtime).astimezone().isoformat()
    return summary


class DashboardState:
    def __init__(self, skill_catalog: SkillCatalog | None = None) -> None:
        self.lock = threading.RLock()
        self.model_lock = threading.RLock()
        self.events = deque(maxlen=2000)
        self.next_event_id = 0
        self.process: subprocess.Popen | None = None
        self.job: dict | None = None
        self.model = None
        self.tokenizer = None
        self.shape = None
        self.spec_v5 = None
        self.semantic_agent = None
        self.device = None
        self.loaded_checkpoint: str | None = None
        self.model_version: str | None = None
        self.checkpoint_metadata: dict = {}
        self.checkpoint_signature: tuple[int, int] | None = None
        self.model_parameters = 0
        self.classroom_lock = threading.RLock()
        self.classroom: LearningSession | None = None
        self.classroom_job: dict | None = None
        self._classroom_stop: threading.Event | None = None
        self._classroom_thread: threading.Thread | None = None
        self._corpus_stamp: tuple[int, int] | None = None
        self._corpus_cache: dict | None = None
        self.skill_catalog = skill_catalog or build_default_catalog(
            metrics_path=PROJECT_ROOT / "data" / "skills" / "metrics.json",
            corpus_dir=PROJECT_ROOT / "data" / "wiki",
        )
        self.skill_router = SkillRouter(self.skill_catalog)

    def _event(self, kind: str, text: str) -> None:
        self.next_event_id += 1
        self.events.append({
            "id": self.next_event_id,
            "kind": kind,
            "text": text.rstrip("\r\n"),
        })

    def _classroom_log(self, text: str) -> None:
        message = f"[Aula] {text}"
        print(message, flush=True)
        with self.lock:
            self._event("status", message)

    def _classroom_context(self, topic: str) -> str:
        research = LocalResearchSkill(PROJECT_ROOT / "data" / "wiki")
        try:
            result = research.run(topic)
        except ValueError as error:
            if str(error) != "A consulta precisa conter termos pesquisáveis.":
                raise
            self._classroom_log(
                "Tema sem termos pesquisáveis no acervo local; seguindo com o Gemini."
            )
            return ""
        return result.text[:6000] if result.success else ""

    def _generate_classroom_lesson(self, session: LearningSession) -> dict:
        self._raise_if_classroom_stopping()
        snapshot = session.snapshot()
        level = snapshot["level"]
        self._classroom_log(
            f"Nível {level}/{session.target_level}: preparando aula com "
            f"{session.model}."
        )
        context = self._classroom_context(session.topic)
        if context:
            self._classroom_log("Trechos do acervo local incluídos no contexto enviado ao Gemini.")
        previous_model = session.model
        lesson = session.generate_lesson(context)
        self._log_classroom_model(session, previous_model, "Aula")
        self._classroom_log(
            f"Aula pronta · {len(lesson['questions'])} questões."
        )
        assessment = self._classroom_self_assessment(session)
        return {
            "course": session.snapshot(),
            "lesson": lesson,
            "assessment": assessment,
        }

    def _raise_if_classroom_stopping(self) -> None:
        with self.lock:
            stop_event = self._classroom_stop
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError("O ciclo da aula foi interrompido.")

    def _run_classroom_cycle(self, session: LearningSession,
                             operation: str) -> None:
        try:
            if operation == "assessment":
                result = self._classroom_self_assessment(session)
                self._classroom_log(
                    f"Avaliação nível {result['level']}: {result['score']}% "
                    f"({'aprovado' if result['passed'] else 'revisão necessária'})."
                )
            else:
                result = self._generate_classroom_lesson(session)["assessment"]

            while result["passed"] and not result["completed"]:
                self._raise_if_classroom_stopping()
                self._classroom_log(
                    f"Avanço automático para o nível {result['current_level']}."
                )
                result = self._generate_classroom_lesson(session)["assessment"]
            self._raise_if_classroom_stopping()
        except Exception as error:
            with self.lock:
                stopped = (
                    self._classroom_stop is not None
                    and self._classroom_stop.is_set()
                )
                if self.classroom_job is not None:
                    self.classroom_job["status"] = (
                        "cancelled" if stopped else "failed"
                    )
                    self.classroom_job["error"] = (
                        None if stopped else str(error)
                    )
            if stopped:
                self._classroom_log("Ciclo interrompido; chave removida da memória.")
                with self.lock:
                    if self.classroom is session:
                        self.classroom = None
                return
            self._classroom_log(
                f"Falha no ciclo: {error}. A sessão foi mantida para nova tentativa."
            )
            return

        with self.lock:
            if self.classroom_job is not None:
                self.classroom_job["status"] = "completed"
                self.classroom_job["error"] = None
            self._classroom_stop = None

    def _start_classroom_operation(self, session: LearningSession,
                                   operation: str) -> dict:
        with self.classroom_lock:
            with self.lock:
                if self.classroom is not session:
                    raise RuntimeError("A sessão de aula não está mais ativa.")
                if (self.classroom_job is not None
                        and self.classroom_job["status"] in {
                            "running", "stopping"
                        }):
                    raise RuntimeError("Aguarde a etapa atual da aula terminar.")
                self._classroom_stop = threading.Event()
                self.classroom_job = {
                    "operation": operation,
                    "status": "running",
                    "error": None,
                }
                thread = threading.Thread(
                    target=self._run_classroom_cycle,
                    args=(session, operation),
                    name="genoma-classroom-cycle",
                    daemon=True,
                )
                self._classroom_thread = thread
                response = {
                    "course": session.snapshot(),
                    "classroom_job": dict(self.classroom_job),
                }
                thread.start()
                return response

    def _classroom_self_assessment(self, session: LearningSession) -> dict:
        lesson = session.public_lesson()
        if lesson is None:
            raise RuntimeError("A Maria precisa de uma aula antes de responder.")
        questions = session.assessment_questions()
        level = session.snapshot()["level"]
        session.set_generating(True)
        try:
            answers = []
            key_points = "; ".join(point[:200] for point in lesson["key_points"])
            explanation = lesson["explanation"][:1200]
            learned_context = session.study_context(maximum=3000)
            for index, question in enumerate(questions, 1):
                self._classroom_log(
                    f"Maria respondendo questão {index}/{len(questions)} "
                    f"do nível {level}."
                )
                self._raise_if_classroom_stopping()
                prompt = (
                    f"Usuário: Você é Maria, a IA em formação. Está estudando "
                    f"{session.topic}, nível {level}. Responda à questão com "
                    "o que aprendeu na aula; não invente uma resposta quando "
                    "não souber.\n"
                    f"Aprendizado acumulado em níveis anteriores:\n"
                    f"{learned_context or 'Ainda não há aulas anteriores.'}\n"
                    f"Aula:\n{explanation}\nPontos-chave: {key_points}\n"
                    f"Usuário: Questão {index}: {question['question']}\nMaria:"
                )
                with self.lock:
                    if self.process is not None and self.process.poll() is None:
                        raise RuntimeError(
                            "O treinamento iniciou durante a aula; interrompa-o "
                            "antes de continuar."
                        )
                    if self.model is None:
                        raise RuntimeError(
                            "Carregue um checkpoint da Maria antes da avaliação."
                        )
                    generated = self._generate_response(
                        prompt, max_tokens=120, temperature=0.7,
                    )
                answer = generated.get("response")
                if not isinstance(answer, str) or not answer.strip():
                    raise RuntimeError(
                        f"A Maria não gerou resposta para a questão {index}."
                    )
                answers.append(answer.strip()[:2000])

            previous_model = session.model
            self._classroom_log(
                f"Gemini corrigindo as respostas geradas pela Maria no nível {level}."
            )
            self._raise_if_classroom_stopping()
            result = session.assess(answers)
            if result["passed"]:
                self._train_classroom_weights(session)
            self._log_classroom_model(session, previous_model, "Avaliação")
            self._classroom_log(
                f"Avaliação nível {level}: {result['score']}% "
                f"({'aprovado' if result['passed'] else 'revisão necessária'})."
            )
            if result["completed"]:
                self._classroom_log("Meta de aprendizagem concluída.")
            elif result["passed"]:
                self._classroom_log(
                    f"Nível {result['current_level']} liberado."
                )
            else:
                self._classroom_log("A Maria precisa revisar este nível.")
            return result
        finally:
            session.set_generating(False)

    def _train_classroom_weights(self, session: LearningSession) -> dict:
        import torch

        texts = session.verified_training_texts()
        if not texts:
            raise RuntimeError(
                "A aprovação não produziu material validado para treinamento."
            )
        with self.lock:
            model = self.model
            tokenizer = self.tokenizer
            checkpoint = self.loaded_checkpoint
            version = self.model_version
            signature = self.checkpoint_signature
            metadata = dict(self.checkpoint_metadata)
            shape = self.shape
            spec = self.spec_v5
            device = self.device
        if (model is None or tokenizer is None or checkpoint is None
                or signature is None or version not in {"v4", "v5"}):
            raise RuntimeError(
                "O modelo ativo não tem um checkpoint versionado para atualizar."
            )
        if version != session.model_version or checkpoint != session.checkpoint:
            raise RuntimeError(
                "A versão ou o checkpoint mudou durante a aula; recarregue o modelo."
            )

        if version == "v5":
            if spec is None:
                raise RuntimeError("O checkpoint V5 não tem especificação de organismo.")
            base_lr = spec.learning_rate
            weight_decay = spec.weight_decay
            embed_lr_mult = spec.embed_lr_mult
        else:
            base_lr = shape.learning_rate
            weight_decay = 0.01
            embed_lr_mult = 1.0
        learning_rate = max(1e-6, base_lr / 100)
        path = PROJECT_ROOT / "data" / checkpoint
        try:
            stat = path.stat()
        except OSError as error:
            raise RuntimeError(
                f"Não foi possível verificar o checkpoint {checkpoint}: {error}"
            ) from error
        if (stat.st_mtime_ns, stat.st_size) != signature:
            raise RuntimeError(
                "O checkpoint foi alterado externamente durante a aula; "
                "recarregue o modelo antes de incorporar o estudo."
            )

        rollback_path = None
        output_path = None
        rollback_ready = False
        committed = False
        try:
            rollback_fd, rollback_name = tempfile.mkstemp(
                prefix=f".{checkpoint}.rollback-", suffix=".tmp",
                dir=path.parent,
            )
            os.close(rollback_fd)
            rollback_path = Path(rollback_name)
            output_fd, output_name = tempfile.mkstemp(
                prefix=f".{checkpoint}.classroom-", suffix=".tmp",
                dir=path.parent,
            )
            os.close(output_fd)
            output_path = Path(output_name)
            self._classroom_log(
                f"Fine-tuning V{version[1:]}: incorporando aula aprovada "
                f"ao checkpoint {checkpoint}."
            )
            with self.model_lock:
                torch.save({
                    name: value.detach().cpu()
                    for name, value in model.state_dict().items()
                }, rollback_path)
                rollback_ready = True
                try:
                    result = train_on_lessons(
                        model, tokenizer, texts,
                        version=version,
                        context=shape.context,
                        device=device,
                        learning_rate=learning_rate,
                        weight_decay=weight_decay,
                        embed_lr_mult=embed_lr_mult,
                    )
                    try:
                        stat = path.stat()
                    except OSError as error:
                        raise RuntimeError(
                            f"Não foi possível verificar o checkpoint {checkpoint}: {error}"
                        ) from error
                    if (stat.st_mtime_ns, stat.st_size) != signature:
                        raise RuntimeError(
                            "O checkpoint foi alterado externamente durante o "
                            "treinamento da aula; as alterações em memória foram "
                            "descartadas."
                        )
                    payload = {
                        **metadata,
                        "model": {
                            name: value.detach().cpu()
                            for name, value in model.state_dict().items()
                        },
                        "classroom_training_updates": (
                            int(metadata.get("classroom_training_updates", 0)) + 1
                        ),
                    }
                    payload.pop("optimizer", None)
                    torch.save(payload, output_path)
                    output_path.replace(path)
                    committed = True
                except Exception:
                    if rollback_ready and not committed:
                        original_state = torch.load(
                            rollback_path, map_location=device,
                            weights_only=True)
                        model.load_state_dict(original_state)
                        model.eval()
                    raise
        finally:
            for temporary in (rollback_path, output_path):
                if temporary is not None and temporary.exists():
                    temporary.unlink()

        try:
            stat = path.stat()
        except OSError as error:
            raise RuntimeError(
                f"Os pesos foram salvos, mas o checkpoint não pôde ser "
                f"reinspecionado: {error}"
            ) from error
        with self.lock:
            if self.model is not model or self.loaded_checkpoint != checkpoint:
                raise RuntimeError(
                    "O modelo mudou depois da gravação dos pesos da aula."
                )
            self.checkpoint_signature = (stat.st_mtime_ns, stat.st_size)
            self.checkpoint_metadata = metadata
            self.checkpoint_metadata["classroom_training_updates"] = (
                int(metadata.get("classroom_training_updates", 0)) + 1
            )
        self._classroom_log(
            f"Pesos V{version[1:]} atualizados no mesmo checkpoint · "
            f"loss {result['loss']:.4f} em {result['steps']} passos."
        )
        return result

    def _log_classroom_model(self, session: LearningSession,
                             previous_model: str, phase: str) -> None:
        primary_model = session.tutor.primary_model
        if session.model != primary_model:
            self._classroom_log(
                f"{phase}: {primary_model} indisponível; fallback "
                f"{session.model} ativado."
            )
        elif previous_model != primary_model:
            self._classroom_log(
                f"{phase}: modelo principal {primary_model} voltou a responder."
            )

    def start_classroom(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise ValueError("Os parâmetros da aula precisam ser um objeto JSON.")
        api_key = _text(payload, "api_key", maximum=500)
        topic = _text(payload, "topic", maximum=200)
        target_level = _integer(payload, "target_level", 3, 1, 5)
        model = _text(
            payload, "model", default=DEFAULT_MODEL, maximum=100,
            required=False,
        ) or DEFAULT_MODEL
        api_delay = _integer(payload, "api_delay_seconds", 10, 0, 60)
        tutor = GeminiTutor(api_key, model, request_delay=api_delay)
        with self.classroom_lock:
            with self.lock:
                if self.process is not None and self.process.poll() is None:
                    raise RuntimeError(
                        "Aguarde o treinamento terminar antes de iniciar a aula."
                    )
                if self.model is None:
                    raise RuntimeError(
                        "Inicialize um checkpoint local da Maria antes do modo aula."
                    )
                if (self.model_version not in {"v4", "v5"}
                        or self.loaded_checkpoint is None):
                    raise RuntimeError(
                        "A aula exige um checkpoint V4 ou V5 carregado."
                    )
                session = LearningSession(
                    topic, target_level, tutor,
                    model_version=self.model_version,
                    checkpoint=self.loaded_checkpoint,
                )
                self.classroom = session
            self._classroom_log(
                f"Sessão iniciada: meta nível {target_level}, checkpoint "
                f"{session.checkpoint} (V{session.model_version[1:]}), modelo "
                f"{model}, intervalo {api_delay}s. A chave não será registrada."
            )
            return self._start_classroom_operation(session, "start")

    def classroom_lesson(self) -> dict:
        with self.classroom_lock:
            if self.classroom is None:
                raise RuntimeError("Inicie uma sessão de aula primeiro.")
            session = self.classroom
        return self._start_classroom_operation(session, "lesson")

    def classroom_assessment(self) -> dict:
        with self.classroom_lock:
            if self.classroom is None:
                raise RuntimeError("Inicie uma sessão de aula primeiro.")
            session = self.classroom
        return self._start_classroom_operation(session, "assessment")

    def stop_classroom(self) -> dict:
        with self.classroom_lock:
            if self.classroom is None:
                raise RuntimeError("Não há aula ativa.")
            with self.lock:
                if (self.classroom_job is not None
                        and self.classroom_job["status"] in {
                            "running", "stopping"
                        }):
                    if self._classroom_stop is not None:
                        self._classroom_stop.set()
                    self.classroom_job["status"] = "stopping"
                    self._classroom_log(
                        "Interrupção solicitada; a etapa atual será finalizada."
                    )
                    return {"active": True, "stopping": True}
                self.classroom = None
                self._classroom_stop = None
            self._classroom_log(
                "Sessão encerrada; a chave foi removida da memória."
            )
            return {"active": False}

    def _release_model(self) -> None:
        self.model = None
        self.tokenizer = None
        self.shape = None
        self.spec_v5 = None
        self.semantic_agent = None
        self.loaded_checkpoint = None
        self.model_parameters = 0
        self.model_version = None
        self.checkpoint_metadata = {}
        self.checkpoint_signature = None
        if self.device == "cuda":
            import torch
            torch.cuda.empty_cache()
        self.device = None

    def start_job(self, action: str, payload: dict) -> dict:
        command = build_command(action, payload)
        with self.lock:
            if self.classroom is not None:
                raise RuntimeError(
                    "Encerre a aula antes de iniciar outro processo de treinamento."
                )
            if self.process is not None and self.process.poll() is None:
                raise RuntimeError("Já existe uma tarefa em execução.")
            if action in {"train", "experience", "dialogue"}:
                create_new = action == "train" and payload.get("new") is True
                if not create_new:
                    if action == "train":
                        checkpoint = _checkpoint(
                            payload, payload.get("preset", "metade"))
                    else:
                        checkpoint = _practice_checkpoint(
                            payload, payload.get("preset", "metade"))
                    if not (PROJECT_ROOT / "data" / checkpoint).is_file():
                        raise FileNotFoundError(f"Checkpoint não encontrado: {checkpoint}")
            if action == "grow":
                checkpoint = _v5_checkpoint(payload)
                if not (PROJECT_ROOT / "data" / checkpoint).is_file():
                    raise FileNotFoundError(
                        f"Checkpoint V5 não encontrado: {checkpoint}")
            if action == "train_v5" and payload.get("resume") \
                    and not payload.get("novo"):
                checkpoint = _v5_checkpoint(payload)
                if not (PROJECT_ROOT / "data" / checkpoint).is_file():
                    raise FileNotFoundError(
                        f"Checkpoint V5 não encontrado: {checkpoint}")
            self._release_model()
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            process = subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                shell=False,
            )
            self.process = process
            self.job = {
                "action": action,
                "status": "running",
                "started_at": datetime.now().astimezone().isoformat(),
                "return_code": None,
            }
            self._event("status", f"Iniciando {action}.")
            threading.Thread(
                target=self._read_process,
                args=(process,),
                name="genoma-job-output",
                daemon=True,
            ).start()
            return dict(self.job)

    def _read_process(self, process: subprocess.Popen) -> None:
        assert process.stdout is not None
        for line in process.stdout:
            with self.lock:
                self._event("log", line)
        return_code = process.wait()
        with self.lock:
            if self.process is process and self.job is not None:
                self.job["return_code"] = return_code
                self.job["status"] = "completed" if return_code == 0 else "failed"
                self._event(
                    "status",
                    "Tarefa concluída." if return_code == 0
                    else f"Tarefa terminou com código {return_code}.",
                )

    def stop_job(self) -> dict:
        with self.lock:
            if self.process is None or self.process.poll() is not None:
                raise RuntimeError("Não há tarefa em execução.")
            self.process.terminate()
            if self.job is not None:
                self.job["status"] = "stopping"
            self._event("status", "Solicitando parada da tarefa.")
            return dict(self.job or {})

    def read_events(self, after: int) -> list[dict]:
        with self.lock:
            return [event for event in self.events if event["id"] > after]

    def _corpus(self) -> dict:
        manifest = PROJECT_ROOT / "data" / "wiki" / "manifest.jsonl"
        try:
            stat = manifest.stat()
        except OSError:
            return read_corpus_status(manifest)
        stamp = (stat.st_mtime_ns, stat.st_size)
        if stamp != self._corpus_stamp:
            self._corpus_cache = read_corpus_status(manifest)
            self._corpus_stamp = stamp
        return self._corpus_cache or read_corpus_status(manifest)

    def status(self) -> dict:
        with self.lock:
            checkpoints = []
            for name in sorted(CHECKPOINTS):
                path = PROJECT_ROOT / "data" / name
                if path.is_file():
                    stat = path.stat()
                    checkpoints.append({
                        "name": name,
                        "bytes": stat.st_size,
                        "updated_at": datetime.fromtimestamp(
                            stat.st_mtime).astimezone().isoformat(),
                    })
            checkpoints_v5 = []
            for name in sorted(_v5_checkpoint_names()):
                path = PROJECT_ROOT / "data" / name
                if path.is_file():
                    stat = path.stat()
                    checkpoints_v5.append({
                        "name": name,
                        "bytes": stat.st_size,
                        "updated_at": datetime.fromtimestamp(
                            stat.st_mtime).astimezone().isoformat(),
                    })
            lineage_events = 0
            lineage_path = PROJECT_ROOT / "results" / "v5-lineage.jsonl"
            try:
                with lineage_path.open(encoding="utf-8") as handle:
                    lineage_events = sum(
                        1 for line in handle if line.strip())
            except OSError:
                pass
            loaded = None
            if self.model is not None:
                loaded = {
                    "checkpoint": self.loaded_checkpoint,
                    "version": self.model_version,
                    "classroom_training_updates": int(
                        self.checkpoint_metadata.get(
                            "classroom_training_updates", 0)),
                    "device": self.device,
                    "neurons": hidden_neuron_count(self.shape),
                    "parameters": self.model_parameters,
                    "layers": self.shape.n_layer,
                    "width": self.shape.d_model,
                    "context": self.shape.context,
                    "vocabulary": self.tokenizer.vocab_size,
                }
                if self.spec_v5 is not None:
                    loaded["params_total"] = self.spec_v5.params_total
                    loaded["params_active"] = self.spec_v5.params_active
                    loaded["experts"] = self.spec_v5.n_experts
                    loaded["moe_layers"] = self.spec_v5.moe_layers
            return {
                "job": dict(self.job) if self.job else None,
                "checkpoints": checkpoints,
                "checkpoints_v5": checkpoints_v5,
                "lineage_events": lineage_events,
                "corpus": self._corpus(),
                "model": loaded,
                "skills": self.skill_catalog.list_skills(),
                "classroom": (
                    self.classroom.snapshot() if self.classroom else None
                ),
                "classroom_job": (
                    dict(self.classroom_job) if self.classroom_job else None
                ),
                "log_cursor": self.next_event_id,
            }

    def test_skill(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise ValueError("A tarefa da habilidade precisa ser um objeto JSON.")
        skill_id = payload.get("skill_id")
        if not isinstance(skill_id, str):
            raise ValueError("skill_id precisa ser texto.")
        task = payload.get("input")
        if not isinstance(task, str) or not task.strip() or len(task) > 1000:
            raise ValueError("input precisa conter de 1 a 1.000 caracteres.")
        task = task.strip()
        result = self.skill_catalog.execute(skill_id, task)
        return {
            "skill_id": skill_id,
            "response": result.text,
            "evidence": result.evidence,
            "success": result.success,
            "confidence": result.confidence,
            "metadata": result.metadata,
            "skills": self.skill_catalog.list_skills(),
        }

    def load_model(self, checkpoint: str) -> dict:
        allowed = CHECKPOINTS | _v5_checkpoint_names()
        if not isinstance(checkpoint, str) or checkpoint not in allowed:
            raise ValueError("Checkpoint inválido.")
        path = PROJECT_ROOT / "data" / checkpoint
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint não encontrado: {checkpoint}")
        with self.lock:
            if self.classroom is not None:
                raise RuntimeError(
                    "Encerre a aula antes de trocar o checkpoint da Maria."
                )
            if self.process is not None and self.process.poll() is None:
                raise RuntimeError("Aguarde a tarefa atual terminar antes de iniciar o modelo.")
            self._release_model()
            import torch

            sys.path.insert(0, str(PROJECT_ROOT / "src"))
            sys.path.insert(0, str(PROJECT_ROOT))
            from genoma_llm.bpe import BPETokenizer
            from genoma_llm.semantic_agent import SemanticAgent

            signature = _checkpoint_signature(path)
            saved = torch.load(path, map_location="cpu", weights_only=False)
            version = checkpoint_version(saved)
            if _checkpoint_signature(path) != signature:
                raise RuntimeError(
                    "O checkpoint foi alterado enquanto era carregado; tente novamente."
                )
            vocab_size = saved["vocab_size"]
            tok_path = PROJECT_ROOT / "data" / f"tokenizer-{vocab_size}.json"
            tokenizer = BPETokenizer.load(tok_path)

            if version == "v5":
                # Organismo V5: o fenótipo viaja no checkpoint.
                from genoma_llm.organism import OrganismSpec
                from genoma_llm.organism_torch import OrganismV5

                spec = OrganismSpec.from_dict(saved["spec"])
                model = OrganismV5(spec, seed=0)
                model.load_state_dict(saved["model"])
                model_parameters = sum(
                    p.numel() for p in model.parameters())
                device = "cuda" if torch.cuda.is_available() else "cpu"
                if device == "cuda":
                    torch.cuda.set_per_process_memory_fraction(0.9, 0)
                model.to(device).eval()
                self.model = model
                self.tokenizer = tokenizer
                self.shape = SimpleNamespace(
                    n_layer=spec.n_layer, d_model=spec.d_model,
                    context=spec.context, ffn_dim=spec.ffn_dim,
                )
                self.spec_v5 = spec
                self.semantic_agent = SemanticAgent()
                self.model_parameters = model_parameters
                self.device = device
                self.loaded_checkpoint = checkpoint
                self.model_version = version
                self.checkpoint_signature = signature
                self.checkpoint_metadata = {
                    key: value for key, value in saved.items()
                    if key not in {"model", "optimizer"}
                }
                return self.status()["model"]

            from genoma_llm.transformer_genome import develop
            from run_v4 import PRESETS as TRAIN_PRESETS, build_model

            preset = saved.get("preset") or next(
                (name for name in TRAIN_PRESETS
                 if checkpoint == f"checkpoint-{name}.pt"),
                "metade",
            )
            shape = develop(
                saved["genome"],
                TRAIN_PRESETS[preset]["budget_kib"],
                vocab_size,
            )
            model = build_model(shape, vocab_size)
            model.load_state_dict(saved["model"])
            model_parameters = sum(parameter.numel() for parameter in model.parameters())
            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda":
                torch.cuda.set_per_process_memory_fraction(0.9, 0)
            model.to(device).eval()

            self.model = model
            self.tokenizer = tokenizer
            self.shape = shape
            self.semantic_agent = SemanticAgent()
            self.model_parameters = model_parameters
            self.device = device
            self.loaded_checkpoint = checkpoint
            self.model_version = version
            self.checkpoint_signature = signature
            self.checkpoint_metadata = {
                key: value for key, value in saved.items()
                if key not in {"model", "optimizer"}
            }
            return self.status()["model"]

    def chat(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise ValueError("A mensagem precisa ser um objeto JSON.")
        start = payload.get("start", False)
        if not isinstance(start, bool):
            raise ValueError("start precisa ser booleano.")
        semantic = payload.get("semantic", False)
        if not isinstance(semantic, bool):
            raise ValueError("semantic precisa ser booleano.")
        messages = payload.get("messages", []) if start else payload.get("messages")
        prompt = build_chat_prompt(messages, start=start)
        temperature = payload.get("temperature", 0.8)
        if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
                or not math.isfinite(temperature) or not 0.1 <= temperature <= 1.5):
            raise ValueError("A temperatura precisa estar entre 0,1 e 1,5.")
        max_tokens = _integer(payload, "max_tokens", 80, 1, 160)

        with self.lock:
            if self.process is not None and self.process.poll() is None:
                raise RuntimeError("O chat fica pausado enquanto há treino em execução.")
            if self.model is None:
                raise RuntimeError("Inicie um checkpoint antes de conversar.")
            if semantic and not start:
                if self.semantic_agent is None:
                    raise RuntimeError("A camada semântica não foi inicializada.")
                user_text = messages[-1]["content"].strip()
                if self.skill_router.math_candidate(user_text):
                    try:
                        result = self.skill_router.run_math(user_text)
                    except ValueError:
                        result = None
                    if result is not None:
                        intent = self.skill_router.classifier.classify(
                            user_text).intent
                        return {
                            "response": result.text,
                            "activity": [],
                            "layers": self.shape.n_layer,
                            "generated_tokens": 0,
                            "route": "habilidade:matematica",
                            "intent": intent,
                            "confidence": result.confidence,
                            "evidence": result.evidence,
                            "reason": "intenção matemática reconhecida; execução determinística",
                        }
                fallback_metrics: dict = {}

                def fallback(prompt_text: str) -> str:
                    fallback_metrics.update(self._generate_response(
                        prompt_text, max_tokens, float(temperature),
                    ))
                    return fallback_metrics["response"]

                self.semantic_agent.fallback_lm = fallback
                reply = self.semantic_agent.chat(
                    user_text, history=messages, use_fallback=False,
                )
                if (reply.route == "abstencao" and (
                    reply.intent in {
                        "pergunta_definicao", "pergunta_relacao",
                        "pergunta_composicao", "pergunta_geral", "pedido",
                    }
                    or user_text.strip().endswith("?")
                )):
                    research = self.skill_router.run_research(user_text)
                    if research.success:
                        return {
                            "response": research.text,
                            "activity": [],
                            "layers": self.shape.n_layer,
                            "generated_tokens": 0,
                            "route": "habilidade:pesquisa",
                            "intent": reply.intent,
                            "confidence": research.confidence,
                            "evidence": research.evidence,
                            "reason": "memória semântica sem evidência; pesquisa local no acervo",
                        }
                if reply.route == "abstencao":
                    fallback(prompt)
                    reply.text = fallback_metrics["response"]
                    reply.route = "fallback_lm"
                    reply.used_fallback = True
                    reply.evidence = ["gerado pelo transformer (fallback LM)"]
                metrics = fallback_metrics if reply.used_fallback else {}
                return {
                    "response": reply.text,
                    "activity": metrics.get("activity", []),
                    "layers": self.shape.n_layer,
                    "generated_tokens": metrics.get("generated_tokens", 0),
                    "route": reply.route,
                    "intent": reply.intent,
                    "confidence": reply.confidence,
                    "evidence": reply.evidence,
                    "reason": (
                        "memória semântica" if reply.route != "fallback_lm"
                        else "memória e acervo sem correspondência; fallback do transformer"
                    ),
                }

            metrics = self._generate_response(
                prompt, max_tokens, float(temperature),
            )
            metrics["route"] = "transformer"
            return metrics

    def _generate_response(self, prompt: str, max_tokens: int,
                           temperature: float) -> dict:
        """Gera texto pelo transformer carregado."""
        torch = __import__("torch")
        with self.model_lock:
            prompt_ids = self.tokenizer.encode(prompt)
            ids = prompt_ids[-max(1, self.shape.context - 1):]
            generated = []
            for _ in range(max_tokens):
                window = torch.tensor(
                    [ids[-self.shape.context:]], device=self.device
                )
                with torch.no_grad():
                    logits = self.model(window)[0, -1].float()
                    probs = torch.softmax(logits / temperature, dim=-1)
                    token = torch.multinomial(probs, 1).item()
                ids.append(token)
                generated.append(token)
                text = self.tokenizer.decode(generated)
                if "\nUsuário:" in text or "\nMaria:" in text:
                    break

            response = self.tokenizer.decode(generated)
            for marker in ("\nUsuário:", "\nMaria:"):
                if marker in response:
                    response = response.split(marker)[0]
            response = response.strip()
            return {
                "response": response,
                "activity": [],
                "layers": self.shape.n_layer,
                "generated_tokens": len(generated),
            }


STATE = DashboardState()


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = "GenomaDashboard/1.0"

    def _local_request(self) -> bool:
        host = self.headers.get("Host", "").split(",", 1)[0].strip().lower()
        hostname = urlsplit(f"//{host}").hostname
        if hostname not in {"127.0.0.1", "localhost", "::1"}:
            self._json(403, {"error": "A interface aceita apenas conexões locais."})
            return False
        origin = self.headers.get("Origin")
        if origin:
            origin_host = urlsplit(origin).hostname
            if origin_host not in {"127.0.0.1", "localhost", "::1"}:
                self._json(403, {"error": "Origem não permitida."})
                return False
        return True

    def _json(self, code: int, body: dict) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if not self._local_request():
            return
        route = urlsplit(self.path)
        if route.path == "/":
            try:
                raw = UI_FILE.read_bytes()
            except OSError as exc:
                self._json(500, {"error": f"Não foi possível carregar a interface: {exc}"})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)
            return
        if route.path == "/api/status":
            self._json(200, STATE.status())
            return
        if route.path == "/api/events":
            try:
                after = int(parse_qs(route.query).get("after", ["0"])[0])
                if after < 0:
                    raise ValueError
            except ValueError:
                self._json(400, {"error": "Cursor de log inválido."})
                return
            self._json(200, {"events": STATE.read_events(after)})
            return
        self._json(404, {"error": "Rota não encontrada."})

    def do_POST(self) -> None:
        if not self._local_request():
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > 65536:
                raise ValueError("Corpo da requisição inválido ou muito grande.")
            payload = json.loads(self.rfile.read(length))
            route = urlsplit(self.path).path
            if route.startswith("/api/action/"):
                action = route.removeprefix("/api/action/")
                self._json(202, {"job": STATE.start_job(action, payload)})
            elif route == "/api/model/start":
                checkpoint = payload.get("checkpoint") if isinstance(payload, dict) else None
                self._json(200, {"model": STATE.load_model(checkpoint)})
            elif route == "/api/chat":
                self._json(200, STATE.chat(payload))
            elif route == "/api/skills/test":
                self._json(200, STATE.test_skill(payload))
            elif route == "/api/classroom/start":
                self._json(202, STATE.start_classroom(payload))
            elif route == "/api/classroom/lesson":
                self._json(202, STATE.classroom_lesson())
            elif route == "/api/classroom/assessment":
                self._json(202, STATE.classroom_assessment())
            elif route == "/api/classroom/stop":
                self._json(202, STATE.stop_classroom())
            elif route == "/api/stop":
                self._json(200, {"job": STATE.stop_job()})
            else:
                self._json(404, {"error": "Rota não encontrada."})
        except ValueError as exc:
            self._json(400, {"error": str(exc)})
        except FileNotFoundError as exc:
            self._json(404, {"error": str(exc)})
        except GeminiAPIError as exc:
            self._json(502, {"error": str(exc)})
        except RuntimeError as exc:
            self._json(409, {"error": str(exc)})
        except Exception as exc:
            traceback.print_exc()
            self._json(500, {"error": f"Falha na operação: {exc}"})

    def log_message(self, _format: str, *_args) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--porta", type=int, default=8765)
    args = parser.parse_args()
    if not 1 <= args.porta <= 65535:
        parser.error("--porta precisa estar entre 1 e 65535.")
    server = ThreadingHTTPServer(("127.0.0.1", args.porta), DashboardHandler)
    print(f"Interface local: http://127.0.0.1:{args.porta}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nInterface encerrada.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
