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
import subprocess
import sys
import threading
import traceback
from urllib.parse import parse_qs, urlsplit


PROJECT_ROOT = Path(__file__).resolve().parents[2]
UI_FILE = PROJECT_ROOT / "ui" / "index.html"
PRESETS = {"leve", "metade", "crescimento"}
CHECKPOINTS = {
    f"checkpoint-{preset}.pt" for preset in PRESETS
} | {"checkpoint-experiencia.pt", "checkpoint-dialogo.pt"}
EXPERIENCE_OUTPUT = "data/checkpoint-experiencia.pt"
DIALOGUE_OUTPUT = "data/checkpoint-dialogo.pt"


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


def _checkpoint(payload: dict, preset: str) -> str:
    name = payload.get("checkpoint", f"checkpoint-{preset}.pt")
    if not isinstance(name, str) or name not in CHECKPOINTS:
        raise ValueError("Checkpoint inválido.")
    return name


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
    if action == "curriculum":
        return [
            sys.executable, "run_curriculum.py",
            "--exercicios", str(_integer(payload, "exercises", 20000, 100, 100000)),
        ]
    if action == "train":
        preset = _preset(payload)
        checkpoint = _checkpoint(payload, preset)
        return [
            sys.executable, "run_v4.py", "--preset", preset,
            "--checkpoint", str(Path("data") / checkpoint), "--manter-corpo",
        ]
    if action == "experience":
        preset = _preset(payload)
        checkpoint = _checkpoint(payload, preset)
        return [
            sys.executable, "run_experience.py", "--preset", preset,
            "--checkpoint", str(Path("data") / checkpoint),
            "--saida", EXPERIENCE_OUTPUT,
            "--rodadas", str(_integer(payload, "rounds", 5, 1, 20)),
            "--problemas", str(_integer(payload, "problems", 40, 1, 500)),
            "--tentativas", str(_integer(payload, "attempts", 8, 1, 32)),
        ]
    if action == "dialogue":
        preset = _preset(payload)
        checkpoint = _checkpoint(payload, preset)
        return [
            sys.executable, "run_dialogue.py", "--preset", preset,
            "--checkpoint", str(Path("data") / checkpoint),
            "--saida", DIALOGUE_OUTPUT,
            "--passos", str(_integer(payload, "steps", 400, 50, 2000)),
        ]
    raise ValueError("Ação desconhecida.")


def hidden_neuron_count(shape) -> int:
    """Estima neurônios ocultos por camada (largura residual + FFN)."""
    return shape.n_layer * (shape.d_model + shape.ffn_dim)


class DashboardState:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.events = deque(maxlen=2000)
        self.next_event_id = 0
        self.process: subprocess.Popen | None = None
        self.job: dict | None = None
        self.model = None
        self.tokenizer = None
        self.shape = None
        self.device = None
        self.loaded_checkpoint: str | None = None
        self.model_parameters = 0
        self.activity_hooks = []

    def _event(self, kind: str, text: str) -> None:
        self.next_event_id += 1
        self.events.append({
            "id": self.next_event_id,
            "kind": kind,
            "text": text.rstrip("\r\n"),
        })

    def _release_model(self) -> None:
        self.activity_hooks.clear()
        self.model = None
        self.tokenizer = None
        self.shape = None
        self.loaded_checkpoint = None
        self.model_parameters = 0
        if self.device == "cuda":
            import torch
            torch.cuda.empty_cache()
        self.device = None

    def start_job(self, action: str, payload: dict) -> dict:
        command = build_command(action, payload)
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                raise RuntimeError("Já existe uma tarefa em execução.")
            if action in {"train", "experience", "dialogue"}:
                checkpoint = _checkpoint(payload, payload.get("preset", "metade"))
                if not (PROJECT_ROOT / "data" / checkpoint).is_file():
                    raise FileNotFoundError(f"Checkpoint não encontrado: {checkpoint}")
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

    def status(self) -> dict:
        with self.lock:
            checkpoints = []
            for name in sorted(CHECKPOINTS):
                path = PROJECT_ROOT / "data" / name
                if path.is_file():
                    checkpoints.append({
                        "name": name,
                        "bytes": path.stat().st_size,
                    })
            loaded = None
            if self.model is not None:
                loaded = {
                    "checkpoint": self.loaded_checkpoint,
                    "device": self.device,
                    "neurons": hidden_neuron_count(self.shape),
                    "parameters": self.model_parameters,
                    "layers": self.shape.n_layer,
                    "width": self.shape.d_model,
                    "context": self.shape.context,
                    "vocabulary": self.tokenizer.vocab_size,
                }
            return {
                "job": dict(self.job) if self.job else None,
                "checkpoints": checkpoints,
                "model": loaded,
                "log_cursor": self.next_event_id,
            }

    def load_model(self, checkpoint: str) -> dict:
        if not isinstance(checkpoint, str) or checkpoint not in CHECKPOINTS:
            raise ValueError("Checkpoint inválido.")
        path = PROJECT_ROOT / "data" / checkpoint
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint não encontrado: {checkpoint}")
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                raise RuntimeError("Aguarde a tarefa atual terminar antes de iniciar o modelo.")
            self._release_model()
            import torch

            sys.path.insert(0, str(PROJECT_ROOT / "src"))
            sys.path.insert(0, str(PROJECT_ROOT))
            from genoma_llm.bpe import BPETokenizer
            from genoma_llm.transformer_genome import develop
            from run_v4 import PRESETS as TRAIN_PRESETS, build_model

            saved = torch.load(path, map_location="cpu", weights_only=False)
            vocab_size = saved["vocab_size"]
            tok_path = PROJECT_ROOT / "data" / f"tokenizer-{vocab_size}.json"
            tokenizer = BPETokenizer.load(tok_path)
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
                torch.cuda.set_per_process_memory_fraction(0.5, 0)
            model.to(device).eval()

            for block in model.blocks:
                def capture(_module, _inputs, output):
                    self._activity_capture.append(output.detach().abs().mean())
                self.activity_hooks.append(block.register_forward_hook(capture))

            self.model = model
            self.tokenizer = tokenizer
            self.shape = shape
            self.model_parameters = model_parameters
            self.device = device
            self.loaded_checkpoint = checkpoint
            return self.status()["model"]

    def chat(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise ValueError("A mensagem precisa ser um objeto JSON.")
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages or len(messages) > 8:
            raise ValueError("Envie de 1 a 8 mensagens recentes para a conversa.")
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
            if not isinstance(messages[-1], dict) or messages[-1].get("role") != "user":
                raise ValueError("A última mensagem precisa ser do usuário.")
            parts = []
            for message in messages:
                if not isinstance(message, dict) or message.get("role") not in {
                    "user", "assistant"
                }:
                    raise ValueError("Papel de mensagem inválido.")
                content = message.get("content")
                if not isinstance(content, str) or len(content) > 1000:
                    raise ValueError("Cada mensagem deve ter até 1.000 caracteres.")
                if message["role"] == "user":
                    speaker = "Usuário"
                    if not content.lstrip().startswith("Problema:"):
                        content = f"Problema: {content}"
                else:
                    speaker = "Maria"
                parts.append(f"{speaker}: {content.strip()}\n")
            prompt = "".join(parts) + "Maria:"
            torch = __import__("torch")
            prompt_ids = self.tokenizer.encode(prompt)
            ids = prompt_ids[-max(1, self.shape.context - 1):]
            generated = []
            token_activity = []
            for _ in range(max_tokens):
                self._activity_capture = []
                window = torch.tensor(
                    [ids[-self.shape.context:]], device=self.device
                )
                with torch.no_grad():
                    logits = self.model(window)[0, -1].float()
                    probs = torch.softmax(logits / float(temperature), dim=-1)
                    token = torch.multinomial(probs, 1).item()
                ids.append(token)
                generated.append(token)
                token_activity.append(list(self._activity_capture))
                text = self.tokenizer.decode(generated)
                if "\nUsuário:" in text or "\nMaria:" in text:
                    break

            response = self.tokenizer.decode(generated).strip()
            layers = self.shape.n_layer
            if token_activity:
                activity = torch.stack([
                    torch.stack(sample[:layers]) for sample in token_activity
                ]).detach().cpu().tolist()
            else:
                activity = []
            return {
                "response": response,
                "activity": activity,
                "layers": layers,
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
            elif route == "/api/stop":
                self._json(200, {"job": STATE.stop_job()})
            else:
                self._json(404, {"error": "Rota não encontrada."})
        except ValueError as exc:
            self._json(400, {"error": str(exc)})
        except FileNotFoundError as exc:
            self._json(404, {"error": str(exc)})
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
