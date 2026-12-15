"""Backend PyTorch (GPU ou CPU) com a mesma interface do NumpyLM.

Usado pelo preset local: numa RTX, a rede desenvolvida treina na GPU.
Sem torch instalado, o experimento local cai para o backend numpy.
"""

from __future__ import annotations

import math

import numpy as np

from .develop import Architecture


def torch_cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def device_index(device: str, current: int = 0) -> int:
    """Indice numerico do device ('cuda' -> atual, 'cuda:1' -> 1).

    torch.cuda.set_per_process_memory_fraction exige indice explicito;
    passar torch.device('cuda') sem indice levanta ValueError.
    """
    if ":" in device:
        return int(device.rsplit(":", 1)[1])
    return current


class TorchLM:
    _vram_fraction_set = False

    def __init__(
        self, arch: Architecture, seed: int = 0, device: str = "cuda",
        vram_fraction: float | None = None,
    ) -> None:
        import torch

        self.torch = torch
        self.arch = arch
        self.device = torch.device(device)
        if (
            self.device.type == "cuda"
            and vram_fraction is not None
            and not TorchLM._vram_fraction_set
        ):
            index = device_index(device, torch.cuda.current_device())
            torch.cuda.set_per_process_memory_fraction(vram_fraction, index)
            TorchLM._vram_fraction_set = True
        generator = torch.Generator(device="cpu").manual_seed(seed)
        v, e = arch.vocab_size, arch.embedding_dim

        def param(shape, sd):
            tensor = torch.randn(shape, generator=generator) * sd
            return tensor.to(self.device).requires_grad_(True)

        self.embedding = param((v, e), 0.1)
        sizes = [arch.input_dim, *arch.hidden_dims]
        self.weights, self.biases, self.masks, self.act_masks = [], [], [], []
        for layer in range(len(arch.hidden_dims)):
            n_in, n_out = sizes[layer], sizes[layer + 1]
            sd = arch.init_scale * math.sqrt(2.0 / (n_in + n_out))
            mask = torch.tensor(arch.masks[layer], dtype=torch.float32, device=self.device)
            w = param((n_out, n_in), sd)
            with torch.no_grad():
                w.mul_(mask)
            w.register_hook(lambda grad, m=mask: grad * m)
            self.weights.append(w)
            self.biases.append(
                torch.zeros(n_out, device=self.device, requires_grad=True)
            )
            self.masks.append(mask)
            self.act_masks.append(
                {
                    name: torch.tensor(
                        [1.0 if a == name else 0.0 for a in arch.activations[layer]],
                        device=self.device,
                    )
                    for name in ("tanh", "relu", "sigmoid")
                }
            )
        last = arch.hidden_dims[-1]
        self.out_w = param((v, last), math.sqrt(1.0 / last))
        self.out_b = torch.zeros(v, device=self.device, requires_grad=True)

        params = (
            [self.embedding]
            + [p for pair in zip(self.weights, self.biases) for p in pair]
            + [self.out_w, self.out_b]
        )
        self._params = params
        self.optimizer = torch.optim.AdamW(
            params, lr=arch.learning_rate, weight_decay=arch.weight_decay
        )

    def load_weights(self, generated: dict) -> None:
        """Substitui os pesos pelos gerados pela CPPN (v3)."""
        torch = self.torch
        with torch.no_grad():
            self.embedding.copy_(
                torch.as_tensor(generated["embedding"], device=self.device))
            for param, w in zip(self.weights, generated["weights"]):
                param.copy_(torch.as_tensor(w, device=self.device))
            for param, b in zip(self.biases, generated["biases"]):
                param.copy_(torch.as_tensor(b, device=self.device))
            self.out_w.copy_(torch.as_tensor(generated["out_w"], device=self.device))
            self.out_b.copy_(torch.as_tensor(generated["out_b"], device=self.device))

    def set_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def _forward(self, contexts):
        torch = self.torch
        x = self.embedding[contexts].reshape(len(contexts), -1)
        a = x
        for layer in range(len(self.weights)):
            z = a @ self.weights[layer].T + self.biases[layer]
            masks = self.act_masks[layer]
            a = (
                torch.tanh(z) * masks["tanh"]
                + torch.relu(z) * masks["relu"]
                + torch.sigmoid(z) * masks["sigmoid"]
            )
        return a @ self.out_w.T + self.out_b

    def _to_device(self, contexts: np.ndarray, targets: np.ndarray):
        torch = self.torch
        return (
            torch.as_tensor(np.asarray(contexts), dtype=torch.long, device=self.device),
            torch.as_tensor(np.asarray(targets), dtype=torch.long, device=self.device),
        )

    def loss(self, contexts: np.ndarray, targets: np.ndarray) -> float:
        torch = self.torch
        total, count = 0.0, 0
        with torch.no_grad():
            for start in range(0, len(targets), 1024):
                batch_c, batch_t = self._to_device(
                    contexts[start : start + 1024], targets[start : start + 1024]
                )
                loss = torch.nn.functional.cross_entropy(
                    self._forward(batch_c), batch_t, reduction="sum"
                )
                total += float(loss.item())
                count += len(batch_t)
        return total / max(1, count)

    def train_batch(self, contexts: np.ndarray, targets: np.ndarray) -> float:
        torch = self.torch
        batch_c, batch_t = self._to_device(contexts, targets)
        loss = torch.nn.functional.cross_entropy(self._forward(batch_c), batch_t)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self._params, 1.0)
        self.optimizer.step()
        with torch.no_grad():
            for w, mask in zip(self.weights, self.masks):
                w.mul_(mask)
        return float(loss.item())

    def generate(
        self, prompt_ids: list[int], length: int = 220,
        temperature: float = 0.8, seed: int = 0,
    ) -> list[int]:
        torch = self.torch
        rng = np.random.default_rng(seed)
        ids = list(prompt_ids)
        with torch.no_grad():
            for _ in range(length):
                context = ids[-self.arch.context :]
                if len(context) < self.arch.context:
                    context = [0] * (self.arch.context - len(context)) + context
                batch_c, _ = self._to_device(np.array([context]), np.array([0]))
                logits = self._forward(batch_c)[0] / max(0.05, temperature)
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                ids.append(int(rng.choice(len(probs), p=probs / probs.sum())))
        return ids
