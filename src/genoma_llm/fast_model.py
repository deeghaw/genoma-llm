"""Treino vetorizado em numpy para a v2 (Adam, batches).

A rede e a mesma da v1 -- embedding + camadas ocultas esparsas com
ativacoes mistas + saida -- mas treinada em lote, o que permite corpus
100x maior, contexto longo e orcamentos de centenas de KiB.
"""

from __future__ import annotations

import math

import numpy as np

from .develop import Architecture


class NumpyLM:
    def __init__(self, arch: Architecture, seed: int = 0) -> None:
        self.arch = arch
        rng = np.random.default_rng(seed)
        v, e = arch.vocab_size, arch.embedding_dim
        self.embedding = (rng.standard_normal((v, e)) * 0.1).astype(np.float32)

        sizes = [arch.input_dim, *arch.hidden_dims]
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        self.masks: list[np.ndarray] = []
        self.act_index: list[dict[str, np.ndarray]] = []
        for layer in range(len(arch.hidden_dims)):
            n_in, n_out = sizes[layer], sizes[layer + 1]
            sd = arch.init_scale * math.sqrt(2.0 / (n_in + n_out))
            mask = np.array(arch.masks[layer], dtype=np.float32)
            w = (rng.standard_normal((n_out, n_in)) * sd).astype(np.float32) * mask
            self.weights.append(w)
            self.biases.append(np.zeros(n_out, dtype=np.float32))
            self.masks.append(mask)
            self.act_index.append(
                {
                    name: np.array(
                        [i for i, a in enumerate(arch.activations[layer]) if a == name],
                        dtype=int,
                    )
                    for name in ("tanh", "relu", "sigmoid")
                }
            )
        last = arch.hidden_dims[-1]
        self.out_w = (
            rng.standard_normal((v, last)) * math.sqrt(1.0 / last)
        ).astype(np.float32)
        self.out_b = np.zeros(v, dtype=np.float32)

        # Estado do Adam para todos os parametros.
        self._params: list[np.ndarray] = (
            [self.embedding]
            + [p for pair in zip(self.weights, self.biases) for p in pair]
            + [self.out_w, self.out_b]
        )
        self._m = [np.zeros_like(p) for p in self._params]
        self._v = [np.zeros_like(p) for p in self._params]
        self._step = 0

    # -- forward ----------------------------------------------------------
    def _activate(self, layer: int, z: np.ndarray) -> np.ndarray:
        a = np.empty_like(z)
        idx = self.act_index[layer]
        if len(idx["tanh"]):
            a[:, idx["tanh"]] = np.tanh(z[:, idx["tanh"]])
        if len(idx["relu"]):
            a[:, idx["relu"]] = np.maximum(0.0, z[:, idx["relu"]])
        if len(idx["sigmoid"]):
            a[:, idx["sigmoid"]] = 1.0 / (1.0 + np.exp(-np.clip(z[:, idx["sigmoid"]], -30, 30)))
        return a

    def _derivative(self, layer: int, z: np.ndarray, a: np.ndarray) -> np.ndarray:
        d = np.empty_like(z)
        idx = self.act_index[layer]
        if len(idx["tanh"]):
            t = a[:, idx["tanh"]]
            d[:, idx["tanh"]] = 1.0 - t * t
        if len(idx["relu"]):
            d[:, idx["relu"]] = (z[:, idx["relu"]] > 0).astype(np.float32)
        if len(idx["sigmoid"]):
            s = a[:, idx["sigmoid"]]
            d[:, idx["sigmoid"]] = s * (1.0 - s)
        return d

    def _forward(self, contexts: np.ndarray):
        # contexts: (batch, context) -> x: (batch, context * embedding_dim)
        x = self.embedding[contexts].reshape(len(contexts), -1)
        activations = [x]
        pre: list[np.ndarray] = []
        a = x
        for layer in range(len(self.weights)):
            z = a @ self.weights[layer].T + self.biases[layer]
            a = self._activate(layer, z)
            pre.append(z)
            activations.append(a)
        logits = a @ self.out_w.T + self.out_b
        return logits, activations, pre

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - logits.max(axis=1, keepdims=True)
        exps = np.exp(shifted)
        return exps / exps.sum(axis=1, keepdims=True)

    # -- avaliacao --------------------------------------------------------
    def loss(self, contexts: np.ndarray, targets: np.ndarray) -> float:
        total, count = 0.0, 0
        for start in range(0, len(targets), 1024):
            batch_c = contexts[start : start + 1024]
            batch_t = targets[start : start + 1024]
            logits, _, _ = self._forward(batch_c)
            probs = self._softmax(logits)
            total += float(-np.log(np.maximum(1e-12, probs[np.arange(len(batch_t)), batch_t])).sum())
            count += len(batch_t)
        return total / max(1, count)

    def load_weights(self, generated: dict) -> None:
        """Substitui os pesos pelos gerados pela CPPN (v3)."""
        self.embedding = generated["embedding"].astype(np.float32).copy()
        self.weights = [w.astype(np.float32).copy() for w in generated["weights"]]
        self.biases = [b.astype(np.float32).copy() for b in generated["biases"]]
        self.out_w = generated["out_w"].astype(np.float32).copy()
        self.out_b = generated["out_b"].astype(np.float32).copy()
        self._params = (
            [self.embedding]
            + [p for pair in zip(self.weights, self.biases) for p in pair]
            + [self.out_w, self.out_b]
        )
        self._m = [np.zeros_like(p) for p in self._params]
        self._v = [np.zeros_like(p) for p in self._params]
        self._step = 0

    def set_lr(self, lr: float) -> None:
        self.arch.learning_rate = lr

    # -- treino -----------------------------------------------------------
    def train_batch(self, contexts: np.ndarray, targets: np.ndarray) -> float:
        arch = self.arch
        batch = len(targets)
        logits, activations, pre = self._forward(contexts)
        probs = self._softmax(logits)
        loss = float(-np.log(np.maximum(1e-12, probs[np.arange(batch), targets])).mean())

        dlogits = probs
        dlogits[np.arange(batch), targets] -= 1.0
        dlogits /= batch

        grads: dict[int, np.ndarray] = {}
        a_last = activations[-1]
        grads[id(self.out_w)] = dlogits.T @ a_last
        grads[id(self.out_b)] = dlogits.sum(axis=0)
        da = dlogits @ self.out_w

        for layer in reversed(range(len(self.weights))):
            dz = da * self._derivative(layer, pre[layer], activations[layer + 1])
            grads[id(self.weights[layer])] = (dz.T @ activations[layer]) * self.masks[layer]
            grads[id(self.biases[layer])] = dz.sum(axis=0)
            da = dz @ self.weights[layer]

        demb = np.zeros_like(self.embedding)
        dx = da.reshape(batch, arch.context, arch.embedding_dim)
        np.add.at(demb, contexts.reshape(-1), dx.reshape(-1, arch.embedding_dim))
        grads[id(self.embedding)] = demb

        # Grad clipping global: um passo ruim nao mata a rede grande.
        norm = math.sqrt(sum(float((g * g).sum()) for g in grads.values()))
        if norm > 1.0:
            for key in grads:
                grads[key] = grads[key] / norm

        # Adam com weight decay desacoplado (a "apoptose" do genoma).
        self._step += 1
        lr, wd = arch.learning_rate, arch.weight_decay
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for i, param in enumerate(self._params):
            grad = grads[id(param)]
            if param.ndim == 2:
                param -= lr * wd * param
            self._m[i] = beta1 * self._m[i] + (1 - beta1) * grad
            self._v[i] = beta2 * self._v[i] + (1 - beta2) * grad * grad
            m_hat = self._m[i] / (1 - beta1**self._step)
            v_hat = self._v[i] / (1 - beta2**self._step)
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)
        # Pesos fora da mascara continuam mortos.
        for layer in range(len(self.weights)):
            self.weights[layer] *= self.masks[layer]
        return loss

    # -- geracao ----------------------------------------------------------
    def generate(
        self, prompt_ids: list[int], length: int = 200,
        temperature: float = 0.8, seed: int = 0,
    ) -> list[int]:
        rng = np.random.default_rng(seed)
        ids = list(prompt_ids)
        for _ in range(length):
            context = ids[-self.arch.context :]
            if len(context) < self.arch.context:
                context = [0] * (self.arch.context - len(context)) + context
            logits, _, _ = self._forward(np.array([context]))
            scaled = logits[0] / max(0.05, temperature)
            probs = self._softmax(scaled.reshape(1, -1))[0]
            ids.append(int(rng.choice(len(probs), p=probs)))
        return ids
