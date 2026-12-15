"""A rede desenvolvida: um modelo de linguagem de caracteres bem pequeno.

Embedding dos ultimos N caracteres -> camadas ocultas esparsas com
ativacoes mistas (celulas diferenciadas) -> previsao do proximo caractere.
Python puro, sem dependencias: o ponto e a arquitetura, nao a velocidade.
"""

from __future__ import annotations

import math
import random

from .develop import Architecture


def _activate(name: str, z: float) -> float:
    if name == "tanh":
        return math.tanh(z)
    if name == "relu":
        return z if z > 0.0 else 0.0
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))  # sigmoid


def _derivative(name: str, z: float, a: float) -> float:
    if name == "tanh":
        return 1.0 - a * a
    if name == "relu":
        return 1.0 if z > 0.0 else 0.0
    return a * (1.0 - a)  # sigmoid


def _clip(g: float) -> float:
    return -5.0 if g < -5.0 else 5.0 if g > 5.0 else g


class NeuralLM:
    def __init__(self, arch: Architecture, seed: int = 0) -> None:
        self.arch = arch
        rng = random.Random(seed)
        v, e = arch.vocab_size, arch.embedding_dim
        self.embedding = [[rng.gauss(0.0, 0.1) for _ in range(e)] for _ in range(v)]

        sizes = [arch.input_dim, *arch.hidden_dims]
        self.weights: list[list[list[float]]] = []
        self.biases: list[list[float]] = []
        for layer in range(len(arch.hidden_dims)):
            n_in, n_out = sizes[layer], sizes[layer + 1]
            sd = arch.init_scale * math.sqrt(2.0 / (n_in + n_out))
            self.weights.append(
                [
                    [
                        rng.gauss(0.0, sd) if arch.masks[layer][i][j] else 0.0
                        for j in range(n_in)
                    ]
                    for i in range(n_out)
                ]
            )
            self.biases.append([0.0] * n_out)

        # Lista de conexoes existentes por neuronio (a mascara, precomputada
        # para o treino nao varrer zeros).
        self.connections = [
            [
                [j for j, connected in enumerate(row) if connected]
                for row in arch.masks[layer]
            ]
            for layer in range(len(arch.hidden_dims))
        ]

        last = arch.hidden_dims[-1]
        sd = math.sqrt(1.0 / last)
        self.out_w = [[rng.gauss(0.0, sd) for _ in range(last)] for _ in range(v)]
        self.out_b = [0.0] * v

    # -- forward ----------------------------------------------------------
    def _forward(self, context: tuple[int, ...]):
        arch = self.arch
        x: list[float] = []
        for token in context:
            x.extend(self.embedding[token])
        activations = [x]
        pre: list[list[float]] = []
        a = x
        for layer in range(len(arch.hidden_dims)):
            z = []
            for i, row in enumerate(self.weights[layer]):
                s = self.biases[layer][i]
                for j in self.connections[layer][i]:
                    s += row[j] * a[j]
                z.append(s)
            a = [_activate(arch.activations[layer][i], z[i]) for i in range(len(z))]
            pre.append(z)
            activations.append(a)
        logits = [
            bias + sum(w * aj for w, aj in zip(row, a))
            for bias, row in zip(self.out_b, self.out_w)
        ]
        return logits, activations, pre

    @staticmethod
    def _softmax(logits: list[float]) -> list[float]:
        m = max(logits)
        exps = [math.exp(z - m) for z in logits]
        total = sum(exps)
        return [e / total for e in exps]

    # -- avaliacao --------------------------------------------------------
    def loss(self, samples: list[tuple[tuple[int, ...], int]]) -> float:
        total = 0.0
        for context, target in samples:
            logits, _, _ = self._forward(context)
            probs = self._softmax(logits)
            total += -math.log(max(1e-12, probs[target]))
        return total / max(1, len(samples))

    # -- treino (SGD, um exemplo por vez) ---------------------------------
    def train_one(self, context: tuple[int, ...], target: int) -> float:
        arch = self.arch
        lr, wd = arch.learning_rate, arch.weight_decay
        logits, activations, pre = self._forward(context)
        probs = self._softmax(logits)
        loss = -math.log(max(1e-12, probs[target]))

        # Gradiente na saida.
        dlogits = probs[:]
        dlogits[target] -= 1.0
        a_last = activations[-1]
        da = [0.0] * len(a_last)
        for k in range(arch.vocab_size):
            g = _clip(dlogits[k])
            row = self.out_w[k]
            da = [da_j + g * w for da_j, w in zip(da, row)]
            row[:] = [
                w - lr * (g * aj + wd * w) for w, aj in zip(row, a_last)
            ]
            self.out_b[k] -= lr * g

        # Backprop pelas camadas ocultas.
        for layer in reversed(range(len(arch.hidden_dims))):
            a_prev = activations[layer]
            dz = [
                _clip(da[i] * _derivative(arch.activations[layer][i], pre[layer][i], activations[layer + 1][i]))
                for i in range(len(da))
            ]
            da_prev = [0.0] * len(a_prev)
            for i, row in enumerate(self.weights[layer]):
                g = dz[i]
                for j in self.connections[layer][i]:
                    da_prev[j] += g * row[j]
                    row[j] -= lr * (g * a_prev[j] + wd * row[j])
                self.biases[layer][i] -= lr * g
            da = da_prev

        # Gradiente nos embeddings (da agora e o gradiente da entrada).
        e = arch.embedding_dim
        for pos, token in enumerate(context):
            emb = self.embedding[token]
            for j in range(e):
                emb[j] -= lr * (_clip(da[pos * e + j]) + wd * emb[j])
        return loss

    # -- geracao ----------------------------------------------------------
    def generate(
        self,
        prompt_ids: list[int],
        length: int = 120,
        temperature: float = 0.8,
        seed: int = 0,
    ) -> list[int]:
        rng = random.Random(seed)
        ids = list(prompt_ids)
        for _ in range(length):
            context = tuple(ids[-self.arch.context :])
            if len(context) < self.arch.context:
                context = (0,) * (self.arch.context - len(context)) + context
            logits, _, _ = self._forward(context)
            scaled = [z / max(0.05, temperature) for z in logits]
            probs = self._softmax(scaled)
            r, acc, chosen = rng.random(), 0.0, len(probs) - 1
            for i, p in enumerate(probs):
                acc += p
                if r <= acc:
                    chosen = i
                    break
            ids.append(chosen)
        return ids
