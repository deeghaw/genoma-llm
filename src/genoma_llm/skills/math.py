"""Habilidade matemática determinística, com avaliador de expressões restrito."""
from __future__ import annotations

import ast
import math
import operator
import re

from .base import Skill, SkillResult, SkillSpec
from ..semantic_text import fold


MATH_SPEC = SkillSpec(
    id="matematica",
    name="Matemática",
    description="Aritmética, porcentagens, equações lineares simples e expressões.",
    capabilities=("aritmetica", "porcentagem", "equacoes_lineares", "multiplas_etapas"),
    requirements=("entrada textual com expressão ou pergunta matemática",),
    examples=("Quanto é 7 mais 8?", "Quanto é 15% de 200?", "Resolva x + 3 = 10"),
)

_NUMBER_WORDS = {
    "zero": "0", "um": "1", "uma": "1", "dois": "2", "duas": "2",
    "tres": "3", "quatro": "4", "cinco": "5", "seis": "6",
    "sete": "7", "oito": "8", "nove": "9", "dez": "10",
    "onze": "11", "doze": "12", "treze": "13", "quatorze": "14",
    "catorze": "14", "quinze": "15", "dezesseis": "16",
    "dezessete": "17", "dezoito": "18", "dezenove": "19",
    "vinte": "20", "trinta": "30", "quarenta": "40", "cinquenta": "50",
    "sessenta": "60", "setenta": "70", "oitenta": "80", "noventa": "90",
}
_BINARY_OPERATORS = {
    ast.Add: (operator.add, "+"),
    ast.Sub: (operator.sub, "-"),
    ast.Mult: (operator.mul, "×"),
    ast.Div: (operator.truediv, "÷"),
    ast.Pow: (operator.pow, "^"),
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _format(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError("O resultado não é um número finito.")
    if abs(value) > 1e15:
        raise ValueError("O resultado excede o limite permitido.")
    if abs(value - round(value)) < 1e-10:
        return str(int(round(value)))
    return f"{value:.8f}".rstrip("0").rstrip(".").replace(".", ",")


def _number(value: str) -> float:
    return float(value.replace(",", "."))


def _evaluate_expression(node: ast.AST, depth: int = 0) -> tuple[float, list[str]]:
    if depth > 32:
        raise ValueError("A expressão é profunda demais.")
    if isinstance(node, ast.Expression):
        return _evaluate_expression(node.body, depth + 1)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value), []
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        value, steps = _evaluate_expression(node.operand, depth + 1)
        result = _UNARY_OPERATORS[type(node.op)](value)
        return result, steps
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        if type(node.op) is ast.Pow and not isinstance(node.right, ast.Constant):
            raise ValueError("O expoente precisa ser um número literal.")
        left, left_steps = _evaluate_expression(node.left, depth + 1)
        right, right_steps = _evaluate_expression(node.right, depth + 1)
        symbol = _BINARY_OPERATORS[type(node.op)][1]
        if type(node.op) is ast.Pow and (abs(right) > 6 or abs(left) > 1e6):
            raise ValueError("A potência excede o limite permitido.")
        try:
            result = _BINARY_OPERATORS[type(node.op)][0](left, right)
        except (OverflowError, ZeroDivisionError) as error:
            raise ValueError("A expressão não pode ser calculada.") from error
        step = f"{_format(left)} {symbol} {_format(right)} = {_format(result)}"
        return result, left_steps + right_steps + [step]
    raise ValueError("A expressão contém uma operação não permitida.")


def _linear_value(node: ast.AST, depth: int = 0) -> tuple[float, float]:
    if depth > 32:
        raise ValueError("A equação é profunda demais.")
    if isinstance(node, ast.Expression):
        return _linear_value(node.body, depth + 1)
    if isinstance(node, ast.Name) and node.id == "x":
        return 1.0, 0.0
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return 0.0, float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        a, b = _linear_value(node.operand, depth + 1)
        sign = -1.0 if isinstance(node.op, ast.USub) else 1.0
        return sign * a, sign * b
    if isinstance(node, ast.BinOp) and type(node.op) in {
        ast.Add, ast.Sub, ast.Mult, ast.Div
    }:
        a1, b1 = _linear_value(node.left, depth + 1)
        a2, b2 = _linear_value(node.right, depth + 1)
        if isinstance(node.op, ast.Add):
            return a1 + a2, b1 + b2
        if isinstance(node.op, ast.Sub):
            return a1 - a2, b1 - b2
        if isinstance(node.op, ast.Mult):
            if a1 and a2:
                raise ValueError("A equação precisa ser linear.")
            if a1:
                return a1 * b2, b1 * b2
            if a2:
                return a2 * b1, b2 * b1
            return 0.0, b1 * b2
        if a2:
            raise ValueError("Não é possível dividir por uma expressão com x.")
        if b2 == 0:
            raise ValueError("Divisão por zero na equação.")
        return a1 / b2, b1 / b2
    raise ValueError("A equação contém uma operação não permitida.")


def _parse_linear_expression(text: str) -> tuple[float, float]:
    text = re.sub(r"(?<=\d)\s*x\b", "*x", text.strip())
    if re.search(r"\d{17,}", text):
        raise ValueError("Um número da equação excede o limite permitido.")
    try:
        tree = ast.parse(text, mode="eval")
    except (RecursionError, SyntaxError) as error:
        raise ValueError("A equação está incompleta ou inválida.") from error
    return _linear_value(tree)


def _replace_number_words(text: str) -> str:
    for tens in ("vinte", "trinta", "quarenta", "cinquenta", "sessenta",
                 "setenta", "oitenta", "noventa"):
        for unit in ("um", "dois", "duas", "tres", "quatro", "cinco",
                     "seis", "sete", "oito", "nove"):
            pattern = rf"\b{tens}\s+e\s+{unit}\b"
            total = int(_NUMBER_WORDS[tens]) + int(_NUMBER_WORDS[unit])
            text = re.sub(pattern, str(total), text)
    for word, value in sorted(_NUMBER_WORDS.items(), key=lambda item: -len(item[0])):
        text = re.sub(rf"\b{word}\b", value, text)
    return text


def _clean_expression(text: str) -> str:
    normalized = _replace_number_words(fold(text))
    normalized = re.sub(r"^.*?\b(?:quanto\s+(?:e|vale|da)|calcule|resolva)\b", "", normalized)
    normalized = re.sub(r"^.*?\bresultado\s+de\b", "", normalized)
    normalized = normalized.strip().rstrip("?.! ")
    normalized = re.sub(r"\bdividido\s+por\b|\bdivida\s+por\b", "/", normalized)
    normalized = re.sub(r"\bmultiplicado\s+por\b|\bvezes\b|\bx\b", "*", normalized)
    normalized = re.sub(r"\bmais\b|\bsome\b", "+", normalized)
    normalized = re.sub(r"\bmenos\b|\bsubtraia\b", "-", normalized)
    return normalized.strip()


class MathSkill(Skill):
    spec = MATH_SPEC

    def run(self, value: str) -> SkillResult:
        if not isinstance(value, str) or not value.strip() or len(value) > 1000:
            raise ValueError("A tarefa matemática deve conter de 1 a 1.000 caracteres.")
        text = value.strip()
        folded = fold(text)

        percentage = re.search(
            r"(?P<rate>\d+(?:[.,]\d+)?)\s*%\s*(?:de|do|da)\s*"
            r"(?P<base>\d+(?:[.,]\d+)?)",
            folded,
        )
        if percentage:
            rate = _number(percentage.group("rate"))
            base = _number(percentage.group("base"))
            result = rate * base / 100
            answer = _format(result)
            rate_text, base_text = _format(rate), _format(base)
            steps = [
                f"{rate_text}% = {rate_text} ÷ 100 = {_format(rate / 100)}",
                f"{_format(base)} × {_format(rate / 100)} = {answer}",
            ]
            return SkillResult(
                f"{rate_text}% de {base_text} = {answer}. "
                f"Procedimento: {'; '.join(steps)}.",
                evidence=steps,
                metadata={"result": result, "kind": "porcentagem"},
            )

        equation = re.search(
            r"(?<![a-z])(?:resolva\s+)?(?P<left>[^=?]+?)\s*=\s*(?P<right>[^=?]+)",
            folded,
        )
        if equation and re.search(r"\bx\b|(?<=\d)x", equation.group(0)):
            left = _parse_linear_expression(equation.group("left"))
            right = _parse_linear_expression(equation.group("right"))
            coefficient = left[0] - right[0]
            constant = right[1] - left[1]
            if coefficient == 0:
                raise ValueError("A equação não tem uma solução única.")
            result = constant / coefficient
            if not math.isfinite(result) or abs(result) > 1e15:
                raise ValueError("A solução excede o limite permitido.")
            steps = [
                f"Reorganize os termos: { _format(coefficient) }x = {_format(constant)}",
                f"Divida os dois lados por {_format(coefficient)}: x = {_format(result)}",
                f"Verificação por substituição: x = {_format(result)}",
            ]
            return SkillResult(
                f"A solução é x = {_format(result)}. "
                f"Procedimento: {'; '.join(steps)}.",
                evidence=steps,
                metadata={"result": result, "kind": "equacao_linear"},
            )

        expression = _clean_expression(text)
        if not re.fullmatch(r"[0-9x+\-*/().\s^]+", expression):
            raise ValueError("Não consegui interpretar uma expressão matemática suportada.")
        if re.search(r"\d{17,}", expression):
            raise ValueError("Um número da expressão excede o limite permitido.")
        expression = expression.replace("^", "**")
        try:
            tree = ast.parse(expression, mode="eval")
        except (RecursionError, SyntaxError) as error:
            raise ValueError("A expressão matemática está incompleta ou inválida.") from error
        result, steps = _evaluate_expression(tree)
        if not steps:
            raise ValueError("Informe uma operação matemática para calcular.")
        answer = _format(result)
        explanation = "; ".join(steps)
        return SkillResult(
            f"Resultado: {answer}. Procedimento: {explanation}.",
            evidence=steps,
            metadata={"result": result, "kind": "aritmetica"},
        )


def looks_like_math(text: str) -> bool:
    folded = fold(text)
    return bool(
        re.search(r"\d\s*(?:[+\-*/^=]|\b%)|\b(?:calcule|resolva|quanto\s+"
                  r"(?:e|vale|da)|soma|porcentagem|por cento|equacao|"
                  r"mais|menos|vezes|dividido)\b", folded)
    )
