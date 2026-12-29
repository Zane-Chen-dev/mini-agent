"""Bounded decimal arithmetic. Parse the expression without executing Python."""

import ast
import operator
import re
from decimal import Decimal, DecimalException, localcontext

from pydantic import BaseModel, ConfigDict, Field

from .registry import Policy, Tool, ToolInputError


class CalculatorArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expression: str = Field(
        min_length=1,
        max_length=160,
        description="The full arithmetic expression including all parentheses.",
    )


_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_INVALID = "Use decimal numbers, parentheses and +, -, *, / only."


def calculate(expression: str) -> str:
    source = expression.strip().translate(str.maketrans("×÷−（）", "*/-()"))
    if len(expression) > 160 or source.count("(") > 16:
        raise ToolInputError("Expression too complex.")
    if not re.fullmatch(r"[0-9.()+*/ \t-]+", source):
        raise ToolInputError(_INVALID)
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError:
        raise ToolInputError(_INVALID) from None

    def visit(node: ast.AST, depth: int) -> Decimal:
        if depth > 20:
            raise ToolInputError("Expression too complex.")
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            # Keep the literal's decimal digits, not the parser's binary float.
            token = ast.get_source_segment(source, node)
            if not token or len(token.replace(".", "").lstrip("0")) > 28:
                raise ToolInputError("Use numbers with at most 28 significant digits.")
            return Decimal(token)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](visit(node.operand, depth + 1))
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left, right = visit(node.left, depth + 1), visit(node.right, depth + 1)
            if isinstance(node.op, ast.Div) and not right:
                raise ToolInputError("Division by zero is undefined.")
            return _BINARY[type(node.op)](left, right)
        raise ToolInputError(_INVALID)

    with localcontext() as ctx:
        ctx.prec = 28
        ctx.Emax = 80
        try:
            result = visit(tree.body, 0)
        except DecimalException:
            raise ToolInputError("Result out of range.") from None
        if result and abs(result.adjusted()) > 80:
            raise ToolInputError("Result out of range.")
        return format(result.normalize(), "f") if result else "0"


CALCULATOR = Tool(
    name="calculator",
    description=(
        "Evaluate an exact arithmetic expression. Copy the original numbers, "
        "parentheses and operators without simplifying."
    ),
    parameters=CalculatorArgs,
    handler=calculate,
    policy=Policy.READ_ONLY,
    timeout=1.0,
)
