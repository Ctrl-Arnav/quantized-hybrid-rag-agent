import ast
import operator as op

from src.schemas import AgentAction

_ALLOWED_OPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.USub: op.neg,
    ast.UAdd: op.pos,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def safe_calculate(expression: str) -> str:
    """Safely evaluate basic arithmetic expressions without raw eval()."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _eval_node(tree.body)
        return f"{result:.6g}"
    except Exception as exc:
        return f"Calculator error: {exc}"


def execute_tool(action: AgentAction) -> str:
    if action.tool_name == "answer_from_context":
        return str(action.tool_args.get("answer", ""))
    if action.tool_name == "calculator":
        expr = str(action.tool_args.get("expression", ""))
        return f"Computed result for `{expr}` = {safe_calculate(expr)}"
    if action.tool_name == "insufficient_context":
        return str(
            action.tool_args.get(
                "reason", "Insufficient context in retrieved documents to answer reliably."
            )
        )
    return "Unknown tool."
