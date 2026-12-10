import ast
import math
import operator

import simpleeval
import torch

from comfy_api.latest import io

from .sigmas_operations import checked


def as_tensor(value):
    if torch.is_tensor(value):
        return value
    return torch.as_tensor(value, dtype=torch.float32)


def on_tensors(function):
    def call(*values):
        return function(*[as_tensor(value) for value in values])
    return call


def smallest(first, second=None):
    if second is None:
        return as_tensor(first).min()
    return torch.minimum(as_tensor(first), as_tensor(second))


def largest(first, second=None):
    if second is None:
        return as_tensor(first).max()
    return torch.maximum(as_tensor(first), as_tensor(second))


def on_tensors_or_guarded(tensor_operation, guarded_operation):
    def operate(left, right):
        if torch.is_tensor(left) or torch.is_tensor(right):
            return tensor_operation(left, right)
        return guarded_operation(left, right)
    return operate


FORMULA_FUNCTIONS = {
    "sin":    on_tensors(torch.sin),
    "cos":    on_tensors(torch.cos),
    "tan":    on_tensors(torch.tan),
    "asin":   on_tensors(torch.asin),
    "acos":   on_tensors(torch.acos),
    "atan":   on_tensors(torch.atan),
    "sinh":   on_tensors(torch.sinh),
    "cosh":   on_tensors(torch.cosh),
    "tanh":   on_tensors(torch.tanh),
    "exp":    on_tensors(torch.exp),
    "log":    on_tensors(torch.log),
    "log2":   on_tensors(torch.log2),
    "log10":  on_tensors(torch.log10),
    "sqrt":   on_tensors(torch.sqrt),
    "abs":    on_tensors(torch.abs),
    "floor":  on_tensors(torch.floor),
    "ceil":   on_tensors(torch.ceil),
    "round":  on_tensors(torch.round),
    "sign":   on_tensors(torch.sign),
    "clamp":  lambda value, low, high: torch.clamp(as_tensor(value), min=low, max=high),
    "where":  lambda condition, if_true, if_false: torch.where(condition, as_tensor(if_true), as_tensor(if_false)),
    "min":    smallest,
    "max":    largest,
    "sum":    lambda value: as_tensor(value).sum(),
    "mean":   lambda value: as_tensor(value).mean(),
    "cumsum": lambda value: torch.cumsum(as_tensor(value), dim=0),
    "flip":   lambda value: torch.flip(as_tensor(value), dims=[0]),
    "sort":   lambda value: torch.sort(as_tensor(value)).values,
    "len":    len,
}


def evaluate_formula(formula, length, a=None, b=None, c=None, x=1.0, y=1.0, z=1.0):
    if length == 0:
        connected_lengths = [len(values) for values in (a, b, c) if values is not None]
        if not connected_lengths:
            raise ValueError("Sigmas Formula: set length, or connect a list to a, b or c.")
        length = min(connected_lengths)

    names = {
        "a":  a[:length] if a is not None else None,
        "b":  b[:length] if b is not None else None,
        "c":  c[:length] if c is not None else None,
        "x":  torch.full((length,), x),
        "y":  torch.full((length,), y),
        "z":  torch.full((length,), z),
        "s":  torch.arange(0.0, length),
        "pi": math.pi,
        "e":  math.e,
    }
    functions = dict(FORMULA_FUNCTIONS)
    functions["linspace"] = lambda start, end: torch.linspace(start, end, length)

    evaluator = simpleeval.SimpleEval(names=names, functions=functions)
    evaluator.operators[ast.Add]  = on_tensors_or_guarded(operator.add, simpleeval.safe_add)
    evaluator.operators[ast.Mult] = on_tensors_or_guarded(operator.mul, simpleeval.safe_mult)
    evaluator.operators[ast.Pow]  = on_tensors_or_guarded(operator.pow, simpleeval.safe_power)
    del evaluator.nodes[ast.Attribute]

    try:
        result = evaluator.eval(formula)
    except (simpleeval.InvalidExpression, SyntaxError) as error:
        raise ValueError(f"Sigmas Formula: {str(error).rstrip('.')}. Allowed functions: {', '.join(sorted(functions))}.") from error

    result = as_tensor(result).to(torch.float32)
    if result.ndim == 0:
        result = result.repeat(length)
    return result


class SigmasFormula(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SigmasFormula",
            display_name="Sigmas Formula",
            category="RES4LYF/sigmas",
            inputs=[
                io.String.Input("formula", default="s", multiline=True,
                                tooltip="A formula over the lists a, b, c, the numbers x, y, z and the position s (0, 1, 2, ...).\n"
                                        "Functions: " + ", ".join(sorted(list(FORMULA_FUNCTIONS) + ["linspace"])) + "."),
                io.Float.Input("x", default=1.0, min=-100000.0, max=100000.0, step=0.01),
                io.Float.Input("y", default=1.0, min=-100000.0, max=100000.0, step=0.01),
                io.Float.Input("z", default=1.0, min=-100000.0, max=100000.0, step=0.01),
                io.Int.Input("length", default=0, min=0, max=100000, tooltip="Number of values. 0 uses the shortest connected list."),
                io.Sigmas.Input("a", optional=True),
                io.Sigmas.Input("b", optional=True),
                io.Sigmas.Input("c", optional=True),
            ],
            outputs=[io.Sigmas.Output(display_name="sigmas")],
        )

    @classmethod
    def execute(cls, formula, x, y, z, length, a=None, b=None, c=None):
        return io.NodeOutput(checked(evaluate_formula(formula, length, a=a, b=b, c=c, x=x, y=y, z=z), "Sigmas Formula"))
