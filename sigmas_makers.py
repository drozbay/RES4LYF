import math

import torch

from comfy_api.latest import io

from .sigmas_operations import checked


# Tan Scheduler

def tan_curve(count, slope, pivot, start, end):
    def height(position):
        return ((2 / math.pi) * math.atan(-slope * (position - pivot)) + 1) / 2

    highest = height(0)
    lowest  = height(count - 1)
    return [(height(position) - lowest) * (1 / (highest - lowest)) * (start - end) + end for position in range(count)]


def two_tan_curves(steps, midpoint, start, middle, end, pivot_1, pivot_2, slope_1, slope_2):
    count = steps + 2
    second_count = count - midpoint
    first_count  = count - second_count

    first  = tan_curve(first_count,  slope_1, pivot_1,               start,  middle)
    second = tan_curve(second_count, slope_2, pivot_2 - first_count, middle, end)
    return first[:-1] + second


def tan_two(steps, start, end, middle, pivot_1, pivot_2, slope_1, slope_2):
    count = steps + 2
    midpoint = int((count * pivot_1 + count * pivot_2) / 2)
    return two_tan_curves(steps, midpoint, start, middle, end, int(count * pivot_1), int(count * pivot_2), slope_1 / (count / 40), slope_2 / (count / 40))


def tan_two_in_steps(steps, start, end, middle, midpoint, pivot_1, pivot_2, slope_1, slope_2):
    return two_tan_curves(steps, midpoint, start, middle, end, pivot_1, pivot_2, slope_1, slope_2)


def tan_one(steps, start, end, offset, slope):
    return tan_curve(steps + 1, slope, offset, start, end)


TAN_CURVES = {
    "two":           tan_two,
    "two, in steps": tan_two_in_steps,
    "one":           tan_one,
}


class TanSchedulerV2(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TanSchedulerV2",
            display_name="Tan Scheduler",
            category="RES4LYF/schedulers",
            inputs=[
                io.Int.Input("steps", default=40, min=1, max=100000),
                io.Float.Input("start", default=1.0, min=-100000.0, max=100000.0, step=0.01, tooltip="First value of the schedule."),
                io.Float.Input("end", default=0.0, min=-100000.0, max=100000.0, step=0.01, tooltip="Last value of the schedule."),
                io.Boolean.Input("pad", default=False, tooltip="Add a 0 after the last value."),
                io.DynamicCombo.Input(
                    "curves",
                    tooltip="two: two S-curves joined at a middle value, bend points as fractions of the steps. The defaults give bong_tangent.\n"
                            "two, in steps: the same, with the bend points and the join given as step numbers.\n"
                            "one: a single S-curve.",
                    options=[
                        io.DynamicCombo.Option("two", [
                            io.Float.Input("middle", default=0.5, min=-100000.0, max=100000.0, step=0.01, tooltip="Value where the two curves join."),
                            io.Float.Input("pivot_1", default=0.6, min=-100000.0, max=100000.0, step=0.01, tooltip="Where the first curve bends, as a fraction of the steps."),
                            io.Float.Input("pivot_2", default=0.6, min=-100000.0, max=100000.0, step=0.01, tooltip="Where the second curve bends, as a fraction of the steps."),
                            io.Float.Input("slope_1", default=0.2, min=-100000.0, max=100000.0, step=0.01, tooltip="Steepness of the first curve."),
                            io.Float.Input("slope_2", default=0.2, min=-100000.0, max=100000.0, step=0.01, tooltip="Steepness of the second curve."),
                        ]),
                        io.DynamicCombo.Option("two, in steps", [
                            io.Float.Input("middle", default=0.5, min=-100000.0, max=100000.0, step=0.01, tooltip="Value where the two curves join."),
                            io.Int.Input("midpoint", default=20, min=0, max=100000, tooltip="Step where the two curves join."),
                            io.Int.Input("pivot_1", default=10, min=0, max=100000, tooltip="Step where the first curve bends."),
                            io.Int.Input("pivot_2", default=30, min=0, max=100000, tooltip="Step where the second curve bends."),
                            io.Float.Input("slope_1", default=1.0, min=-100000.0, max=100000.0, step=0.01, tooltip="Steepness of the first curve."),
                            io.Float.Input("slope_2", default=1.0, min=-100000.0, max=100000.0, step=0.01, tooltip="Steepness of the second curve."),
                        ]),
                        io.DynamicCombo.Option("one", [
                            io.Float.Input("offset", default=20.0, min=0.0, max=100000.0, step=0.1, tooltip="Step where the curve bends."),
                            io.Float.Input("slope", default=0.2, min=-100000.0, max=100000.0, step=0.01, tooltip="Steepness of the curve."),
                        ]),
                    ],
                ),
            ],
            outputs=[io.Sigmas.Output(display_name="sigmas")],
        )

    @classmethod
    def execute(cls, steps, start, end, pad, curves):
        settings = {name: value for name, value in curves.items() if name != "curves"}
        values = TAN_CURVES[curves["curves"]](steps, start, end, **settings)
        if pad:
            values = values + [0]
        return io.NodeOutput(checked(torch.tensor(values), "Tan Scheduler", curves["curves"]))



# Sigmas Chaos

def truncated_bell(count, width, generator):
    values = 0.5 + width * torch.randn(count, generator=generator, dtype=torch.float64)
    for _ in range(100):
        outside = (values < 0) | (values > 1)
        if not outside.any():
            break
        values[outside] = 0.5 + width * torch.randn(int(outside.sum()), generator=generator, dtype=torch.float64)
    return values.clamp(0, 1)


def iterate_map(count, first, step):
    value = first
    for _ in range(100):
        value = step(value)
    values = []
    for _ in range(count):
        value = step(value)
        values.append(value)
    return values


def henon_values(count, first):
    x, y = first, 0.0
    values = []
    for position in range(count + 100):
        x, y = 1 - 1.4 * x * x + y, 0.3 * x
        if position >= 100:
            values.append((x + 1.2848) / 2.5578)
    return values


def spread_between_0_and_1(spread, count, generator, width=0.15, chance=0.5):
    uniform = torch.rand(count, generator=generator, dtype=torch.float64)
    if spread == "even":
        return uniform
    if spread == "bell":
        return truncated_bell(count, width, generator)
    if spread == "edges":
        return torch.sin(uniform * (math.pi / 2)) ** 2
    if spread == "low":
        return uniform ** 2
    if spread == "high":
        return 1 - uniform ** 2
    if spread == "coin flip":
        return (uniform < chance).to(torch.float64)

    first = 0.05 + 0.9 * uniform[0].item()
    if spread == "logistic":
        values = iterate_map(count, first, lambda x: 3.99 * x * (1 - x))
    elif spread == "tent":
        values = iterate_map(count, first, lambda x: 1.9999 * min(x, 1 - x))
    elif spread == "sine":
        values = iterate_map(count, first, lambda x: math.sin(math.pi * x))
    elif spread == "henon":
        values = henon_values(count, first - 0.5)
    else:
        values = [(x + 1) / 2 for x in iterate_map(count, 2 * first - 1, lambda x: min(max(4 * x ** 3 - 3 * x, -1.0), 1.0))]
    return torch.tensor(values, dtype=torch.float64).clamp(0, 1)


def drift(values, step_size):
    position = values[0].item()
    drifted = [position]
    for value in values[1:].tolist():
        position += (value - 0.5) * 2 * step_size
        if position < 0:
            position = -position
        if position > 1:
            position = 2 - position
        position = min(max(position, 0.0), 1.0)
        drifted.append(position)
    return torch.tensor(drifted, dtype=torch.float64)


def random_list(seed, low, high, length, spread, movement, step_size=0.25, width=0.15, chance=0.5):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    values = spread_between_0_and_1(spread, length, generator, width=width, chance=chance)
    if movement == "drifting":
        values = drift(values, step_size)
    return (low + values * (high - low)).to(torch.float32)


class SigmasChaosV2(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SigmasChaosV2",
            display_name="Sigmas Chaos",
            category="RES4LYF/sigmas",
            inputs=[
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                io.Float.Input("min", default=0.0, min=-10000.0, max=10000.0, step=0.01, tooltip="Lowest value the list can hold."),
                io.Float.Input("max", default=1.0, min=-10000.0, max=10000.0, step=0.01, tooltip="Highest value the list can hold."),
                io.Int.Input("length", default=20, min=1, max=100000, tooltip="Number of values."),
                io.DynamicCombo.Input(
                    "spread",
                    tooltip="even: every value between min and max is equally likely.\n"
                            "bell: most values near the middle.\n"
                            "edges: most values near min or max.\n"
                            "low: values crowd toward min.\n"
                            "high: values crowd toward max.\n"
                            "coin flip: every value is exactly min or max.\n"
                            "logistic, tent, sine, henon, cubic: values from a chaotic map of that name.",
                    options=[
                        io.DynamicCombo.Option("even", []),
                        io.DynamicCombo.Option("bell", [
                            io.Float.Input("width", default=0.15, min=0.01, max=1.0, step=0.01, tooltip="Width of the bell as a share of the range."),
                        ]),
                        io.DynamicCombo.Option("edges", []),
                        io.DynamicCombo.Option("low", []),
                        io.DynamicCombo.Option("high", []),
                        io.DynamicCombo.Option("coin flip", [
                            io.Float.Input("chance", default=0.5, min=0.0, max=1.0, step=0.01, tooltip="How often max comes up."),
                        ]),
                        io.DynamicCombo.Option("logistic", []),
                        io.DynamicCombo.Option("tent", []),
                        io.DynamicCombo.Option("sine", []),
                        io.DynamicCombo.Option("henon", []),
                        io.DynamicCombo.Option("cubic", []),
                    ],
                ),
                io.DynamicCombo.Input(
                    "movement",
                    tooltip="jumpy: each value is independent of the one before.\n"
                            "drifting: each value moves a little from the one before.",
                    options=[
                        io.DynamicCombo.Option("jumpy", []),
                        io.DynamicCombo.Option("drifting", [
                            io.Float.Input("step_size", default=0.25, min=0.01, max=1.0, step=0.01, tooltip="Largest move from one value to the next, as a share of the range."),
                        ]),
                    ],
                ),
                io.Sigmas.Input("sigmas", optional=True, tooltip="The output takes the length of this list."),
            ],
            outputs=[io.Sigmas.Output(display_name="sigmas")],
        )

    @classmethod
    def execute(cls, seed, min, max, length, spread, movement, sigmas=None):
        if sigmas is not None:
            length = len(sigmas)
        settings = {name: value for name, value in {**spread, **movement}.items() if name not in ("spread", "movement")}
        result = random_list(seed, min, max, length, spread["spread"], movement["movement"], **settings)
        return io.NodeOutput(checked(result, "Sigmas Chaos", f'{spread["spread"]}, {movement["movement"]}'))
