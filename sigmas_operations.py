import math

import numpy as np
import torch
import torch.nn.functional as F

from comfy_api.latest import io

from .res4lyf import RESplain


def position_in_range(values):
    if values.max() > values.min():
        return (values - values.min()) / (values.max() - values.min())
    return torch.zeros_like(values)


def fit_to_range_of(result, sigmas):
    return position_in_range(result) * (sigmas.max() - sigmas.min()) + sigmas.min()


def checked(sigmas, node, option=None):
    if not torch.isfinite(sigmas).all():
        name = f"{node}, {option}" if option else node
        raise ValueError(f"{name}: the result has values that are not a number (NaN or infinity). Change the settings or the input list.")
    return sigmas


def stretch_to_length(sigmas, length):
    return F.interpolate(sigmas.unsqueeze(0).unsqueeze(0), size=length, mode='linear').squeeze(0).squeeze(0)


def without_selector(selected, selector_id):
    return {name: value for name, value in selected.items() if name != selector_id}



# Sigmas Math

def math_multiply(sigmas, multiplier, sigmas2=None):
    if sigmas2 is not None:
        return sigmas * sigmas2 * multiplier
    return sigmas * multiplier


def math_add(sigmas, addend, sigmas2=None):
    if sigmas2 is not None:
        return sigmas + sigmas2 + addend
    return sigmas + addend


def math_power(sigmas, power):
    return sigmas ** power


def math_modulus(sigmas, divisor):
    return sigmas % divisor


def math_floor_divide(sigmas, divisor):
    return sigmas // divisor


def math_abs(sigmas):
    return abs(sigmas)


def math_log2(sigmas, handle_negative, epsilon):
    if not handle_negative:
        return torch.log2(torch.clamp(sigmas, min=epsilon))

    is_negative = sigmas < 0
    result = torch.zeros_like(sigmas)
    result[~is_negative] =  torch.log2(torch.clamp( sigmas[~is_negative], min=epsilon))
    result[ is_negative] = -torch.log2(torch.clamp(-sigmas[ is_negative], min=epsilon))
    return result


def math_sum(sigmas):
    return sigmas.sum().reshape(1)


def math_lerp(sigmas, sigmas_b, t, ensure_length):
    if ensure_length and len(sigmas) != len(sigmas_b):
        if len(sigmas) < len(sigmas_b):
            sigmas   = stretch_to_length(sigmas,   len(sigmas_b))
        else:
            sigmas_b = stretch_to_length(sigmas_b, len(sigmas))
    return (1 - t) * sigmas + t * sigmas_b


def math_if(sigmas, true_sigmas, false_sigmas, threshold, comp_type):
    longest = max(len(sigmas), len(true_sigmas), len(false_sigmas))
    if len(sigmas) != longest:
        sigmas       = stretch_to_length(sigmas,       longest)
    if len(true_sigmas) != longest:
        true_sigmas  = stretch_to_length(true_sigmas,  longest)
    if len(false_sigmas) != longest:
        false_sigmas = stretch_to_length(false_sigmas, longest)

    threshold_tensor = torch.tensor(threshold, device=sigmas.device)
    if comp_type == "greater":
        is_true = sigmas > threshold
    elif comp_type == "less":
        is_true = sigmas < threshold
    elif comp_type == "equal":
        is_true = torch.isclose(sigmas, threshold_tensor)
    else:
        is_true = ~torch.isclose(sigmas, threshold_tensor)
    return torch.where(is_true, true_sigmas, false_sigmas)


def math_match_values(sigmas, reference_sigmas, num_quantiles):
    values = sigmas.cpu().numpy()
    sorted_values = np.sort(values)
    ranks = np.zeros_like(values)
    for i, value in enumerate(values):
        ranks[i] = np.searchsorted(sorted_values, value, side='right') / len(sorted_values)

    targets = np.sort(reference_sigmas.cpu().numpy())
    if len(targets) < num_quantiles:
        old_positions = np.linspace(0, len(targets) - 1, len(targets))
        new_positions = np.linspace(0, len(targets) - 1, num_quantiles)
        targets = np.interp(new_positions, old_positions, targets)
    else:
        targets = targets[np.linspace(0, len(targets) - 1, num_quantiles, dtype=int)]

    matched = np.interp(ranks, np.linspace(0, 1, len(targets)), targets)
    return torch.tensor(matched, device=sigmas.device, dtype=sigmas.dtype)


MATH_OPERATIONS = {
    "multiply":     math_multiply,
    "add":          math_add,
    "power":        math_power,
    "modulus":      math_modulus,
    "floor divide": math_floor_divide,
    "abs":          math_abs,
    "log2":         math_log2,
    "sum":          math_sum,
    "lerp":         math_lerp,
    "if":           math_if,
    "match values": math_match_values,
}


# Sigmas Resample

def value_at(sigmas, position):
    low  = min(int(position), len(sigmas) - 1)
    high = min(low + 1, len(sigmas) - 1)
    share = position - low
    return (1 - share) * sigmas[low] + share * sigmas[high]


def resample_catmull_rom(sigmas, length, tension):
    count = len(sigmas)
    if count < 2:
        return sigmas.repeat(length)

    before = 2 * sigmas[0] - sigmas[1]
    after  = 2 * sigmas[-1] - sigmas[-2]
    points = torch.cat([before.reshape(1), sigmas, after.reshape(1)])
    alpha  = 1.0 - tension

    result = torch.zeros(length, device=sigmas.device, dtype=sigmas.dtype)
    for index in range(length):
        position = index / max(length - 1, 1) * (count - 1)
        segment  = min(int(position), count - 2)
        t  = position - segment
        t2 = t * t
        t3 = t2 * t
        p0, p1, p2, p3 = points[segment], points[segment + 1], points[segment + 2], points[segment + 3]
        result[index] = (
            (-alpha * t3 + 2 * alpha * t2 - alpha * t) * p0 +
            ((2 - alpha) * t3 + (alpha - 3) * t2 + 1) * p1 +
            ((alpha - 2) * t3 + (3 - 2 * alpha) * t2 + alpha * t) * p2 +
            (alpha * t3 - alpha * t2) * p3
        )
    return result


def change_pace(sigmas, pace):
    t = torch.linspace(0, 1, len(sigmas))
    if pace == "quadratic":
        progress = t ** 2
    elif pace == "sigmoid":
        progress = 1 / (1 + torch.exp(-10 * (t - 0.5)))
    else:
        progress = torch.exp(3 * t) - 1
        progress = progress / progress.max()

    result = torch.zeros_like(sigmas)
    for index in range(len(sigmas)):
        result[index] = value_at(sigmas, progress[index].item() * (len(sigmas) - 1))
    return result


class SigmasMath(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SigmasMath",
            display_name="Sigmas Math",
            category="RES4LYF/sigmas",
            inputs=[
                io.Sigmas.Input("sigmas"),
                io.DynamicCombo.Input(
                    "operation",
                    tooltip="multiply: by a number, and by a second list if connected.\n"
                            "add: a number, and a second list if connected.\n"
                            "power: each value raised to a power.\n"
                            "modulus: remainder after dividing by a number.\n"
                            "floor divide: whole number of times a number fits.\n"
                            "abs: negative values made positive.\n"
                            "log2: base 2 logarithm.\n"
                            "sum: one value, the total of the list.\n"
                            "lerp: blend with a second list.\n"
                            "if: pick from one of two lists, value by value.\n"
                            "match values: keep the order of the values, take the values of a second list.",
                    options=[
                        io.DynamicCombo.Option("multiply", [
                            io.Float.Input("multiplier", default=1.0, min=-10000.0, max=10000.0, step=0.01),
                            io.Sigmas.Input("sigmas2", optional=True),
                        ]),
                        io.DynamicCombo.Option("add", [
                            io.Float.Input("addend", default=1.0, min=-1000.0, max=1000.0, step=0.01),
                            io.Sigmas.Input("sigmas2", optional=True),
                        ]),
                        io.DynamicCombo.Option("power", [
                            io.Float.Input("power", default=1.0, min=-100.0, max=100.0, step=0.01),
                        ]),
                        io.DynamicCombo.Option("modulus", [
                            io.Float.Input("divisor", default=1.0, min=-1000.0, max=1000.0, step=0.01),
                        ]),
                        io.DynamicCombo.Option("floor divide", [
                            io.Float.Input("divisor", default=1.0, min=-1000.0, max=1000.0, step=0.01),
                        ]),
                        io.DynamicCombo.Option("abs", []),
                        io.DynamicCombo.Option("log2", [
                            io.Boolean.Input("handle_negative", default=True, tooltip="A negative value gives the negated logarithm of its size."),
                            io.Float.Input("epsilon", default=1e-10, min=1e-15, max=0.1, step=1e-10, tooltip="Values closer to 0 than this are treated as this."),
                        ]),
                        io.DynamicCombo.Option("sum", []),
                        io.DynamicCombo.Option("lerp", [
                            io.Sigmas.Input("sigmas_b"),
                            io.Float.Input("t", default=0.5, min=0.0, max=1.0, step=0.01, tooltip="0 gives sigmas, 1 gives sigmas_b."),
                            io.Boolean.Input("ensure_length", default=True, tooltip="Stretch the shorter list to the length of the longer one."),
                        ]),
                        io.DynamicCombo.Option("if", [
                            io.Sigmas.Input("true_sigmas"),
                            io.Sigmas.Input("false_sigmas"),
                            io.Float.Input("threshold", default=0.5, min=-10000.0, max=10000.0, step=0.01),
                            io.Combo.Input("comp_type", options=["greater", "less", "equal", "not_equal"], default="greater", tooltip="How each value of sigmas is compared with threshold."),
                        ]),
                        io.DynamicCombo.Option("match values", [
                            io.Sigmas.Input("reference_sigmas"),
                            io.Int.Input("num_quantiles", default=100, min=10, max=1000, step=10, tooltip="How finely the reference list is sampled."),
                        ]),
                    ],
                ),
            ],
            outputs=[io.Sigmas.Output(display_name="sigmas")],
        )

    @classmethod
    def execute(cls, sigmas, operation):
        function = MATH_OPERATIONS[operation["operation"]]
        result = function(sigmas, **without_selector(operation, "operation"))
        return io.NodeOutput(checked(result, "Sigmas Math", operation["operation"]))



# Sigmas Curve

def curve_sigmoid(sigmas, variant, gain, offset, normalize_output):
    x = gain * (sigmas + offset)
    if variant == "logistic":
        result = 1.0 / (1.0 + torch.exp(-x))
    elif variant == "tanh":
        result = torch.tanh(x)
    elif variant == "softsign":
        result = x / (1.0 + torch.abs(x))
    elif variant == "hardswish":
        result = x * torch.clamp(x + 3, min=0.0, max=6.0) / 6.0
    elif variant == "mish":
        result = x * torch.tanh(torch.log(1.0 + torch.exp(x)))
    else:
        result = x * torch.sigmoid(x)

    if normalize_output:
        result = fit_to_range_of(result, sigmas)
    return result


def ease_out_bounce(t):
    n1 = 7.5625
    d1 = 2.75
    first  = t < 1   / d1
    second = t < 2   / d1
    third  = t < 2.5 / d1

    result = torch.zeros_like(t)
    result = torch.where(first,            n1 * t * t,                                          result)
    result = torch.where(second & ~first,  n1 * (t - 1.5   / d1) * (t - 1.5   / d1) + 0.75,     result)
    result = torch.where(third  & ~second, n1 * (t - 2.25  / d1) * (t - 2.25  / d1) + 0.9375,   result)
    result = torch.where(~third,           n1 * (t - 2.625 / d1) * (t - 2.625 / d1) + 0.984375, result)
    return result


def ease_in(t, easing_type):
    if easing_type == "sine":
        return 1 - torch.cos((t * math.pi) / 2)
    if easing_type == "quad":
        return t * t
    if easing_type == "cubic":
        return t * t * t
    if easing_type == "quart":
        return t * t * t * t
    if easing_type == "quint":
        return t * t * t * t * t
    if easing_type == "expo":
        return torch.where(t == 0, torch.zeros_like(t), torch.pow(2, 10 * t - 10))
    if easing_type == "circ":
        return 1 - torch.sqrt(1 - torch.pow(t, 2))
    if easing_type == "back":
        c1 = 1.70158
        c3 = c1 + 1
        return c3 * t * t * t - c1 * t * t
    if easing_type == "elastic":
        c4 = (2 * math.pi) / 3
        middle = -torch.pow(2, 10 * t - 10) * torch.sin((t * 10 - 10.75) * c4)
        return torch.where(t == 0, torch.zeros_like(t), torch.where(t == 1, torch.ones_like(t), middle))
    return 1 - ease_out_bounce(1 - t)


def ease_out(t, easing_type):
    if easing_type == "sine":
        return torch.sin((t * math.pi) / 2)
    if easing_type == "quad":
        return 1 - (1 - t) * (1 - t)
    if easing_type == "cubic":
        return 1 - torch.pow(1 - t, 3)
    if easing_type == "quart":
        return 1 - torch.pow(1 - t, 4)
    if easing_type == "quint":
        return 1 - torch.pow(1 - t, 5)
    if easing_type == "expo":
        return torch.where(t == 1, torch.ones_like(t), 1 - torch.pow(2, -10 * t))
    if easing_type == "circ":
        return torch.sqrt(1 - torch.pow(t - 1, 2))
    if easing_type == "back":
        c1 = 1.70158
        c3 = c1 + 1
        return 1 + c3 * torch.pow(t - 1, 3) + c1 * torch.pow(t - 1, 2)
    if easing_type == "elastic":
        c4 = (2 * math.pi) / 3
        middle = torch.pow(2, -10 * t) * torch.sin((t * 10 - 0.75) * c4) + 1
        return torch.where(t == 0, torch.zeros_like(t), torch.where(t == 1, torch.ones_like(t), middle))
    return ease_out_bounce(t)


def ease_in_out(t, easing_type):
    first_half = t < 0.5
    if easing_type == "sine":
        return -(torch.cos(math.pi * t) - 1) / 2
    if easing_type == "quad":
        return torch.where(first_half, 2 * t * t,              1 - torch.pow(-2 * t + 2, 2) / 2)
    if easing_type == "cubic":
        return torch.where(first_half, 4 * t * t * t,          1 - torch.pow(-2 * t + 2, 3) / 2)
    if easing_type == "quart":
        return torch.where(first_half, 8 * t * t * t * t,      1 - torch.pow(-2 * t + 2, 4) / 2)
    if easing_type == "quint":
        return torch.where(first_half, 16 * t * t * t * t * t, 1 - torch.pow(-2 * t + 2, 5) / 2)
    if easing_type == "expo":
        return torch.where(first_half, torch.pow(2, 20 * t - 10) / 2, (2 - torch.pow(2, -20 * t + 10)) / 2)
    if easing_type == "circ":
        return torch.where(first_half, (1 - torch.sqrt(1 - torch.pow(2 * t, 2))) / 2, (torch.sqrt(1 - torch.pow(-2 * t + 2, 2)) + 1) / 2)
    if easing_type == "back":
        c1 = 1.70158
        c2 = c1 * 1.525
        return torch.where(first_half, (torch.pow(2 * t, 2) * ((c2 + 1) * 2 * t - c2)) / 2, (torch.pow(2 * t - 2, 2) * ((c2 + 1) * (t * 2 - 2) + c2) + 2) / 2)
    if easing_type == "elastic":
        c5 = (2 * math.pi) / 4.5
        wave = torch.sin((20 * t - 11.125) * c5)
        return torch.where(first_half, -(torch.pow(2, 20 * t - 10) * wave) / 2, (torch.pow(2, -20 * t + 10) * wave) / 2 + 1)
    return torch.where(first_half, (1 - ease_out_bounce(1 - 2 * t)) / 2, (1 + ease_out_bounce(2 * t - 1)) / 2)


def curve_easing(sigmas, easing_type, easing_mode, normalize_input, normalize_output, strength):
    if normalize_input:
        t = position_in_range(sigmas)
    else:
        t = torch.clamp(sigmas, 0.0, 1.0)
    t = t ** strength

    if easing_mode == "in":
        result = ease_in(t, easing_type)
    elif easing_mode == "out":
        result = ease_out(t, easing_type)
    else:
        result = ease_in_out(t, easing_type)

    if normalize_output:
        if normalize_input:
            result = fit_to_range_of(result, sigmas)
        else:
            result = position_in_range(result)
    return result


def curve_hyperbolic(sigmas, function, scale, normalize_output):
    x = sigmas * scale
    if function == "sinh":
        result = torch.sinh(x)
    elif function == "cosh":
        result = torch.cosh(x)
    elif function == "tanh":
        result = torch.tanh(x)
    elif function == "asinh":
        result = torch.asinh(x)
    elif function == "acosh":
        result = torch.acosh(torch.clamp(x, min=1.0))
    else:
        result = torch.atanh(torch.clamp(x, min=-0.99, max=0.99))

    if normalize_output:
        result = fit_to_range_of(result, sigmas)
    return result


def curve_gaussian(sigmas, operation, mean, std, normalize_output):
    if operation == "pdf":
        result = (1 / (std * math.sqrt(2 * math.pi))) * torch.exp(-0.5 * ((sigmas - mean) / std) ** 2)
    elif operation == "cdf":
        result = 0.5 * (1 + torch.erf((sigmas - mean) / (std * math.sqrt(2))))
    elif operation == "inverse_cdf":
        probability = position_in_range(sigmas) * 0.98 + 0.01
        result = mean + std * math.sqrt(2) * torch.erfinv(2 * probability - 1)
    elif operation == "transform":
        distance = sigmas - sigmas.mean()
        if sigmas.std() > 0:
            distance = distance / sigmas.std() * std
        result = distance + mean
    else:
        result = sigmas * torch.exp(-0.5 * ((sigmas - mean) / std) ** 2)

    if normalize_output:
        result = fit_to_range_of(result, sigmas)
    return result


def scale_angle_to_range(angle, out_min, out_max):
    return ((angle + math.pi / 2) / math.pi) * (out_max - out_min) + out_min


def curve_arcsine(sigmas, scale_output, out_min, out_max):
    result = torch.asin(torch.clamp(sigmas, -1.0, 1.0))
    if scale_output:
        result = scale_angle_to_range(result, out_min, out_max)
    return result


def curve_arctangent(sigmas, scale_output, out_min, out_max):
    result = torch.atan(sigmas)
    if scale_output:
        result = scale_angle_to_range(result, out_min, out_max)
    return result


def curve_smoothstep(sigmas, mode, edge0, edge1):
    t = torch.clamp((sigmas - edge0) / (edge1 - edge0), 0.0, 1.0)
    if mode == "smoothstep":
        result = t * t * (3.0 - 2.0 * t)
    else:
        result = t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    return result * (edge1 - edge0) + edge0


def curve_add_a_wave(sigmas, amplitude, frequency, phase, linear_weight):
    position = torch.linspace(0, 1, len(sigmas), device=sigmas.device)
    wave = amplitude * torch.sin(2 * math.pi * frequency * position + phase)
    return linear_weight * sigmas + (1 - linear_weight) * (position * wave)


def smoothing_kernel(kernel, kernel_size, sigma, like):
    half = kernel_size // 2
    x = torch.linspace(-half, half, kernel_size, device=like.device, dtype=like.dtype)
    # triangle, epanechnikov and cosine fall to zero one position past the outermost neighbour
    edge = half + 1
    if kernel == "gaussian":
        weights = torch.exp(-x ** 2 / (2 * sigma ** 2))
    elif kernel == "box":
        weights = torch.ones_like(x)
    elif kernel == "triangle":
        weights = 1.0 - torch.abs(x) / edge
    elif kernel == "epanechnikov":
        weights = 0.75 * (1 - (x / edge) ** 2)
    else:
        weights = torch.cos(x / edge * (math.pi / 2))
    return weights / weights.sum()


def curve_smooth(sigmas, kernel, kernel_size, sigma):
    if kernel_size % 2 == 0:
        kernel_size += 1
    weights = smoothing_kernel(kernel, kernel_size, sigma, like=sigmas)
    padded = F.pad(sigmas.unsqueeze(0).unsqueeze(0), (kernel_size // 2, kernel_size // 2), mode='reflect')
    return F.conv1d(padded, weights.unsqueeze(0).unsqueeze(0)).squeeze()


def curve_range(sigmas, input_range, in_min, in_max, out_min, out_max, clip):
    if input_range == "percentiles":
        values = sigmas.cpu().numpy()
        low  = torch.tensor(np.percentile(values, in_min), device=sigmas.device, dtype=sigmas.dtype)
        high = torch.tensor(np.percentile(values, in_max), device=sigmas.device, dtype=sigmas.dtype)
    else:
        low  = in_min
        high = in_max
    if high == low:
        high = low + 1e-5

    position = (sigmas - low) / (high - low)
    if clip:
        position = torch.clamp(position, 0.0, 1.0)
    return position * (out_max - out_min) + out_min


CURVES = {
    "sigmoid":    curve_sigmoid,
    "easing":     curve_easing,
    "hyperbolic": curve_hyperbolic,
    "gaussian":   curve_gaussian,
    "arcsine":    curve_arcsine,
    "arctangent": curve_arctangent,
    "smoothstep": curve_smoothstep,
    "add a wave": curve_add_a_wave,
    "smooth":     curve_smooth,
    "range":      curve_range,
}

NORMALIZE_OUTPUT_TOOLTIP = "Stretch the result back to the lowest and highest value of the input."


class SigmasCurve(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SigmasCurve",
            display_name="Sigmas Curve",
            category="RES4LYF/sigmas",
            inputs=[
                io.Sigmas.Input("sigmas"),
                io.DynamicCombo.Input(
                    "curve",
                    tooltip="sigmoid: S-shaped squashing functions.\n"
                            "easing: animation easing curves.\n"
                            "hyperbolic: sinh, cosh, tanh and their inverses.\n"
                            "gaussian: bell curve functions.\n"
                            "arcsine: inverse sine of each value.\n"
                            "arctangent: inverse tangent of each value.\n"
                            "smoothstep: smooth ramp between two edges.\n"
                            "add a wave: mix the list with a sine wave that grows along it.\n"
                            "smooth: average each value with its neighbours.\n"
                            "range: move a span of values onto a new span.",
                    options=[
                        io.DynamicCombo.Option("sigmoid", [
                            io.Combo.Input("variant", options=["logistic", "tanh", "softsign", "hardswish", "mish", "swish"], default="logistic"),
                            io.Float.Input("gain", default=1.0, min=0.01, max=10.0, step=0.01, tooltip="Steepness of the curve."),
                            io.Float.Input("offset", default=0.0, min=-10.0, max=10.0, step=0.01, tooltip="Added to each value before the curve."),
                            io.Boolean.Input("normalize_output", default=True, tooltip=NORMALIZE_OUTPUT_TOOLTIP),
                        ]),
                        io.DynamicCombo.Option("easing", [
                            io.Combo.Input("easing_type", options=["sine", "quad", "cubic", "quart", "quint", "expo", "circ", "back", "elastic", "bounce"], default="cubic"),
                            io.Combo.Input("easing_mode", options=["in", "out", "in_out"], default="in_out"),
                            io.Boolean.Input("normalize_input", default=True, tooltip="Stretch the input to 0 to 1 first. Off clamps it to 0 to 1."),
                            io.Boolean.Input("normalize_output", default=True, tooltip=NORMALIZE_OUTPUT_TOOLTIP),
                            io.Float.Input("strength", default=1.0, min=0.1, max=10.0, step=0.1, tooltip="Power applied before the easing curve."),
                        ]),
                        io.DynamicCombo.Option("hyperbolic", [
                            io.Combo.Input("function", options=["sinh", "cosh", "tanh", "asinh", "acosh", "atanh"], default="tanh"),
                            io.Float.Input("scale", default=1.0, min=0.01, max=10.0, step=0.01, tooltip="Multiplies each value before the function."),
                            io.Boolean.Input("normalize_output", default=True, tooltip=NORMALIZE_OUTPUT_TOOLTIP),
                        ]),
                        io.DynamicCombo.Option("gaussian", [
                            io.Combo.Input("operation", options=["pdf", "cdf", "inverse_cdf", "modulate", "transform"], default="pdf",
                                           tooltip="pdf: height of the bell curve at each value.\ncdf: area under the bell curve up to each value.\ninverse_cdf: the value below which that share of the bell curve lies.\nmodulate: each value times the bell curve at that value.\ntransform: moves the list to the given mean and std."),
                            io.Float.Input("mean", default=0.0, min=-10.0, max=10.0, step=0.01, tooltip="Centre of the bell curve."),
                            io.Float.Input("std", default=1.0, min=0.01, max=10.0, step=0.01, tooltip="Width of the bell curve."),
                            io.Boolean.Input("normalize_output", default=True, tooltip=NORMALIZE_OUTPUT_TOOLTIP),
                        ]),
                        io.DynamicCombo.Option("arcsine", [
                            io.Boolean.Input("scale_output", default=True, tooltip="Move the result onto out_min to out_max."),
                            io.Float.Input("out_min", default=0.0, min=-10000.0, max=10000.0, step=0.01),
                            io.Float.Input("out_max", default=1.0, min=-10000.0, max=10000.0, step=0.01),
                        ]),
                        io.DynamicCombo.Option("arctangent", [
                            io.Boolean.Input("scale_output", default=True, tooltip="Move the result onto out_min to out_max."),
                            io.Float.Input("out_min", default=0.0, min=-10000.0, max=10000.0, step=0.01),
                            io.Float.Input("out_max", default=1.0, min=-10000.0, max=10000.0, step=0.01),
                        ]),
                        io.DynamicCombo.Option("smoothstep", [
                            io.Combo.Input("mode", options=["smoothstep", "smootherstep"], default="smoothstep"),
                            io.Float.Input("edge0", default=0.0, min=-10000.0, max=10000.0, step=0.01, tooltip="Where the ramp starts."),
                            io.Float.Input("edge1", default=1.0, min=-10000.0, max=10000.0, step=0.01, tooltip="Where the ramp ends."),
                        ]),
                        io.DynamicCombo.Option("add a wave", [
                            io.Float.Input("amplitude", default=0.5, min=0.0, max=10.0, step=0.01, tooltip="Height of the wave at the end of the list."),
                            io.Float.Input("frequency", default=1.0, min=0.0, max=10.0, step=0.01, tooltip="Number of waves along the list."),
                            io.Float.Input("phase", default=0.0, min=-6.28, max=6.28, step=0.01, tooltip="Shifts the wave along the list, in radians."),
                            io.Float.Input("linear_weight", default=0.5, min=0.0, max=1.0, step=0.01, tooltip="1.0 keeps the list unchanged, 0.0 gives only the wave."),
                        ]),
                        io.DynamicCombo.Option("smooth", [
                            io.Combo.Input("kernel", options=["gaussian", "box", "triangle", "epanechnikov", "cosine"], default="gaussian", tooltip="Shape of the weights given to the neighbours."),
                            io.Int.Input("kernel_size", default=5, min=3, max=51, step=2, tooltip="Number of values averaged together."),
                            io.Float.Input("sigma", default=1.0, min=0.1, max=10.0, step=0.1, tooltip="Width of the gaussian kernel."),
                        ]),
                        io.DynamicCombo.Option("range", [
                            io.Combo.Input("input_range", options=["values", "percentiles"], default="values", tooltip="values: in_min and in_max are values.\npercentiles: in_min and in_max are percentiles of the list, 0 to 100."),
                            io.Float.Input("in_min", default=0.0, min=-10000.0, max=10000.0, step=0.01),
                            io.Float.Input("in_max", default=1.0, min=-10000.0, max=10000.0, step=0.01),
                            io.Float.Input("out_min", default=0.0, min=-10000.0, max=10000.0, step=0.01),
                            io.Float.Input("out_max", default=1.0, min=-10000.0, max=10000.0, step=0.01),
                            io.Boolean.Input("clip", default=True, tooltip="Values outside in_min to in_max are held at the nearest end."),
                        ]),
                    ],
                ),
            ],
            outputs=[io.Sigmas.Output(display_name="sigmas")],
        )

    @classmethod
    def execute(cls, sigmas, curve):
        function = CURVES[curve["curve"]]
        result = function(sigmas, **without_selector(curve, "curve"))
        return io.NodeOutput(checked(result, "Sigmas Curve", curve["curve"]))



# Sigmas Edit

def edit_concat(sigmas, sigmas_2):
    return torch.cat((sigmas, sigmas_2))


def edit_append(sigmas, value, count, additional_sigmas=None):
    result = torch.cat([sigmas, torch.full((count,), value, device=sigmas.device, dtype=sigmas.dtype)])
    if additional_sigmas is not None:
        result = torch.cat([result, additional_sigmas])
    return result


def edit_unpad(sigmas):
    return sigmas[:-1].clone()


def edit_start(sigmas, sigmas_until):
    return sigmas[sigmas_until:].clone()


def edit_truncate(sigmas, sigmas_until):
    return sigmas[:sigmas_until].clone()


def edit_split(sigmas, sigmas_start, sigmas_end):
    return sigmas[sigmas_start:sigmas_end].clone()


def edit_set_floor(sigmas, floor, new_floor):
    sigmas = sigmas.clone()
    sigmas[sigmas <= floor] = new_floor
    return sigmas


def edit_delete_below_floor(sigmas, floor):
    return sigmas[sigmas >= floor]


def edit_delete_duplicates(sigmas):
    differs_from_next = sigmas[:-1] != sigmas[1:]
    keep = torch.cat((differs_from_next, torch.ones(1, dtype=torch.bool, device=sigmas.device)))
    return sigmas[keep]


def edit_cleanup(sigmas, sigmin):
    cleaned = edit_delete_duplicates(sigmas[sigmas >= sigmin])
    return torch.cat((cleaned, torch.zeros(1, device=sigmas.device, dtype=sigmas.dtype)))


def edit_variance_floor(sigmas):
    sigmas = sigmas.clone()
    for i in range(len(sigmas) - 1):
        lowest_next = (-1 + torch.sqrt(1 + 4 * sigmas[i])) / 2
        if 0.0 < sigmas[i + 1] < lowest_next:
            RESplain(f"Sigmas Edit variance floor: step {i + 1} raised from {sigmas[i + 1].item():.4f} to {lowest_next.item() + 0.001:.4f}", level='debug')
            sigmas[i + 1] = lowest_next + 0.001
    return sigmas


EDITS = {
    "concat":             edit_concat,
    "append":             edit_append,
    "unpad":              edit_unpad,
    "start":              edit_start,
    "truncate":           edit_truncate,
    "split":              edit_split,
    "set floor":          edit_set_floor,
    "delete below floor": edit_delete_below_floor,
    "delete duplicates":  edit_delete_duplicates,
    "cleanup":            edit_cleanup,
    "variance floor":     edit_variance_floor,
}


class SigmasEdit(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SigmasEdit",
            display_name="Sigmas Edit",
            category="RES4LYF/sigmas",
            inputs=[
                io.Sigmas.Input("sigmas"),
                io.DynamicCombo.Input(
                    "operation",
                    tooltip="append: a value added to the end, count times.\n"
                            "concat: a second list joined to the end.\n"
                            "unpad: the last value removed.\n"
                            "start: the list from a position on.\n"
                            "truncate: the list up to a position.\n"
                            "split: the list between two positions.\n"
                            "set floor: values at or below floor become new_floor.\n"
                            "delete below floor: values below floor removed.\n"
                            "delete duplicates: values equal to the one after them removed.\n"
                            "cleanup: delete below sigmin, delete duplicates, then end with 0.\n"
                            "variance floor: steps too large for variance-locked SDE sampling made smaller.",
                    options=[
                        io.DynamicCombo.Option("append", [
                            io.Float.Input("value", default=0.0, min=-10000.0, max=10000.0, step=0.01),
                            io.Int.Input("count", default=1, min=1, max=100, step=1, tooltip="How many times the value is added."),
                            io.Sigmas.Input("additional_sigmas", optional=True, tooltip="A list added after the appended values."),
                        ]),
                        io.DynamicCombo.Option("concat", [
                            io.Sigmas.Input("sigmas_2"),
                        ]),
                        io.DynamicCombo.Option("unpad", []),
                        io.DynamicCombo.Option("start", [
                            io.Int.Input("sigmas_until", default=10, min=0, max=1000, step=1, tooltip="Number of values dropped from the front."),
                        ]),
                        io.DynamicCombo.Option("truncate", [
                            io.Int.Input("sigmas_until", default=10, min=0, max=1000, step=1, tooltip="Number of values kept from the front."),
                        ]),
                        io.DynamicCombo.Option("split", [
                            io.Int.Input("sigmas_start", default=0, min=0, max=1000, step=1, tooltip="Position of the first value kept, counted from 0."),
                            io.Int.Input("sigmas_end", default=1000, min=0, max=1000, step=1, tooltip="Position after the last value kept."),
                        ]),
                        io.DynamicCombo.Option("set floor", [
                            io.Float.Input("floor", default=0.0291675, min=-10000.0, max=10000.0, step=0.01),
                            io.Float.Input("new_floor", default=0.0291675, min=-10000.0, max=10000.0, step=0.01),
                        ]),
                        io.DynamicCombo.Option("delete below floor", [
                            io.Float.Input("floor", default=0.0291675, min=-10000.0, max=10000.0, step=0.01),
                        ]),
                        io.DynamicCombo.Option("delete duplicates", []),
                        io.DynamicCombo.Option("cleanup", [
                            io.Float.Input("sigmin", default=0.0291675, min=0.0, max=1000.0, step=0.01),
                        ]),
                        io.DynamicCombo.Option("variance floor", []),
                    ],
                ),
            ],
            outputs=[io.Sigmas.Output(display_name="sigmas")],
        )

    @classmethod
    def execute(cls, sigmas, operation):
        function = EDITS[operation["operation"]]
        result = function(sigmas, **without_selector(operation, "operation"))
        return io.NodeOutput(checked(result, "Sigmas Edit", operation["operation"]))
