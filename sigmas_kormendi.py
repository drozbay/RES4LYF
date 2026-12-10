import math

import numpy as np
import torch
from scipy import special

from comfy_api.latest import io

from .sigmas_operations import checked, fit_to_range_of, position_in_range, stretch_to_length, without_selector


def finite_or_huge(result):
    return torch.where(torch.isfinite(result), result, torch.sign(result) * 1e10)


def fit_between(result, min_value, max_value):
    if result.max() > result.min():
        return (result - result.min()) / (result.max() - result.min()) * (max_value - min_value) + min_value
    return torch.ones_like(result) * min_value


# Entries that bend a list

def reaction_diffusion(sigmas, system, iterations, dt, param_a, param_b, diffusion_a, diffusion_b, normalize_output):
    a = position_in_range(sigmas)
    b = 1.0 - a

    for _ in range(iterations):
        laplacian_a = torch.roll(a, 1) + torch.roll(a, -1) - 2 * a
        laplacian_b = torch.roll(b, 1) + torch.roll(b, -1) - 2 * b

        if system == "gray_scott":
            feed = 0.055
            kill = 0.062
            a_new = a + dt * (diffusion_a * laplacian_a - a * b**2 + feed * (1 - a))
            b_new = b + dt * (diffusion_b * laplacian_b + a * b**2 - (feed + kill) * b)
        elif system == "fitzhugh_nagumo":
            a_new = a + dt * (diffusion_a * laplacian_a + a - a**3 - b + param_a)
            b_new = b + dt * (diffusion_b * laplacian_b + param_b * (a - b))
        else:
            a_new = a + dt * (diffusion_a * laplacian_a + 1 - (param_b + 1) * a + param_a * a**2 * b)
            b_new = b + dt * (diffusion_b * laplacian_b + param_b * a - param_a * a**2 * b)
        a, b = a_new, b_new

    if normalize_output:
        return fit_to_range_of(a, sigmas)
    return a


def attractor(sigmas, attractor, iterations, dt, component, normalize_output):
    x = position_in_range(sigmas) * 2.0 - 1.0
    y = torch.roll(x, 1)
    z = torch.roll(x, 2)

    for _ in range(iterations):
        if attractor == "lorenz":
            dx = 10.0 * (y - x)
            dy = x * (28.0 - z) - y
            dz = x * y - (8.0 / 3.0) * z
        elif attractor == "rossler":
            dx = -y - z
            dy = x + 0.2 * y
            dz = 0.2 + z * (x - 5.7)
        elif attractor == "aizawa":
            dx = (z - 0.7) * x - 3.5 * y
            dy = 3.5 * x + (z - 0.7) * y
            dz = 0.6 + 0.95 * z - z**3 / 3 - (x**2 + y**2) * (1 + 0.25 * z) + 0.1 * z * x**3
        elif attractor == "chen":
            dx = 5.0 * (y - x)
            dy = (-0.38 - 5.0) * x - x * z + -0.38 * y
            dz = x * y - -10.0 * z
        else:
            dx = -0.208186 * x + torch.sin(y)
            dy = -0.208186 * y + torch.sin(z)
            dz = -0.208186 * z + torch.sin(x)
        x = x + dt * dx
        y = y + dt * dy
        z = z + dt * dz

    result = {"x": x, "y": y, "z": z}.get(component)
    if result is None:
        result = torch.sqrt(x**2 + y**2 + z**2)
    if normalize_output:
        return fit_to_range_of(result, sigmas)
    return result


def lambert_w(sigmas, scale, normalize_output):
    lowest = -1 / math.e
    x = (sigmas * scale).cpu().numpy().astype(np.float64)
    w = special.lambertw(np.maximum(x, lowest)).real
    w[x <= lowest] = -1.0
    result = torch.tensor(w, device=sigmas.device, dtype=sigmas.dtype)
    if normalize_output:
        return fit_to_range_of(result, sigmas)
    return result


def turning_points(values):
    points = [0]
    for index in range(1, len(values) - 1):
        left  = values[index] - values[points[-1]]
        right = values[index + 1] - values[index]
        if left * right < 0:
            points.append(index)
    points.append(len(values) - 1)
    return points


def persistent_homology(sigmas, threshold):
    values = sigmas.clone()
    while True:
        points = turning_points(values)
        heights = [(abs(float(values[points[index + 1]] - values[points[index]])), index) for index in range(1, len(points) - 2)]
        if not heights:
            break
        height, index = min(heights)
        if height >= threshold:
            break

        start, end = points[index - 1], points[index + 2]
        segment = values[start:end + 1]
        segment = segment.clamp(min(segment[0], segment[-1]), max(segment[0], segment[-1]))
        if segment[-1] >= segment[0]:
            segment = torch.cummax(segment, 0).values
        else:
            segment = torch.cummin(segment, 0).values
        values[start:end + 1] = segment
    return values


def zeta_eta(sigmas, function, offset, scale, normalize_output, approx_terms):
    s = sigmas * scale + offset

    if function == "riemann_zeta":
        result = torch.tensor(special.zeta(s.cpu().numpy().astype(np.float64)), device=sigmas.device, dtype=sigmas.dtype)
    elif function == "dirichlet_eta":
        result = torch.zeros_like(s)
        for term in range(1, approx_terms + 1):
            result += torch.pow(term, -s) * (1 if term % 2 == 1 else -1)
    else:
        result = torch.zeros_like(s)
        for term in range(approx_terms):
            result += 0.5 ** term / torch.pow(term + 1.0, s)

    result = finite_or_huge(result)
    if normalize_output:
        return fit_to_range_of(result, sigmas)
    return result


def gamma_beta(sigmas, function, offset, scale, parameter_a, parameter_b, normalize_output):
    x = (sigmas * scale + offset).cpu().numpy()

    with np.errstate(all="ignore"):
        if function == "gamma":
            values = np.where((x <= 0) & (x == np.floor(x)), np.inf, special.gamma(x))
        elif function == "log_gamma":
            values = np.where((x <= 0) & (x == np.floor(x)), np.inf, special.gammaln(x))
        elif function == "beta":
            values = special.beta(parameter_a, x)
        elif function == "incomplete_gamma":
            values = np.where(x < 0, 0.0, special.gammainc(parameter_a, np.maximum(x, 0)))
        else:
            values = special.betainc(parameter_a, parameter_b, np.clip(x, 0, 1))

    result = finite_or_huge(torch.tensor(values, device=sigmas.device, dtype=sigmas.dtype))
    if normalize_output:
        return fit_to_range_of(result, sigmas)
    return result


def adaptive_step(sigmas, adaptation_type, sensitivity, min_step, max_step, length):
    if len(sigmas) <= 1:
        return sigmas

    if adaptation_type == "gradient":
        measure = torch.abs(sigmas[1:] - sigmas[:-1])
    elif adaptation_type == "curvature":
        if len(sigmas) >= 3:
            bend = torch.abs(sigmas[2:] - 2 * sigmas[1:-1] + sigmas[:-2])
            measure = torch.cat([bend, bend[-1:]])
        else:
            measure = torch.zeros_like(sigmas[:-1])
    elif adaptation_type == "importance":
        measure = torch.abs(sigmas - sigmas.mean())
    else:
        bins = 20
        counts = torch.histc(sigmas, bins=bins, min=sigmas.min(), max=sigmas.max())
        counts = counts / counts.sum()
        which_bin = torch.floor(position_in_range(sigmas) * (bins - 1)).long()
        measure = counts[torch.clamp(which_bin, 0, bins - 1)]

    if adaptation_type != "density":
        if measure.max() > measure.min():
            measure = (measure - measure.min()) / (measure.max() - measure.min())
        else:
            measure = torch.ones_like(measure)
    if adaptation_type in ("importance", "density"):
        measure = measure[:-1]

    step_sizes = 1.0 / (1.0 + measure * sensitivity)
    if step_sizes.max() > step_sizes.min():
        step_sizes = (step_sizes - step_sizes.min()) / (step_sizes.max() - step_sizes.min())
        step_sizes = step_sizes * (max_step - min_step) + min_step
    else:
        step_sizes = torch.ones_like(step_sizes) * min_step

    positions = torch.cat([torch.tensor([0.0], device=step_sizes.device), torch.cumsum(step_sizes, dim=0)])
    result = positions / positions[-1] * (sigmas[-1] - sigmas[0]) + sigmas[0]
    if length > 0:
        return stretch_to_length(result, length)
    return result


# Entries that make a list

def collatz(length, start_number, min_value, max_value):
    number = start_number
    sequence = [number]
    while number != 1:
        number = number // 2 if number % 2 == 0 else 3 * number + 1
        sequence.append(number)

    from_peak = torch.tensor(sequence[sequence.index(max(sequence)):], dtype=torch.float32)
    if len(from_peak) < 2:
        from_peak = from_peak.repeat(2)
    positions = torch.linspace(0, len(from_peak) - 1, length)
    low  = positions.floor().long()
    high = torch.clamp(low + 1, max=len(from_peak) - 1)
    share = positions - low
    result = (1 - share) * from_peak[low] + share * from_peak[high]
    return fit_between(result, min_value, max_value)


def first_primes(count):
    primes = []
    candidate = 2
    while len(primes) < count:
        if all(candidate % prime for prime in primes if prime * prime <= candidate):
            primes.append(candidate)
        candidate += 1
    return primes


def gilbreath_sequence(length, levels, normalize_range, min_value, max_value):
    row = first_primes(length)
    for _ in range(1, levels):
        row = [abs(row[index] - row[index + 1]) for index in range(len(row) - 1)]
    row = row + [1] * (length - len(row))

    result = torch.tensor(row[:length], dtype=torch.float32)
    if normalize_range:
        return fit_between(result, min_value, max_value)
    return result


def look_and_say_terms(wanted_digits=None, wanted_terms=None):
    term = "1"
    terms = [term]
    while (wanted_terms is not None and len(terms) < wanted_terms) or (wanted_digits is not None and len(term) < wanted_digits):
        following = []
        index = 0
        while index < len(term):
            run = 1
            while index + run < len(term) and term[index + run] == term[index]:
                run += 1
            following.append(str(run) + term[index])
            index += run
        term = "".join(following)
        terms.append(term)
    return terms


def conway_sequence(length, sequence_type, normalize_range, min_value, max_value):
    if sequence_type == "look_and_say":
        if length > 60:
            raise ValueError("KormendiSigmas: look_and_say gives 60 values at most.")
        values = [len(term) for term in look_and_say_terms(wanted_terms=length)]
    elif sequence_type == "audioactive":
        values = [int(digit) for digit in look_and_say_terms(wanted_digits=length)[-1][:length]]
    elif sequence_type == "paperfolding":
        values = []
        for number in range(1, length + 1):
            while number % 2 == 0:
                number //= 2
            values.append(1 if number % 4 == 1 else 0)
    else:
        values = [bin(number).count("1") % 2 for number in range(length)]

    result = torch.tensor(values, dtype=torch.float32)
    if normalize_range:
        return fit_between(result, min_value, max_value)
    return result


def riemannian_flow(length, metric_type, curvature, start_value, end_value):
    t = torch.linspace(0, 1, length)
    if metric_type == "euclidean":
        progress = t
    elif metric_type == "hyperbolic":
        angle = 2 * math.asinh(math.sqrt(curvature) / 2)
        progress = torch.sinh(t * angle) / (torch.sinh((1 - t) * angle) + torch.sinh(t * angle))
    elif metric_type == "spherical":
        angle = min(2 * math.asin(min(math.sqrt(curvature) / 2, 1.0)), 0.9 * math.pi)
        progress = torch.sin(t * angle) / (torch.sin((1 - t) * angle) + torch.sin(t * angle))
    else:
        rapidity = math.sqrt(curvature)
        progress = torch.tanh(t * rapidity) / math.tanh(rapidity)
    return start_value + (end_value - start_value) * progress


BEND_A_LIST = {
    "reaction diffusion":  reaction_diffusion,
    "attractor":           attractor,
    "lambert w":           lambert_w,
    "persistent homology": persistent_homology,
    "zeta eta":            zeta_eta,
    "gamma beta":          gamma_beta,
    "adaptive step":       adaptive_step,
}

MAKE_A_LIST = {
    "collatz":            collatz,
    "gilbreath sequence": gilbreath_sequence,
    "conway sequence":    conway_sequence,
    "riemannian flow":    riemannian_flow,
}


def length_input():
    return io.Int.Input("length", default=20, min=2, max=10000, tooltip="Number of values. A connected list sets it instead.")


class KormendiSigmas(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KormendiSigmas",
            display_name="KormendiSigmas",
            category="RES4LYF/sigmas",
            description="The eccentric sigmas functions contributed by Adam Kormendi.",
            inputs=[
                io.Sigmas.Input("sigmas", optional=True, tooltip="The list to bend. For a method that makes a list, it sets the length."),
                io.DynamicCombo.Input(
                    "method",
                    tooltip="reaction diffusion: runs a reaction-diffusion system along the list.\n"
                            "attractor: moves each value along a strange attractor.\n"
                            "lambert w: the Lambert W function of each value.\n"
                            "persistent homology: removes every bump smaller than the threshold.\n"
                            "zeta eta: the zeta, eta or Lerch function of each value.\n"
                            "gamma beta: the gamma or beta function of each value.\n"
                            "adaptive step: makes steps smaller where the list changes most.\n"
                            "collatz: makes a list from a Collatz sequence, from its peak down to 1.\n"
                            "gilbreath sequence: makes a list from repeated differences of the primes.\n"
                            "conway sequence: makes a list from a look-and-say style sequence.\n"
                            "riemannian flow: makes a path from start to end in a curved space.",
                    options=[
                        io.DynamicCombo.Option("reaction diffusion", [
                            io.Combo.Input("system", options=["gray_scott", "fitzhugh_nagumo", "brusselator"], default="gray_scott"),
                            io.Int.Input("iterations", default=10, min=1, max=100),
                            io.Float.Input("dt", default=0.1, min=0.01, max=1.0, step=0.01),
                            io.Float.Input("param_a", default=0.04, min=0.01, max=0.1, step=0.001, tooltip="Not used by gray_scott."),
                            io.Float.Input("param_b", default=0.06, min=0.01, max=0.1, step=0.001, tooltip="Not used by gray_scott."),
                            io.Float.Input("diffusion_a", default=0.1, min=0.01, max=1.0, step=0.01),
                            io.Float.Input("diffusion_b", default=0.05, min=0.01, max=1.0, step=0.01),
                            io.Boolean.Input("normalize_output", default=True, tooltip="Fit the result to the range of the input."),
                        ]),
                        io.DynamicCombo.Option("attractor", [
                            io.Combo.Input("attractor", options=["lorenz", "rossler", "aizawa", "chen", "thomas"], default="lorenz"),
                            io.Int.Input("iterations", default=5, min=1, max=50),
                            io.Float.Input("dt", default=0.01, min=0.001, max=0.1, step=0.001),
                            io.Combo.Input("component", options=["x", "y", "z", "magnitude"], default="x"),
                            io.Boolean.Input("normalize_output", default=True, tooltip="Fit the result to the range of the input."),
                        ]),
                        io.DynamicCombo.Option("lambert w", [
                            io.Float.Input("scale", default=1.0, min=0.01, max=10.0, step=0.01, tooltip="Multiplies the values first. Higher bends more."),
                            io.Boolean.Input("normalize_output", default=True, tooltip="Fit the result to the range of the input."),
                        ]),
                        io.DynamicCombo.Option("persistent homology", [
                            io.Float.Input("threshold", default=0.05, min=0.0, max=10000.0, step=0.01, tooltip="Bumps lower than this are removed."),
                        ]),
                        io.DynamicCombo.Option("zeta eta", [
                            io.Combo.Input("function", options=["riemann_zeta", "dirichlet_eta", "lerch_phi"], default="riemann_zeta"),
                            io.Float.Input("offset", default=2.0, min=-10.0, max=10.0, step=0.1, tooltip="Added to the values first."),
                            io.Float.Input("scale", default=1.0, min=0.01, max=10.0, step=0.01, tooltip="Multiplies the values first."),
                            io.Boolean.Input("normalize_output", default=True, tooltip="Fit the result to the range of the input."),
                            io.Int.Input("approx_terms", default=100, min=10, max=1000, step=10, tooltip="Terms summed for dirichlet_eta and lerch_phi."),
                        ]),
                        io.DynamicCombo.Option("gamma beta", [
                            io.Combo.Input("function", options=["gamma", "beta", "incomplete_gamma", "incomplete_beta", "log_gamma"], default="incomplete_beta"),
                            io.Float.Input("offset", default=0.0, min=-10.0, max=10.0, step=0.1, tooltip="Added to the values first."),
                            io.Float.Input("scale", default=1.0, min=0.01, max=10.0, step=0.01, tooltip="Multiplies the values first."),
                            io.Float.Input("parameter_a", default=2.0, min=0.1, max=10.0, step=0.1),
                            io.Float.Input("parameter_b", default=2.0, min=0.1, max=10.0, step=0.1, tooltip="Used by incomplete_beta only."),
                            io.Boolean.Input("normalize_output", default=True, tooltip="Fit the result to the range of the input."),
                        ]),
                        io.DynamicCombo.Option("adaptive step", [
                            io.Combo.Input("adaptation_type", options=["gradient", "curvature", "importance", "density"], default="gradient"),
                            io.Float.Input("sensitivity", default=1.0, min=0.1, max=10.0, step=0.1),
                            io.Float.Input("min_step", default=0.01, min=0.0001, max=1.0, step=0.01),
                            io.Float.Input("max_step", default=1.0, min=0.01, max=10.0, step=0.01),
                            io.Int.Input("length", default=0, min=0, max=10000, tooltip="Number of values. 0 keeps the length of the input."),
                        ]),
                        io.DynamicCombo.Option("collatz", [
                            length_input(),
                            io.Int.Input("start_number", default=27, min=2, max=1000000, tooltip="The number the Collatz sequence starts from."),
                            io.Float.Input("min_value", default=0.01, min=-10000.0, max=10000.0, step=0.01),
                            io.Float.Input("max_value", default=10.0, min=-10000.0, max=10000.0, step=0.1),
                        ]),
                        io.DynamicCombo.Option("gilbreath sequence", [
                            length_input(),
                            io.Int.Input("levels", default=3, min=1, max=10, tooltip="How many times the differences are taken, counting the primes as 1."),
                            io.Boolean.Input("normalize_range", default=True, tooltip="Fit the result between min_value and max_value."),
                            io.Float.Input("min_value", default=0.01, min=-10000.0, max=10000.0, step=0.01),
                            io.Float.Input("max_value", default=10.0, min=-10000.0, max=10000.0, step=0.1),
                        ]),
                        io.DynamicCombo.Option("conway sequence", [
                            length_input(),
                            io.Combo.Input("sequence_type", options=["look_and_say", "audioactive", "paperfolding", "thue_morse"], default="look_and_say",
                                           tooltip="look_and_say: the length of each look-and-say term.\n"
                                                   "audioactive: the digits of a look-and-say term.\n"
                                                   "paperfolding: the folds of a strip of paper folded in half again and again.\n"
                                                   "thue_morse: the Thue-Morse sequence of 0 and 1."),
                            io.Boolean.Input("normalize_range", default=True, tooltip="Fit the result between min_value and max_value."),
                            io.Float.Input("min_value", default=0.01, min=-10000.0, max=10000.0, step=0.01),
                            io.Float.Input("max_value", default=10.0, min=-10000.0, max=10000.0, step=0.1),
                        ]),
                        io.DynamicCombo.Option("riemannian flow", [
                            length_input(),
                            io.Combo.Input("metric_type", options=["euclidean", "hyperbolic", "spherical", "lorentzian"], default="hyperbolic"),
                            io.Float.Input("curvature", default=1.0, min=0.1, max=10.0, step=0.1, tooltip="Higher bends the path more. Not used by euclidean."),
                            io.Float.Input("start_value", default=10.0, min=-10000.0, max=10000.0, step=0.1),
                            io.Float.Input("end_value", default=0.01, min=-10000.0, max=10000.0, step=0.01),
                        ]),
                    ],
                ),
            ],
            outputs=[io.Sigmas.Output(display_name="sigmas")],
        )

    @classmethod
    def execute(cls, method, sigmas=None):
        name = method["method"]
        settings = without_selector(method, "method")

        if name in MAKE_A_LIST:
            if sigmas is not None:
                settings["length"] = len(sigmas)
            return io.NodeOutput(checked(MAKE_A_LIST[name](**settings), "KormendiSigmas", name))

        if sigmas is None:
            raise ValueError(f"KormendiSigmas: {name} needs a list connected to sigmas.")
        return io.NodeOutput(checked(BEND_A_LIST[name](sigmas, **settings), "KormendiSigmas", name))
