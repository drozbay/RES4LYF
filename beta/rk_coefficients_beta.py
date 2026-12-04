import torch
from torch import Tensor

import copy
import math
from mpmath import mp, mpf, factorial, exp
mp.dps = 80
from typing          import Optional, Callable, Tuple, Dict, Any, Union, TYPE_CHECKING, TypeVar

from .deis_coefficients import get_deis_coeff_list
from .phi_functions import phi, Phi, calculate_gamma

from ..helper import ExtraOptions, get_extra_options_kv, extra_options_flag


from itertools import permutations, combinations
import random

from einops import rearrange, einsum
from ..res4lyf import get_display_sampler_category, RESplain

# Samplers with free parameters (c1, c2, c3)
# 1 2 3       
#   X   res_2s
#   X X res_3s
#   X   res_3s_alt
#   X   res_3s_strehmel_weiner
#   X   dpmpp_2s                  (dpmpp_sde_2s has c2=1.0)
#   X X dpmpp_3s
# X X   irk_exp_diag_2s

RK_EXPONENTIAL_PREFIXES = (
    "res", 
    "dpmpp", 
    "ddim", 
    "pec", 
    "etdrk", 
    "lawson", 
    "abnorsett",
    "irk_exp_diag",
    )

def is_exponential(rk_type:str) -> bool:
    return rk_type.startswith(RK_EXPONENTIAL_PREFIXES)

RK_SAMPLER_NAMES_BETA_FOLDERS = ["none",
                    "multistep/res_2m",
                    "multistep/res_3m",
                    
                    "multistep/dpmpp_2m",
                    "multistep/dpmpp_3m",

                    #"multistep/abnorsett_2m",  # the same two point formula as res_2m, identical result
                    "multistep/abnorsett_3m",
                    "multistep/abnorsett_4m",

                    "multistep/deis_2m",
                    "multistep/deis_3m", 
                    "multistep/deis_4m",
                    
                    #"exponential/res_2s_rkmk2e",  # the etdrk2_2s tableau, identical result
                    "exponential/res_2s", 
                    #"exponential/res_2s_stable",  # res_2s with c2 fixed at 1.0, which is the etdrk2_2s tableau, identical result
                    "exponential/res_3s",
                    "exponential/res_3s_non-monotonic",
                    #"exponential/res_3s_alt",  # the dpmpp_3s tableau with c3 fixed at 2/3, identical result
                    "exponential/res_3s_cox_matthews",
                    "exponential/res_3s_lie",
                    "exponential/res_3s_sunstar",

                    "exponential/res_3s_strehmel_weiner",
                    "exponential/res_4s_krogstad",
                    #"exponential/res_4s_krogstad_alt",  # the res_4s_krogstad tableau in its source's notation, identical result
                    "exponential/res_4s_strehmel_weiner",
                    #"exponential/res_4s_strehmel_weiner_alt",  # the res_4s_strehmel_weiner tableau in its source's notation, identical result
                    "exponential/res_4s_cox_matthews",
                    "exponential/res_4s_cfree4",
                    "exponential/res_4s_friedli",
                    "exponential/res_4s_minchev",
                    "exponential/res_4s_munthe-kaas",

                    "exponential/res_5s",
                    #"exponential/res_5s_hochbruck-ostermann",  # the res_5s tableau in its source's notation, identical result
                    "exponential/res_6s",
                    "exponential/res_8s",

                    "exponential/res_10s",
                    "exponential/res_15s",
                    #"exponential/res_16s",  # correct ExpRK6s16 tableau, but its final step combines the stage predictions with coefficients so large that the model's prediction noise swamps the output
                    
                    "exponential/etdrk2_2s",
                    "exponential/etdrk3_a_3s",
                    "exponential/etdrk3_b_3s",
                    "exponential/etdrk4_4s",
                    #"exponential/etdrk4_4s_alt",  # the etdrk4_4s tableau with its first column written out, identical result
                    
                    "exponential/dpmpp_2s",
                    "exponential/dpmpp_sde_2s",
                    "exponential/dpmpp_3s",
                    
                    #"exponential/lawson2a_2s",  # Lawson coefficients, which scale x_0 by e^(-c h) on their own; the pack's stage form cannot express that, so these leave noise behind on large steps
                    #"exponential/lawson2b_2s",  # Lawson coefficients, which scale x_0 by e^(-c h) on their own; the pack's stage form cannot express that, so these leave noise behind on large steps

                    #"exponential/lawson4_4s",  # Lawson coefficients, which scale x_0 by e^(-c h) on their own; the pack's stage form cannot express that, so these leave noise behind on large steps
                    "exponential/lawson41-gen_4s",
                    "exponential/lawson41-gen-mod_4s",

                    "exponential/ddim",
                    
                    "hybrid/pec423_2h2s",
                    "hybrid/pec433_2h3s",
                    
                    #"hybrid/abnorsett2_1h2s",  # asks the model at the end of each step and gives the answer no weight, so that call is unused; abnorsett_2m takes the same step without it
                    #"hybrid/abnorsett3_2h2s",  # asks the model at the end of each step and gives the answer no weight, so that call is unused; abnorsett_3m takes the same step without it
                    #"hybrid/abnorsett4_3h2s",  # asks the model at the end of each step and gives the answer no weight, so that call is unused; abnorsett_4m takes the same step without it
                    
                    
                    "hybrid/lawson42-gen-mod_1h4s",
                    "hybrid/lawson43-gen-mod_2h4s",
                    "hybrid/lawson44-gen-mod_3h4s",
                    
                    "linear/ralston_2s",
                    "linear/ralston_3s",
                    "linear/ralston_4s", 
                    

                    
                    "linear/midpoint_2s",
                    "linear/heun_2s", 
                    "linear/heun_3s", 
                    
                    "linear/houwen-wray_3s",
                    "linear/kutta_3s", 
                    "linear/ssprk3_3s",
                    "linear/ssprk4_4s",
                    
                    "linear/rk38_4s",
                    "linear/rk4_4s", 
                    "linear/rk5_7s",
                    "linear/rk6_7s",

                    "linear/bogacki-shampine_4s",
                    "linear/bogacki-shampine_7s",

                    "linear/dormand-prince_6s", 
                    "linear/dormand-prince_13s", 

                    "linear/tsi_7s",
                    #"verner_robust_16s",
                    #"verner_efficient_16s",

                    "linear/euler",
                    
                    "diag_implicit/irk_exp_diag_2s",
                    
                    "diag_implicit/kraaijevanger_spijker_2s",
                    "diag_implicit/qin_zhang_2s",
                    
                    "diag_implicit/pareschi_russo_2s",
                    "diag_implicit/pareschi_russo_alt_2s",
                    
                    "diag_implicit/crouzeix_2s",
                    "diag_implicit/crouzeix_3s",
                    #"diag_implicit/crouzeix_3s_alt",  # the crouzeix_3s tableau from a second reference, identical result
                    
                    "fully_implicit/gauss-legendre_2s",
                    "fully_implicit/gauss-legendre_3s", 
                    "fully_implicit/gauss-legendre_4s",
                    "fully_implicit/gauss-legendre_5s",                    
                    "fully_implicit/gauss-legendre_5s_ascending",
                    #"gauss-legendre_8s",

                    
                    "fully_implicit/radau_ia_2s",
                    "fully_implicit/radau_ia_3s",

                    "fully_implicit/radau_iia_2s",
                    "fully_implicit/radau_iia_3s",
                    #"fully_implicit/radau_iia_3s_alt",  # the radau_iia_3s tableau from a second reference, identical result
                    "fully_implicit/radau_iia_5s",
                    "fully_implicit/radau_iia_7s",
                    "fully_implicit/radau_iia_9s",
                    "fully_implicit/radau_iia_11s",
                    
                    "fully_implicit/lobatto_iiia_2s",
                    "fully_implicit/lobatto_iiia_3s", 
                    "fully_implicit/lobatto_iiia_4s",
                    "fully_implicit/lobatto_iiib_2s",
                    "fully_implicit/lobatto_iiib_3s",
                    "fully_implicit/lobatto_iiib_4s",

                    "fully_implicit/lobatto_iiic_2s",
                    "fully_implicit/lobatto_iiic_3s",
                    "fully_implicit/lobatto_iiic_4s",

                    "fully_implicit/lobatto_iiic_star_2s",
                    "fully_implicit/lobatto_iiic_star_3s",
                    #"fully_implicit/lobatto_iiid_2s",  # builds each stage a full step away from its node, which a sigma-conditioned model cannot follow
                    "fully_implicit/lobatto_iiid_3s",
                    
                    ]



# delisted because a sampler still on the list gives the identical result; a saved workflow that names one still runs
RK_SAMPLER_NAMES_DELISTED_AS_DUPLICATES = [
                    "multistep/abnorsett_2m",
                    "exponential/res_2s_rkmk2e",
                    "exponential/res_2s_stable",
                    "exponential/res_3s_alt",
                    "exponential/res_4s_krogstad_alt",
                    "exponential/res_4s_strehmel_weiner_alt",
                    "exponential/res_5s_hochbruck-ostermann",
                    "exponential/etdrk4_4s_alt",
                    "diag_implicit/crouzeix_3s_alt",
                    "fully_implicit/radau_iia_3s_alt",
                    ]

RK_SAMPLER_NAMES_BETA_NO_FOLDERS = []
for orig_sampler_name in RK_SAMPLER_NAMES_BETA_FOLDERS[1:]:
    sampler_name = orig_sampler_name.split("/")[-1] if "/" in orig_sampler_name else orig_sampler_name
    RK_SAMPLER_NAMES_BETA_NO_FOLDERS.append(sampler_name)

IRK_SAMPLER_NAMES_BETA_FOLDERS = ["none", "use_explicit"]
for orig_sampler_name in RK_SAMPLER_NAMES_BETA_FOLDERS[1:]:
    if "implicit" in orig_sampler_name and "/" in orig_sampler_name:
        IRK_SAMPLER_NAMES_BETA_FOLDERS.append(orig_sampler_name)

IRK_SAMPLER_NAMES_BETA_NO_FOLDERS = []
for orig_sampler_name in IRK_SAMPLER_NAMES_BETA_FOLDERS[1:]:
    sampler_name = orig_sampler_name.split("/")[-1] if "/" in orig_sampler_name else orig_sampler_name
    IRK_SAMPLER_NAMES_BETA_NO_FOLDERS.append(sampler_name)

RK_SAMPLER_FOLDER_MAP = {}
for orig_sampler_name in RK_SAMPLER_NAMES_BETA_FOLDERS:
    if "/" in orig_sampler_name:
        folder, sampler_name = orig_sampler_name.rsplit("/", 1)
    else:
        folder = ""
        sampler_name = orig_sampler_name
    RK_SAMPLER_FOLDER_MAP[sampler_name] = folder

IRK_SAMPLER_FOLDER_MAP = {}
for orig_sampler_name in IRK_SAMPLER_NAMES_BETA_FOLDERS:
    if "/" in orig_sampler_name:
        folder, sampler_name = orig_sampler_name.rsplit("/", 1)
    else:
        folder = ""
        sampler_name = orig_sampler_name
    IRK_SAMPLER_FOLDER_MAP[sampler_name] = folder

class DualFormatList(list):
    """list that can match items with or without category prefixes."""
    def __contains__(self, item):
        if super().__contains__(item):
            return True

        if isinstance(item, str) and "/" in item:
            base_name = item.split("/")[-1]
            return any(name.endswith(base_name) for name in self)

        return any(isinstance(opt, str) and opt.endswith("/" + item) for opt in self)

def get_sampler_name_list(nameOnly = False) -> list:
    sampler_name_list = []
    for sampler_name in RK_SAMPLER_FOLDER_MAP:
        if get_display_sampler_category() and not nameOnly:
            folder_name = RK_SAMPLER_FOLDER_MAP[sampler_name]
            full_sampler_name = f"{folder_name}/{sampler_name}"
        else:
            full_sampler_name = sampler_name
        if full_sampler_name[0] == "/":
            full_sampler_name = full_sampler_name[1:]
        sampler_name_list.append(full_sampler_name)
    return DualFormatList(sampler_name_list)

# samplers whose substeps all take the same SDE noise within a step
SAMPLERS_WITH_SHARED_SUBSTEP_NOISE = ("tsi_7s", "res_15s")


def get_default_sampler_name(nameOnly = False) -> str:
    default_sampler_name = "res_2m"
    #find the key associated with the default value
    for sampler_name in RK_SAMPLER_FOLDER_MAP:
        if sampler_name == default_sampler_name:
            if get_display_sampler_category() and not nameOnly:
                folder_name = RK_SAMPLER_FOLDER_MAP[sampler_name]
                return f"{folder_name}/{default_sampler_name}"
            else:
                return default_sampler_name
    return default_sampler_name

def get_implicit_sampler_name_list(nameOnly = False) -> list:
    implicit_sampler_name_list = []
    for sampler_name in IRK_SAMPLER_FOLDER_MAP:
        if get_display_sampler_category() and not nameOnly:
            folder_name = IRK_SAMPLER_FOLDER_MAP[sampler_name]
            full_sampler_name = f"{folder_name}/{sampler_name}"
        else:
            full_sampler_name = sampler_name
        if full_sampler_name[0] == "/":
            full_sampler_name = full_sampler_name[1:]
        implicit_sampler_name_list.append(full_sampler_name)
    return DualFormatList(implicit_sampler_name_list)

def is_delisted_duplicate_sampler_name(sampler_name_in: str) -> bool:
    name_without_folder = sampler_name_in.split("/")[-1]
    for delisted_name in RK_SAMPLER_NAMES_DELISTED_AS_DUPLICATES:
        if delisted_name.split("/")[-1] == name_without_folder:
            return True
    return False

def is_implicit_sampler_name(sampler_name_in: str) -> bool:
    if sampler_name_in in get_implicit_sampler_name_list(nameOnly=True):
        return True
    for delisted_name in RK_SAMPLER_NAMES_DELISTED_AS_DUPLICATES:
        if "implicit" in delisted_name and delisted_name.split("/")[-1] == sampler_name_in:
            return True
    return False

def check_sampler_name(sampler_name_in):
    if sampler_name_in is None:   # the name arrives over a link
        return True
    if sampler_name_in in get_sampler_name_list():
        return True
    if is_delisted_duplicate_sampler_name(sampler_name_in):
        RESplain(f"{sampler_name_in} is no longer on the sampler list and runs as saved.")
        return True
    return f"'{sampler_name_in}' is not on the sampler list"

def get_default_implicit_sampler_name(nameOnly = False) -> str:
    default_sampler_value = "explicit_diagonal"
    #find the key associated with the default value
    for sampler_name in IRK_SAMPLER_FOLDER_MAP:
        if sampler_name == default_sampler_value:
            if get_display_sampler_category() and not nameOnly:
                folder_name = IRK_SAMPLER_FOLDER_MAP[sampler_name]
                return f"{folder_name}/{default_sampler_value}"
            else:
                return default_sampler_value
    return default_sampler_value

def get_full_sampler_name(sampler_name_in: str) -> str:
    if "/" in sampler_name_in and sampler_name_in[0] != "/":
        return sampler_name_in
    for sampler_name in RK_SAMPLER_FOLDER_MAP:
        if sampler_name == sampler_name_in:
            folder_name = RK_SAMPLER_FOLDER_MAP[sampler_name]
            return f"{folder_name}/{sampler_name}"
    return sampler_name

def process_sampler_name(sampler_name_in):
    processed_name = sampler_name_in.split("/")[-1] if "/" in sampler_name_in else sampler_name_in
    full_sampler_name = get_full_sampler_name(sampler_name_in)

    if sampler_name_in.startswith("fully_implicit") or sampler_name_in.startswith("diag_implicit"):
        implicit_sampler_name = processed_name
        sampler_name = "euler"
    else:
        sampler_name = processed_name
        implicit_sampler_name = "use_explicit"

    return sampler_name, implicit_sampler_name




alpha_crouzeix = (2/(3**0.5)) * math.cos(math.pi / 18)
gamma_crouzeix = (1/(3**0.5)) * math.cos(math.pi / 18) + 1/2 # Crouzeix & Raviart 1980; A-stable; pg 100 in Solving Ordinary Differential Equations II
delta_crouzeix = 1 / (6 * (2 * gamma_crouzeix - 1)**2)       # Crouzeix & Raviart 1980; A-stable; pg 100 in Solving Ordinary Differential Equations II

rk_coeff = {
    "gauss-legendre_8s": ( # Gauss collocation on the eight Legendre nodes, order 16
        [
            [0.025307134072594065, -0.009105943305970076, 0.006280831147030474, -0.004483015613054752, 0.0030784913683267797, -0.0019176752546369523, 0.0009727576640592635, -0.0002775083271169192],
            [0.05475932176755432, 0.05559525861334362, -0.01363979623578167, 0.008149708858360551, -0.0052153520891471536, 0.003139752985463669, -0.0015649349109489424, 0.00044280230434223783],
            [0.048587535998912884, 0.12085952499717317, 0.07842666146947182, -0.01597510336187843, 0.008371732720226163, -0.00464346586210448, 0.0022257147752849, -0.0006188056952505154],
            [0.05186552097058123, 0.1061934901483484, 0.17067113427455363, 0.0906709458445905, -0.016021041321025012, 0.00724120656122227, -0.0031978143103607703, 0.0008592365842648527],
            [0.04975503156092328, 0.114388331537048, 0.14961211637772137, 0.197362933010206, 0.0906709458445905, -0.013817811335609978, 0.004997027078338829, -0.001251252825393105],
            [0.051233073840438646, 0.10896480245140233, 0.16149678880104812, 0.17297015896895482, 0.19731699505105943, 0.07842666146947182, -0.009669007770485932, 0.0020267321462752487],
            [0.05017146584084589, 0.11275545213763617, 0.15371356995347998, 0.18655724377832814, 0.17319218283082044, 0.17049311917472532, 0.05559525861334362, -0.004145053622366191],
            [0.05089177647230505, 0.11021775956262797, 0.1587709981935806, 0.17826340032085422, 0.18582490730223575, 0.15057249179191318, 0.12029646053265731, 0.025307134072594065],
        ],
        [
            [0.05061426814518813, 0.11119051722668724, 0.15685332293894363, 0.181341891689181, 0.181341891689181, 0.15685332293894363, 0.11119051722668724, 0.05061426814518813],
        ],
        [0.019855071751231884, 0.10166676129318664, 0.2372337950418355, 0.4082826787521751, 0.591717321247825, 0.7627662049581645, 0.8983332387068134, 0.9801449282487681]
    ),
    
    
    "gauss-legendre_5s": (
        # Five-stage Gauss-Legendre implicit Runge-Kutta method, order 10.
        #
        # This tableau is not copied from a source. It is derived from the definition of the
        # Gauss-Legendre family (Gauss collocation), with the assistance of Claude Fable 5.2,
        # and every number below follows from that definition:
        #
        #   1. The nodes c are the five roots of the Legendre polynomial P5 shifted to [0, 1],
        #      the same points Gaussian quadrature uses. In closed form:
        #          c = 1/2                                 (the middle node)
        #          c = 1/2 -+ sqrt(5 - 2 sqrt(10/7)) / 6   (the inner pair, 0.2308 and 0.7692)
        #          c = 1/2 -+ sqrt(5 + 2 sqrt(10/7)) / 6   (the outer pair, 0.0469 and 0.9531)
        #   2. Row i of A is the integral from 0 to c_i of the Lagrange basis polynomials through
        #      the five nodes. a_ij is the weight of the prediction at node j in the state at node i.
        #   3. b is the same integral taken from 0 to 1. In closed form:
        #          b = 64/225                      (middle node, 0.2844)
        #          b = (322 + 13 sqrt(70)) / 1800  (inner nodes, 0.2393)
        #          b = (322 - 13 sqrt(70)) / 1800  (outer nodes, 0.1185)
        #
        # The stages are listed middle node first, then the inner pair, then the outer pair.
        #
        # Checks that hold for this tableau and that can be rerun on the numbers below:
        #   - each row of A sums to its own node:  sum_j a_ij == c_i
        #   - sum b c^(k-1) == 1/k for k = 1 to 10
        # The derivation script, which recomputes the tableau at 50 digits and verifies these, is
        # ComfyUI/.claude/docs/res4lyf-gauss-legendre-5s-derivation.py. References for the definition
        # are listed at gauss-legendre_4s below.
        #
        # The A entries are written as decimals: their closed forms are nested radicals that add
        # nothing a reader can check by eye.
        [
            [0.14222222222222222, 0.26000465168064152, -0.020690316430958285, 0.1137762880042246, 0.0046871545238699412],
            [-0.0245921146196422, 0.11965716762484162, 0.010318280670683357, 0.12815100567004528, -0.002768994398769603],
            [0.30903655906408664, 0.22899605457899988, 0.11965716762484162, 0.12123243692686415, -0.0096875631419507397],
            [0.011254400818642956, -0.019570364359076037, -0.0055937936608121849, 0.059231721264047272, 0.0015881129678659985],
            [0.27319004362580149, 0.24490812891049542, 0.25888469960875927, 0.11687532956022855, 0.059231721264047272],
        ],
        [
            [64/225, (322 + 13 * 70**0.5) / 1800, (322 + 13 * 70**0.5) / 1800, (322 - 13 * 70**0.5) / 1800, (322 - 13 * 70**0.5) / 1800],
        ],
        [
            1/2,
            1/2 - (5 - 2 * (10/7)**0.5)**0.5 / 6,
            1/2 + (5 - 2 * (10/7)**0.5)**0.5 / 6,
            1/2 - (5 + 2 * (10/7)**0.5)**0.5 / 6,
            1/2 + (5 + 2 * (10/7)**0.5)**0.5 / 6,
        ]
    ),
    
    "gauss-legendre_5s_ascending": ( # the gauss-legendre_5s tableau above with the stages in ascending order
        [
            [0.059231721264047272, -0.019570364359076037, 0.011254400818642956, -0.0055937936608121849, 0.0015881129678659985],
            [0.12815100567004528, 0.11965716762484162, -0.0245921146196422, 0.010318280670683357, -0.002768994398769603],
            [0.1137762880042246, 0.26000465168064152, 0.14222222222222222, -0.020690316430958285, 0.0046871545238699412],
            [0.12123243692686415, 0.22899605457899988, 0.30903655906408664, 0.11965716762484162, -0.0096875631419507397],
            [0.11687532956022855, 0.24490812891049542, 0.27319004362580149, 0.25888469960875927, 0.059231721264047272],
        ],
        [
            [(322 - 13 * 70**0.5) / 1800, (322 + 13 * 70**0.5) / 1800, 64/225, (322 + 13 * 70**0.5) / 1800, (322 - 13 * 70**0.5) / 1800],
        ],
        [
            1/2 - (5 + 2 * (10/7)**0.5)**0.5 / 6,
            1/2 - (5 - 2 * (10/7)**0.5)**0.5 / 6,
            1/2,
            1/2 + (5 - 2 * (10/7)**0.5)**0.5 / 6,
            1/2 + (5 + 2 * (10/7)**0.5)**0.5 / 6,
        ]
    ),
    "gauss-legendre_4s": (
        # Four-stage Gauss-Legendre implicit Runge-Kutta method, order 8.
        #
        # This tableau is not copied from a source. It is derived from the definition of the
        # Gauss-Legendre family (Gauss collocation), with the assistance of Claude Fable 5.1,
        # and every number below follows from that definition:
        #
        #   1. The nodes c are the four roots of the Legendre polynomial P4 shifted to [0, 1],
        #      the same points Gaussian quadrature uses. In closed form:
        #          c = 1/2 -+ sqrt(525 + 70 sqrt(30)) / 70   (the outer pair, 0.0694 and 0.9306)
        #          c = 1/2 -+ sqrt(525 - 70 sqrt(30)) / 70   (the inner pair, 0.3300 and 0.6700)
        #   2. Row i of A is the integral from 0 to c_i of the Lagrange basis polynomials through
        #      the four nodes. a_ij is the weight of the prediction at node j in the state at node i.
        #   3. b is the same integral taken from 0 to 1. In closed form:
        #          b = (18 -+ sqrt(30)) / 72   (outer nodes 0.1739, inner nodes 0.3261)
        #
        # Checks that hold for this tableau and for every valid tableau in this family, and that
        # can be rerun on the numbers below with a few lines of arithmetic:
        #   - each row of A sums to its own node:  sum_j a_ij == c_i
        #   - sum b == 1, sum b c == 1/2, sum b c^2 == 1/3, sum b c^3 == 1/4
        # The derivation script, which recomputes the tableau from the Legendre roots and verifies
        # these to machine precision, is ComfyUI/.claude/docs/res4lyf-gauss-legendre-4s-derivation.py.
        #
        # References for the definition: Butcher, "Implicit Runge-Kutta processes", Mathematics of
        # Computation 18 (1964); Hairer, Norsett and Wanner, "Solving Ordinary Differential Equations I",
        # section II.7 (collocation methods); Butcher, "Numerical Methods for Ordinary Differential
        # Equations", the Gauss methods.
        #
        # The A entries are written as decimals: their closed forms are nested radicals in sqrt(30)
        # that add nothing a reader can check by eye.
        [
            [0.08696371128436325, -0.026604180084998704, 0.012627462689404682, -0.003555149685795665],
            [0.18811811749986787, 0.16303628871563677, -0.027880428602471023, 0.006735500594538165],
            [0.16719192197418847, 0.35395300603374424, 0.16303628871563627, -0.014190694931141064],
            [0.1774825722545219, 0.31344511474186915, 0.3526767575162717, 0.08696371128436386],
        ],
        [
            [(18 - 30**0.5) / 72, (18 + 30**0.5) / 72, (18 + 30**0.5) / 72, (18 - 30**0.5) / 72],
        ],
        [
            1/2 - (525 + 70 * 30**0.5)**0.5 / 70,
            1/2 - (525 - 70 * 30**0.5)**0.5 / 70,
            1/2 + (525 - 70 * 30**0.5)**0.5 / 70,
            1/2 + (525 + 70 * 30**0.5)**0.5 / 70,
        ]
    ),
    "gauss-legendre_3s": ( # Kunzmann-Butcher, IRK, order 6 https://www.math.umd.edu/~mariakc/SymplecticMethods.pdf
        [
            [5/36, 2/9 - 15**0.5 / 15, 5/36 - 15**0.5 / 30],
            [5/36 + 15**0.5 / 24, 2/9, 5/36 - 15**0.5 / 24],
            [5/36 + 15**0.5 / 30, 2/9 + 15**0.5 / 15, 5/36],
        ],
        [
            [5/18, 4/9, 5/18]
        ],
        [1/2 - 15**0.5 / 10, 1/2, 1/2 + 15**0.5 / 10]   # 0.11270166537925831148207346002176004
    ),
    "gauss-legendre_2s": ( # Hammer-Hollingsworth, IRK, order 4 https://www.math.umd.edu/~mariakc/SymplecticMethods.pdf
        [
            [1/4, 1/4 - 3**0.5 / 6],
            [1/4 + 3**0.5 / 6, 1/4],
        ],
        [
            [1/2, 1/2],
        ],
        [1/2 - 3**0.5 / 6, 1/2 + 3**0.5 / 6] # 0.21132486540518711774542560974902127    # 1/2 - (1/2)*(1/3**0.5)       1/2 + (1/2)*(1/3**0.5)
    ),

    "radau_iia_4s": ( # Radau IIA collocation on the four right Radau nodes, order 7
        [
            [0.11299947932315618, -0.04030922072352221, 0.025802377420336392, -0.009904676507266424],
            [0.23438399574740026, 0.2068925739353589, -0.04785712804854072, 0.016047422806516273],
            [0.21668178462325033, 0.4061232638673733, 0.18903651817005634, -0.02418210489983294],
            [0.22046221117676837, 0.3881934688431719, 0.32884431998005975, 0.0625],
        ],
        [
            [0.22046221117676837, 0.3881934688431719, 0.32884431998005975, 0.0625],
        ],
        [0.08858795951270394, 0.4094668644407347, 0.787659461760847, 1.0]
    ),
    
    "radau_iia_11s": ( # https://github.com/ryanelandt/Radau.jl
        [    
            [0.015280520789530369, -0.0057824996781311875, 0.00438010324638053, -0.0036210375473319026, 0.003092977042211754, -0.0026728314041491816, 0.0023050911672361017, -0.001955651803123845, 0.001593873849612843, -0.0011728625554916522, 0.00046993032567176855],
            [0.03288397668119629, 0.03451351173940448, -0.009285420023734383, 0.00641324617083941, -0.005095455838865143, 0.0042460913690415955, -0.0035876743372353984, 0.003006834900018004, -0.0024326697483255453, 0.0017827773828584467, -0.0007131464180496306],
            [0.029332502147155125, 0.0741624250777296, 0.0511486756872502, -0.012005023334430185, 0.00777794727524923, -0.005944695307870806, 0.004802655736401176, -0.003923600687657003, 0.003127328539609814, -0.0022731432208609507, 0.0009063777304940358],
            [0.03111455337650569, 0.06578995121943092, 0.10929962691877611, 0.06381051663919307, -0.013853591907177828, 0.008557435524870741, -0.0063076358492939275, 0.004913357548166058, -0.0038139969541068734, 0.0027334306074068546, -0.0010839711153145738],
            [0.03005269275666326, 0.07011284530154153, 0.09714692306747527, 0.1353916024839275, 0.07147107644479529, -0.014710238851905252, 0.008733191499420551, -0.00619941303527863, 0.004591640852897801, -0.003213330884490774, 0.001262857250740274],
            [0.030728073929609766, 0.06751925856657341, 0.10334060375222286, 0.12083525997663601, 0.1503267876654705, 0.07350931976920085, -0.014512880052768446, 0.008296645645701008, -0.0056128275038367864, 0.003766229774466616, -0.001457705807615146],
            [0.030292022376401242, 0.06914472100762357, 0.09972096441656238, 0.12801064060853223, 0.13493180383303127, 0.15289670039157693, 0.06975993047996924, -0.013274545709987746, 0.007258767272883859, -0.0044843888202694155, 0.0016878458203415244],
            [0.03056654381836576, 0.06813851028407998, 0.10188107030389015, 0.12403361149690655, 0.14211431622263265, 0.13829395377418516, 0.14289135336320447, 0.06052636121446275, -0.011077739682117822, 0.005598667203856668, -0.0019877269625674446],
            [0.030406629901865028, 0.06871880785022819, 0.10066095698900927, 0.12619527453091425, 0.13848875677027936, 0.14450773783254642, 0.13065188915037962, 0.1211140113707743, 0.046555483263607714, -0.008026200095719123, 0.002437640226261747],
            [0.030484119381553945, 0.06843924691254653, 0.10124184869598654, 0.1251873187759311, 0.14011843430039864, 0.14190386755377057, 0.13500342651951197, 0.11262869537051934, 0.08930604389562254, 0.028969664972192485, -0.0033116985395201413],
            [0.03046254890606557, 0.06851684106660112, 0.10108155427001221, 0.1254626888485642, 0.13968066655169153, 0.14258278197050367, 0.1339335430948421, 0.11443306192448831, 0.08565880960332992, 0.04992304095398403, 0.008264462809917356],
        ],
        [
            [0.03046254890606557, 0.06851684106660112, 0.10108155427001221, 0.1254626888485642, 0.13968066655169153, 0.14258278197050367, 0.1339335430948421, 0.11443306192448831, 0.08565880960332992, 0.04992304095398403, 0.008264462809917356],
        ],
        [0.011917613432415597, 0.061732071877148124, 0.14711144964307024, 0.26115967600845624, 0.39463984688578685, 0.5367387657156606, 0.6759444616766651, 0.8009789210368988, 0.9017109877901468, 0.9699709678385136, 1.0]
    ),
    
    "radau_iia_9s": ( # https://github.com/ryanelandt/Radau.jl
        [    
            [0.022788378793458776, -0.008589639752938945, 0.0064510291769951465, -0.00525752869975012, 0.004388833809361376, -0.0036512155536904674, 0.0029404882137526148, -0.002149274163882554, 0.0008588433240576261],
            [0.04890795244749932, 0.05070205048082808, -0.013523807196021316, 0.009209373774305071, -0.0071557133175369604, 0.005747246699432309, -0.004542582976394536, 0.003288161681791406, -0.0013090736941094112],
            [0.04374276009157137, 0.10830189290274023, 0.07291956593742897, -0.016879877210016055, 0.010704551844802781, -0.007901946479238777, 0.005991406942179993, -0.0042480244399873135, 0.0016781498061495626],
            [0.04624923745394712, 0.09656073072680009, 0.1542987697900386, 0.0867193693031384, -0.018451639643617873, 0.011036658729835513, -0.007673280940281649, 0.005228224999889903, -0.00203590583647778],
            [0.044834436586910234, 0.10230684968594175, 0.13821763419236816, 0.18126393468214014, 0.09043360059943564, -0.018085063366782478, 0.010193387903855565, -0.006405265418866323, 0.0024271699384239612],
            [0.045658755719323395, 0.09914547048938806, 0.14574704049699233, 0.16364828123387398, 0.18594458734451902, 0.08361326023153276, -0.015809936146309538, 0.00813825269404473, -0.002910469207795258],
            [0.045200600187797244, 0.10085370671832047, 0.1419422367945749, 0.17118947183876332, 0.1697833861700019, 0.16776829117327952, 0.06707903432249304, -0.011792230536025322, 0.0036092462886493657],
            [0.045416516657427734, 0.10006040244594375, 0.143652840987038, 0.16801908098069296, 0.17556076841841367, 0.15588627045003361, 0.12889391351650395, 0.04281082602522101, -0.004934574771244536],
            [0.04535725246164146, 0.10027664901227598, 0.1431933481786156, 0.16884698348796479, 0.1741365013864833, 0.158421887835219, 0.12359468910229653, 0.0738270095231577, 0.012345679012345678],
        ],
        [
            [0.04535725246164146, 0.10027664901227598, 0.1431933481786156, 0.16884698348796479, 0.1741365013864833, 0.158421887835219, 0.12359468910229653, 0.0738270095231577, 0.012345679012345678],
        ],
        [0.01777991514736345, 0.09132360789979396, 0.21430847939563075, 0.37193216458327233, 0.5451866848034267, 0.7131752428555694, 0.8556337429578544, 0.9553660447100302, 1.0]
    ),
    
    "radau_iia_7s": ( # https://github.com/ryanelandt/Radau.jl
        [    
            [0.03754626499392133, -0.0140393345564604, 0.0103527896007423, -0.008158322540275011, 0.006388413879534685, -0.004602326779148656, 0.0018289425614706437],
            [0.08014759651561897, 0.08106206398589154, -0.021237992120711036, 0.014000291238817119, -0.010234185730090163, 0.0071534651513645905, -0.0028126393724067235],
            [0.0720638469418819, 0.17106835498388662, 0.10961456404007211, -0.024619871728984055, 0.014760377043950817, -0.009575259396791401, 0.0036726783971383057],
            [0.07570512581982441, 0.15409015514217114, 0.2271077366732024, 0.11747818703702478, -0.023810827153044174, 0.012709985533661206, -0.004608844281289633],
            [0.07391234216319184, 0.16135560761594242, 0.2068672415521042, 0.23700711534269422, 0.10308679353381345, -0.018854139152580447, 0.0058589009748887914],
            [0.07470556205979623, 0.1583072238724687, 0.21415342326720002, 0.21987784703186003, 0.19875212168063527, 0.06926550160550914, -0.00811600819772829],
            [0.07449423555601031, 0.15910211573365074, 0.21235188950297781, 0.22355491450728324, 0.19047493682211558, 0.1196137446126562, 0.02040816326530612],
        ],
        [
            [0.07449423555601031, 0.15910211573365074, 0.21235188950297781, 0.22355491450728324, 0.19047493682211558, 0.1196137446126562, 0.02040816326530612],
        ],
        [0.029316427159784893, 0.1480785996684843, 0.3369846902811543, 0.5586715187715501, 0.7692338620300545, 0.9269456713197411, 1.0]
    ),
    
    "radau_iia_5s": ( # https://github.com/ryanelandt/Radau.jl
        [    
            [0.07299886431790333, -0.02673533110794557, 0.018676929763984353, -0.01287910609330644, 0.005042839233882015],
            [0.15377523147918246, 0.14621486784749352, -0.03644456890512809, 0.02123306311930472, -0.007935579902728777],
            [0.14006304568480987, 0.29896712949128346, 0.16758507013524895, -0.03396910168661774, 0.010944288744192253],
            [0.14489430810953477, 0.2765000687601592, 0.32579792291042103, 0.12875675325490976, -0.015708917378805327],
            [0.14371356079122594, 0.28135601514946207, 0.31182652297574126, 0.22310390108357075, 0.04],
        ],
        [
            [0.14371356079122594, 0.28135601514946207, 0.31182652297574126, 0.22310390108357075, 0.04],
        ],
        [0.05710419611451768, 0.2768430136381238, 0.5835904323689168, 0.8602401356562195, 1.0]
    ),
    "radau_iia_3s": ( 
        [    
            [11/45 - 7*6**0.5 / 360, 37/225 - 169*6**0.5 / 1800, -2/225 + 6**0.5 / 75],
            [37/225 + 169*6**0.5 / 1800, 11/45 + 7*6**0.5 / 360, -2/225 - 6**0.5 / 75],
            [4/9 - 6**0.5 / 36, 4/9 + 6**0.5 / 36, 1/9],
        ],
        [
            [4/9 - 6**0.5 / 36, 4/9 + 6**0.5 / 36, 1/9],
        ],
        [2/5 - 6**0.5 / 10, 2/5 + 6**0.5 / 10, 1.]
    ),
    "radau_iia_3s_alt": ( # https://www.unige.ch/~hairer/preprints/coimbra.pdf (page 7) Ehle [Eh69] and Axelsson [Ax69]
        [    
            [(88 - 7*6**0.5) / 360, (296 - 169*6**0.5) / 1800, (-2 + 3 * 6**0.5) / 225],
            [(296 + 169*6**0.5) / 1800, (88 + 7*6**0.5) / 360, (-2 - 3*6**0.5) / 225],
            [(16 - 6**0.5) / 36, (16 + 6**0.5) / 36, 1/9],
        ],
        [
            [
            (16 - 6**0.5) / 36, 
            (16 + 6**0.5) / 36, 
            1/9],
        ],
        [
        (4 - 6**0.5) / 10, 
        (4 + 6**0.5) / 10, 
        1.]
    ),
    "radau_iia_2s": (
        [    
            [5/12, -1/12],
            [3/4, 1/4],
        ],
        [
            [3/4, 1/4],
        ],
        [1/3, 1]
    ),
    "radau_ia_3s": (
        [    
            [1/9, (-1-6**0.5)/18, (-1+6**0.5)/18],
            [1/9, 11/45 + 7*6**0.5/360, 11/45-43*6**0.5/360],
            [1/9, 11/45 + 43*6**0.5/360, 11/45 - 7*6**0.5/360],
        ],
        [
            [1/9, 4/9 + 6**0.5/36, 4/9 - 6**0.5/36],
        ],
        [0, 3/5-6**0.5/10, 3/5+6**0.5/10]
    ),
    "radau_ia_2s": (
        [    
            [1/4, -1/4],
            [1/4, 5/12],
        ],
        [
            [1/4, 3/4],
        ],
        [0, 2/3]
    ),
    "lobatto_iiia_4s": ( #6th order
        [    
            [0, 0, 0, 0],
            [(11+5**0.5)/120,   (25-5**0.5)/120, (25-13*5**0.5)/120, (-1+5**0.5)/120],
            [(11-5**0.5)/120,   (25+13*5**0.5)/120, (25+5**0.5)/120, (-1-5**0.5)/120],
            [1/12, 5/12, 5/12, 1/12],
        ],
        [
            [1/12, 5/12, 5/12, 1/12],
        ],
        [0, (5-5**0.5)/10, (5+5**0.5)/10, 1]
    ),
    "lobatto_iiib_4s": ( #6th order
        [    
            [1/12, (-1-5**0.5)/24, (-1+5**0.5)/24, 0],
            [1/12,   (25+5**0.5)/120, (25-13*5**0.5)/120, 0],
            [1/12,   (25+13*5**0.5)/120, (25-5**0.5)/120, 0],
            [1/12, (11-5**0.5)/24, (11+5**0.5)/24, 0],
        ],
        [
            [1/12, 5/12, 5/12, 1/12],
        ],
        [0, (5-5**0.5)/10, (5+5**0.5)/10, 1]
    ),
    "lobatto_iiic_4s": ( #6th order
        [    
            [1/12, (-5**0.5)/12, (5**0.5)/12, -1/12],
            [1/12,   1/4, (10-7*5**0.5)/60, (5**0.5)/60],
            [1/12,   (10+7*5**0.5)/60, 1/4, (-5**0.5)/60],
            [1/12, 5/12, 5/12, 1/12],
        ],
        [
            [1/12, 5/12, 5/12, 1/12],
        ],
        [0, (5-5**0.5)/10, (5+5**0.5)/10, 1]
    ),
    "lobatto_iiia_3s": (
        [    
            [0, 0, 0],
            [5/24, 1/3, -1/24],
            [1/6, 2/3, 1/6],
        ],
        [
            [1/6, 2/3, 1/6],
        ],
        [0, 1/2, 1]
    ),
    "lobatto_iiia_2s": (
        [    
            [0, 0],
            [1/2, 1/2],
        ],
        [
            [1/2, 1/2],
        ],
        [0, 1]
    ),
    
    
    
    "lobatto_iiib_3s": (
        [    
            [1/6, -1/6, 0],
            [1/6, 1/3, 0],
            [1/6, 5/6, 0],
        ],
        [
            [1/6, 2/3, 1/6],
        ],
        [0, 1/2, 1]
    ),
    "lobatto_iiib_2s": (
        [    
            [1/2, 0],
            [1/2, 0],
        ],
        [
            [1/2, 1/2],
        ],
        [0, 1]
    ),

    "lobatto_iiic_3s": (
        [    
            [1/6, -1/3, 1/6],
            [1/6, 5/12, -1/12],
            [1/6, 2/3, 1/6],
        ],
        [
            [1/6, 2/3, 1/6],
        ],
        [0, 1/2, 1]
    ),
    "lobatto_iiic_2s": (
        [    
            [1/2, -1/2],
            [1/2, 1/2],
        ],
        [
            [1/2, 1/2],
        ],
        [0, 1]
    ),
    

    "lobatto_iiic_star_3s": (
        [    
            [0, 0, 0],
            [1/4, 1/4, 0],
            [0, 1, 0],
        ],
        [
            [1/6, 2/3, 1/6],
        ],
        [0, 1/2, 1]
    ),
    "lobatto_iiic_star_2s": (
        [    
            [0, 0],
            [1, 0],
        ],
        [
            [1/2, 1/2],
        ],
        [0, 1]
    ),
    
    "lobatto_iiid_3s": (
        [    
            [1/6, 0, -1/6],
            [1/12, 5/12, 0],
            [1/2, 1/3, 1/6],
        ],
        [
            [1/6, 2/3, 1/6],
        ],
        [0, 1/2, 1]
    ),
    "lobatto_iiid_2s": (
        [    
            [1/2, 1/2],
            [-1/2, 1/2],
        ],
        [
            [1/2, 1/2],
        ],
        [0, 1]
    ),

    "kraaijevanger_spijker_2s": ( #overshoots step
        [    
            [1/2, 0],
            [-1/2, 2],
        ],
        [
            [-1/2, 3/2],
        ],
        [1/2, 3/2]
    ),
    
    "qin_zhang_2s": (
        [    
            [1/4, 0],
            [1/2, 1/4],
        ],
        [
            [1/2, 1/2],
        ],
        [1/4, 3/4]
    ),

    "pareschi_russo_2s": (
        [    
            [(1-2**0.5/2), 0],
            [1-2*(1-2**0.5/2), (1-2**0.5/2)],
        ],
        [
            [1/2, 1/2],
        ],
        [(1-2**0.5/2), 1-(1-2**0.5/2)]
    ),

    "pareschi_russo_alt_2s": (
        [    
            [(1-2**0.5/2), 0],
            [1-(1-2**0.5/2), (1-2**0.5/2)],
        ],
        [
            [1-(1-2**0.5/2), (1-2**0.5/2)],
        ],
        [(1-2**0.5/2), 1]
    ),

    "crouzeix_3s_alt": ( # Crouzeix & Raviart 1980; A-stable; pg 100 in Solving Ordinary Differential Equations II
        [
            [gamma_crouzeix, 0, 0],
            [1/2 - gamma_crouzeix, gamma_crouzeix, 0],
            [2*gamma_crouzeix, 1-4*gamma_crouzeix, gamma_crouzeix],
        ],
        [
            [delta_crouzeix, 1-2*delta_crouzeix, delta_crouzeix],
        ],
        [gamma_crouzeix,   1/2,   1-gamma_crouzeix],
    ),
    
    "crouzeix_3s": (
        [
            [(1+alpha_crouzeix)/2, 0, 0],
            [-alpha_crouzeix/2, (1+alpha_crouzeix)/2, 0],
            [1+alpha_crouzeix, -(1+2*alpha_crouzeix), (1+alpha_crouzeix)/2],
        ],
        [
            [1/(6*alpha_crouzeix**2), 1-(1/(3*alpha_crouzeix**2)), 1/(6*alpha_crouzeix**2)],
        ],
        [(1+alpha_crouzeix)/2,   1/2,   (1-alpha_crouzeix)/2],
    ),
    
    "crouzeix_2s": (
        [
            [1/2 + 3**0.5 / 6, 0],
            [-(3**0.5 / 3), 1/2 + 3**0.5 / 6]
        ],
        [
            [1/2, 1/2],
        ],
        [1/2 + 3**0.5 / 6, 1/2 - 3**0.5 / 6],
    ),
    "verner_efficient_16s": ( # Verner's most efficient 9(8) pair, RKV98.IIa.Efficient.000000349.081209, the order 9 weights
        [
            [],
            [0.03462],
            [-0.038933543885728734, 0.13595789452450918],
            [0.03638413148954267, 0.0, 0.109152394468628],
            [2.02576391439397, 0.0, -7.638023836496292, 6.173259922102322],
            [0.05112275589406061, 0.0, 0.0, 0.17708237945550215, 0.0008027762409222502],
            [0.13160063579752163, 0.0, 0.0, -0.29572762526696367, 0.08781378035642952, 0.6213052975225275],
            [0.07166666666666667, 0.0, 0.0, 0.0, 0.0, 0.33055335789153195, 0.24277997544180138],
            [0.071806640625, 0.0, 0.0, 0.0, 0.0, 0.3294380283228177, 0.11651900292718229, -0.034013671875],
            [0.04836757646340647, 0.0, 0.0, 0.0, 0.0, 0.03928989925676164, 0.10547409458903446, -0.021438652846483126, -0.10412291746271944],
            [-0.026645614872014785, 0.0, 0.0, 0.0, 0.0, 0.03333333333333333, -0.1631072244872467, 0.033960816841277615, 0.1572319413814626, 0.21522674780318796],
            [0.036890092487086225, 0.0, 0.0, 0.0, 0.0, -0.1465181576725543, 0.22425777681720244, 0.022944057170660725, -0.003585005290572876, 0.08669223316444385, 0.43838406519683376],
            [-0.48660122151133406, 0.0, 0.0, 0.0, 0.0, -6.304602650282853, -0.2812456182894726, -2.6790192362198493, 0.5188156639241576, 1.3653531876033418, 5.8850910885039465, 2.8028087862720628],
            [0.41853674577534716, 0.0, 0.0, 0.0, 0.0, 6.724547581906459, -0.4254442801646118, 3.3432791530012658, 0.6170816631175378, -0.9299661239399328, -6.099948804751011, -3.002206187889399, 0.2553202529443446],
            [-0.7793740861228846, 0.0, 0.0, 0.0, 0.0, -13.937342538107776, 1.2520488533793572, -14.69150040801687, -0.4947050585331417, 2.2429749091462368, 13.367893803828643, 14.396650486650687, -0.79758133317768, 0.4409353709534278],
            [2.0580513374668863, 0.0, 0.0, 0.0, 0.0, 22.357937727968032, 0.9094981099755634, 35.89110098240264, -3.4425150276244536, -4.8654813580363685, -18.909803813543427, -34.26354448030452, 1.2647565216956427, 0.0, 0.0],
        ],
        [
            [0.014611976858423152, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.3915211862331339, 0.23109325002895065, 0.12747667699928525, 0.2246434176204158, 0.5684352689748513, 0.058258715572158275, 0.13643174034822156, 0.030570139830827976, 0.0],
        ],
        [0.0, 0.03462, 0.09702435063878044, 0.14553652595817068, 0.561, 0.229007911590485, 0.544992088409515, 0.645, 0.48375, 0.06757, 0.25, 0.6590650618730999, 0.8206, 0.9012, 1.0, 1.0]
    ),
    "verner_robust_16s": (
        [
            [],
            [0.04],
            [-0.01988527319182291, 0.11637263332969652],
            [0.0361827600517026, 0, 0.10854828015510781],
            [2.272114264290177, 0, -8.526886447976398, 6.830772183686221],
            [0.050943855353893744, 0, 0, 0.1755865049809071, 0.0007022961270757468],
            [0.1424783668683285, 0, 0, -0.3541799434668684, 0.07595315450295101, 0.6765157656337123],
            [0.07111111111111111, 0, 0, 0, 0, 0.3279909287605898, 0.24089796012829906],
            [0.07125, 0, 0, 0, 0, 0.32688424515752457, 0.11561575484247544, -0.03375],
            [0.0482267732246581, 0, 0, 0, 0, 0.039485599804954, 0.10588511619346581, -0.021520063204743093, -0.10453742601833482],
            [-0.026091134357549235, 0, 0, 0, 0, 0.03333333333333333, -0.1652504006638105, 0.03434664118368617, 0.1595758283215209, 0.21408573218281934],
            [-0.03628423396255658, 0, 0, 0, 0, -1.0961675974272087, 0.1826035504321331, 0.07082254444170683, -0.02313647018482431, 0.2711204726320933, 1.3081337494229808],
            [-0.5074635056416975, 0, 0, 0, 0, -6.631342198657237, -0.2527480100908801, -0.49526123800360955, 0.2932525545253887, 1.440108693768281, 6.237934498647056, 0.7270192054526988],
            [0.6130118256955932, 0, 0, 0, 0, 9.088803891640463, -0.40737881562934486, 1.7907333894903747, 0.714927166761755, -1.4385808578417227, -8.26332931206474, -1.537570570808865, 0.34538328275648716],
            [-1.2116979103438739, 0, 0, 0, 0, -19.055818715595954, 1.263060675389875, -6.913916969178458, -0.6764622665094981, 3.367860445026608, 18.00675164312591, 6.83882892679428, -1.0315164519219504, 0.4129106232130623],
            [2.1573890074940536, 0, 0, 0, 0, 23.807122198095804, 0.8862779249216555, 13.139130397598764, -2.604415709287715, -5.193859949783872, -20.412340711541507, -12.300856252505723, 1.5215530950085394],
        ],
        [
            [0.014588852784055396, 0, 0, 0, 0, 0, 0, 0.0020241978878893325, 0.21780470845697167,
            0.12748953408543898, 0.2244617745463132, 0.1787254491259903, 0.07594344758096556,
            0.12948458791975614, 0.029477447612619417, 0],
        ],
        [
            0, 0.04, 0.09648736013787361, 0.1447310402068104, 0.576, 0.2272326564618766,
            0.5407673435381234, 0.64, 0.48, 0.06754, 0.25, 0.6770920153543243, 0.8115,
            0.906, 1, 1
        ],
    ),

    "dormand-prince_13s": ( #non-monotonic
        [
            [],
            [1/18],
            [1/48, 1/16],
            [1/32, 0, 3/32],
            [5/16, 0, -75/64, 75/64],
            [3/80, 0, 0, 3/16, 3/20],
            [29443841/614563906, 0, 0, 77736538/692538347, -28693883/1125000000, 23124283/1800000000],
            [16016141/946692911, 0, 0, 61564180/158732637, 22789713/633445777, 545815736/2771057229, -180193667/1043307555],
            [39632708/573591083, 0, 0, -433636366/683701615, -421739975/2616292301, 100302831/723423059, 790204164/839813087, 800635310/3783071287],
            [246121993/1340847787, 0, 0, -37695042795/15268766246, -309121744/1061227803, -12992083/490766935, 6005943493/2108947869, 393006217/1396673457, 123872331/1001029789],
            [-1028468189/846180014, 0, 0, 8478235783/508512852, 1311729495/1432422823, -10304129995/1701304382, -48777925059/3047939560, 15336726248/1032824649, -45442868181/3398467696, 3065993473/597172653],
            [185892177/718116043, 0, 0, -3185094517/667107341, -477755414/1098053517, -703635378/230739211, 5731566787/1027545527, 5232866602/850066563, -4093664535/808688257, 3962137247/1805957418, 65686358/487910083],
            [403863854/491063109, 0, 0, -5068492393/434740067, -411421997/543043805, 652783627/914296604, 11173962825/925320556, -13158990841/6184727034, 3936647629/1978049680, -160528059/685178525, 248638103/1413531060],
        ],
        [
            [14005451/335480064, 0, 0, 0, 0, -59238493/1068277825, 181606767/758867731, 561292985/797845732, -1041891430/1371343529, 760417239/1151165299, 118820643/751138087, -528747749/2220607170, 1/4],
        ],
        [0, 1/18, 1/12, 1/8, 5/16, 3/8, 59/400, 93/200, 5490023248 / 9719169821, 13/20, 1201146811 / 1299019798, 1, 1],
    ),
    "dormand-prince_6s": (
        [
            [],
            [1/5],
            [3/40, 9/40],
            [44/45, -56/15, 32/9],
            [19372/6561, -25360/2187, 64448/6561, -212/729],
            [9017/3168, -355/33, 46732/5247, 49/176, -5103/18656],
        ],
        [
            [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84],
        ],
        [0, 1/5, 3/10, 4/5, 8/9, 1],
    ),
    "bogacki-shampine_7s": ( #5th order
        [
            [],
            [1/6],
            [2/27, 4/27],
            [183/1372, -162/343, 1053/1372],
            [68/297, -4/11, 42/143, 1960/3861],
            [597/22528, 81/352, 63099/585728, 58653/366080, 4617/20480],
            [174197/959244, -30942/79937, 8152137/19744439, 666106/1039181, -29421/29068, 482048/414219],
        ],
        [
            [587/8064, 0, 4440339/15491840, 24353/124800, 387/44800, 2152/5985, 7267/94080],
        ],
        [0, 1/6, 2/9, 3/7, 2/3, 3/4, 1] 
    ),
    "bogacki-shampine_4s": ( #5th order
        [
            [],
            [1/2],
            [0, 3/4],
            [2/9, 1/3, 4/9],
        ],
        [
            [2/9, 1/3, 4/9, 0],
        ],
        [0, 1/2, 3/4, 1] 
    ),
    "tsi_7s": ( #5th order 
        [
            [],
            [0.161],
            [-0.008480655492356989, 0.335480655492357],
            [2.8971530571054935, -6.359448489975075, 4.3622954328695815],
            [5.325864828439257, -11.748883564062828, 7.4955393428898365, -0.09249506636175525],
            [5.86145544294642, -12.92096931784711, 8.159367898576159, -0.071584973281401, -0.02826905039406838],
            [0.09646076681806523, 0.01, 0.4798896504144996, 1.379008574103742, -3.290069515436081, 2.324710524099774],
        ],
        [
            [0.09646076681806523, 0.01, 0.4798896504144996, 1.379008574103742, -3.290069515436081, 2.324710524099774, 0.0],
        ],
        [0.0, 0.161, 0.327, 0.9, 0.9800255409045097, 1.0, 1.0],
    ),
    "rk6_7s": ( #non-monotonic #5th order
        [
            [],
            [1/3],
            [0, 2/3],
            [1/12, 1/3, -1/12],
            [-1/16, 9/8, -3/16, -3/8],
            [0, 9/8, -3/8, -3/4, 1/2],
            [9/44, -9/11, 63/44, 18/11, 0, -16/11],
        ],
        [
            [11/120, 0, 27/40, 27/40, -4/15, -4/15, 11/120],
        ],
        [0, 1/3, 2/3, 1/3, 1/2, 1/2, 1],
    ),
    "rk5_7s": ( #5th order
        [
            [],
            [1/5],
            [3/40, 9/40],
            [44/45, -56/15, 32/9],
            [19372/6561, -25360/2187, 64448/6561, -212/729],
            [9017/3168, -355/33, 46732/5247, 49/176, -5103/18656],
            [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84],
        ],
        [
            [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84, 0],
        ],
        [0, 1/5, 3/10, 4/5, 8/9, 1, 1],
    ),
    "ssprk4_4s": ( #non-monotonic #https://link.springer.com/article/10.1007/s41980-022-00731-x
        [ 
            [],
            [1/2],
            [1/2, 1/2],
            [1/6, 1/6, 1/6],
        ],
        [
            [1/6, 1/6, 1/6, 1/2],
        ],
        [0, 1/2, 1, 1/2],
    ),
    "rk4_4s": (
        [
            [],
            [1/2],
            [0, 1/2],
            [0, 0, 1],
        ],
        [
            [1/6, 1/3, 1/3, 1/6],
        ],
        [0, 1/2, 1/2, 1],
    ),
    "rk38_4s": (
        [
            [],
            [1/3],
            [-1/3, 1],
            [1, -1, 1],
        ],
        [
            [1/8, 3/8, 3/8, 1/8],
        ],
        [0, 1/3, 2/3, 1],
    ),
    "ralston_4s": (
        [
            [],
            [2/5],
            [(-2889+1428 * 5**0.5)/1024,   (3785-1620 * 5**0.5)/1024],
            [(-3365+2094 * 5**0.5)/6040,   (-975-3046 * 5**0.5)/2552,  (467040+203968*5**0.5)/240845],
        ],
        [
            [(263+24*5**0.5)/1812, (125-1000*5**0.5)/3828, (3426304+1661952*5**0.5)/5924787, (30-4*5**0.5)/123],
        ],
        [0, 2/5, (14-3 * 5**0.5)/16, 1],
    ),
    "heun_3s": (
        [
            [],
            [1/3],
            [0, 2/3],
        ],
        [
            [1/4, 0, 3/4],
        ],
        [0, 1/3, 2/3],
    ),
    "kutta_3s": (
        [
            [],
            [1/2],
            [-1, 2],
        ],
        [
            [1/6, 2/3, 1/6],
        ],
        [0, 1/2, 1],
    ),
    "ralston_3s": (
        [
            [],
            [1/2],
            [0, 3/4],
        ],
        [
            [2/9, 1/3, 4/9],
        ],
        [0, 1/2, 3/4],
    ),
    "houwen-wray_3s": (
        [
            [],
            [8/15],
            [1/4, 5/12],
        ],
        [
            [1/4, 0, 3/4],
        ],
        [0, 8/15, 2/3],
    ),
    "ssprk3_3s": ( #non-monotonic
        [
            [],
            [1],
            [1/4, 1/4],
        ],
        [
            [1/6, 1/6, 2/3],
        ],
        [0, 1, 1/2], 
    ),
    "midpoint_2s": (
        [
            [],
            [1/2],
        ],
        [
            [0, 1],
        ],
        [0, 1/2],
    ),
    "heun_2s": (
        [
            [],
            [1],
        ],
        [
            [1/2, 1/2],
        ],
        [0, 1],
    ),
    "ralston_2s": (
        [
            [],
            [2/3],
        ],
        [
            [1/4, 3/4],
        ],
        [0, 2/3],
    ),
    "euler": (
        [
            [],
        ],
        [
            [1],
        ],
        [0],
    ),
}



HYBRID_LADDERS = (
    ("abnorsett2_1h2s", "abnorsett3_2h2s", "abnorsett4_3h2s"),
    ("lawson42-gen-mod_1h4s", "lawson43-gen-mod_2h4s", "lawson44-gen-mod_3h4s", "lawson45-gen-mod_4h4s"),
)


def hybrid_rung(rk_type: str, stages: int) -> Optional[str]:
    for ladder in HYBRID_LADDERS:
        if rk_type in ladder:
            return ladder[stages - 1]
    return None


def count_history(prev_sigmas: Tensor, sigma: Tensor) -> int:
    distinct_slots = 0
    for slot in range(1, len(prev_sigmas)):
        slot_sigma = prev_sigmas[slot]
        if slot_sigma == sigma:
            break
        if (prev_sigmas[1:slot] == slot_sigma).any():
            break
        distinct_slots += 1
    return distinct_slots


def multistep_buffer_size(rk_type: str) -> int:
    if rk_type[-2:] in ("2m", "3m", "4m"):
        return int(rk_type[-2])
    if len(rk_type) >= 4 and rk_type[-3] == "h" and rk_type[-1] == "s":
        return int(rk_type[-4]) + 1
    return 1


def get_rk_methods_beta(rk_type       : str,
                        h             : Tensor,
                        c1            : float            = 0.0,
                        c2            : float            = 0.5,
                        c3            : float            = 1.0,
                        h_prev        : Optional[Tensor] = None,
                        step          : int              = 0,
                        history_steps : int              = 0,
                        prev_sigmas   : Optional[Tensor] = None,
                        sigmas        : Optional[Tensor] = None,
                        sigma         : Optional[Tensor] = None,
                        sigma_next    : Optional[Tensor] = None,
                        sigma_down    : Optional[Tensor] = None,
                        extra_options : Optional[str]    = None,
                        history_cap   : Optional[int]    = None,
                        flow_model    : bool             = False,
                        sigma_scale   : float            = 1.0
                        ):
    
    FSAL             = False
    multistep_stages = 0
    hybrid_stages    = 0
    u                = None
    v                = None
    primary_rk_type  = rk_type
    sampler_change_reason = None

    EO                            = ExtraOptions(extra_options)
    use_analytic_solution         = not EO("disable_analytic_solution", debugMode=1)
    multistep_classic             = EO(("multistep_classic", "classic_multistep", "multistep_legacy", "legacy_multistep"))
    multistep_initial_sampler     = EO("multistep_initial_sampler", "", debugMode=1)
    multistep_fallback_sampler    = EO("multistep_fallback_sampler", "", debugMode=1)
    multistep_final_sampler       = EO("multistep_final_sampler", "", debugMode=1)
    multistep_extra_initial_steps = EO("multistep_extra_initial_steps", 1 if multistep_classic else 0, debugMode=1)
    distinct_slots                = count_history(prev_sigmas, sigma) if prev_sigmas is not None else 0
    usable_history                = history_steps - multistep_extra_initial_steps
    history_limit                 = usable_history if history_cap is None else min(usable_history, history_cap)
    final_step                    = sigmas[-1] == 0 and sigma_next == sigmas[-2]

    buffer_slots_filled = min(history_steps, len(prev_sigmas) - 1) if prev_sigmas is not None else 0
    if is_exponential(rk_type):
        h_no_eta = -torch.log(sigma_next/sigma)
        h_prev1_no_eta = -torch.log(sigma/prev_sigmas[1]) if buffer_slots_filled >= 1 else None
        h_prev2_no_eta = -torch.log(sigma/prev_sigmas[2]) if buffer_slots_filled >= 2 else None
        h_prev3_no_eta = -torch.log(sigma/prev_sigmas[3]) if buffer_slots_filled >= 3 else None

    else:
        h_no_eta = sigma_next - sigma
        h_prev1_no_eta = sigma - prev_sigmas[1] if buffer_slots_filled >= 1 else None
        h_prev2_no_eta = sigma - prev_sigmas[2] if buffer_slots_filled >= 2 else None
        h_prev3_no_eta = sigma - prev_sigmas[3] if buffer_slots_filled >= 3 else None

    # for flow models we should:
    # use half log signal-to-noise for step lengths instead of sigma-based (comfyui does this for some samplers inconsistently like for dpmpp_2m_sde but not for dpmpp_2m).
    # don't use a previous step that came from 100% noise (ie. sigma 1.0), warm up the next step with a 1st order sampler instead (ddim/euler)
    multistep_classic_weights = multistep_classic or EO("multistep_classic_weights")
    flow_multistep = flow_model and is_exponential(rk_type) and rk_type[-2:] in ("2m", "3m", "4m") and not multistep_classic_weights
    flow_step_is_measurable = False
    flow_answers_usable = 0
    if flow_multistep:
        multistep_startup_sigma = EO("multistep_startup_sigma", 0.0)
        flow_sigma      = sigma      / sigma_scale
        flow_sigma_down = sigma_down / sigma_scale
        flow_prev_sigmas = prev_sigmas / sigma_scale

        def half_log_snr(s):
            if s >= 1:
                s = torch.full_like(s, multistep_startup_sigma)
            return torch.log((1 - s) / s)

        flow_step_is_measurable = bool(0 < flow_sigma < 1 and 0 < flow_sigma_down < 1)
        if flow_step_is_measurable:
            for slot in range(1, buffer_slots_filled + 1):
                made_at_pure_noise = flow_prev_sigmas[slot] >= 1
                if flow_prev_sigmas[slot] <= 0 or (made_at_pure_noise and multistep_startup_sigma <= 0):
                    break
                flow_answers_usable = slot
            h_flow = half_log_snr(flow_sigma_down) - half_log_snr(flow_sigma)
            h_prev1_flow = half_log_snr(flow_sigma) - half_log_snr(flow_prev_sigmas[1]) if flow_answers_usable >= 1 else None
            h_prev2_flow = half_log_snr(flow_sigma) - half_log_snr(flow_prev_sigmas[2]) if flow_answers_usable >= 2 else None
            h_prev3_flow = half_log_snr(flow_sigma) - half_log_snr(flow_prev_sigmas[3]) if flow_answers_usable >= 3 else None

    # deis keeps its own sigma scale on a flow model and follows the same rule for an answer made at pure noise.
    flow_deis = flow_model and rk_type[:4] == "deis" and not multistep_classic_weights
    deis_prev_sigmas = prev_sigmas
    if flow_deis:
        multistep_startup_sigma = EO("multistep_startup_sigma", 0.0)
        made_at_pure_noise = prev_sigmas / sigma_scale >= 1
        if multistep_startup_sigma > 0:
            deis_prev_sigmas = torch.where(made_at_pure_noise, torch.full_like(prev_sigmas, multistep_startup_sigma * sigma_scale), prev_sigmas)
            flow_answers_usable = buffer_slots_filled
        else:
            for slot in range(1, buffer_slots_filled + 1):
                if made_at_pure_noise[slot]:
                    break
                flow_answers_usable = slot
        
    if type(c1) == torch.Tensor:
        c1 = c1.item()
    if type(c2) == torch.Tensor:
        c2 = c2.item()
    if type(c3) == torch.Tensor:
        c3 = c3.item()

    if c1 == -1:
        c1 = random.uniform(0, 1)
    if c2 == -1:
        c2 = random.uniform(0, 1)
    if c3 == -1:
        c3 = random.uniform(0, 1)
        
    c1_requested, c2_requested, c3_requested = c1, c2, c3

    if rk_type[:4] == "deis":
        requested_stages = multistep_buffer_size(rk_type) - 1
        stages = max(0, min(requested_stages, history_limit, distinct_slots))
        stages_before_flow_rule = stages
        if flow_deis:
            stages = min(stages, flow_answers_usable)
        if final_step:
            sampler_change_reason = "final"
            rk_type = multistep_final_sampler if multistep_final_sampler else "euler"
        elif flow_deis and stages == 0 and stages_before_flow_rule >= 1:
            sampler_change_reason = "warmup"
            rk_type = "euler"
        elif stages == requested_stages:
            rk_type = "deis"
            multistep_stages = stages
        elif multistep_classic or stages == 0:
            sampler_change_reason = "initial"
            rk_type = f"ralston_{requested_stages + 1}s"
            rk_type = multistep_initial_sampler if multistep_initial_sampler else rk_type
        else:
            sampler_change_reason = "ramp"
            rk_type = "deis"
            multistep_stages = stages

    if rk_type[-2:] in ("2m", "3m", "4m"): #multistep method
        requested_stages = multistep_buffer_size(rk_type) - 1
        family = "res" if rk_type.startswith("abnorsett") else rk_type[:-3]
        substep_names = {1: f"{family}_2s", 2: f"{family}_3s", 3: "res_4s_strehmel_weiner"}
        multistep_names = {1: "abnorsett_2m", 2: "abnorsett_3m", 3: "abnorsett_4m"} if rk_type.startswith("abnorsett") else substep_names
        stages = max(0, min(requested_stages, history_limit, distinct_slots))
        stages_before_flow_rule = stages
        if flow_multistep:
            stages = min(stages, flow_answers_usable)
        if flow_multistep and flow_step_is_measurable:
            long_step_length, long_step_limit = h_flow, 1.2
        else:
            long_step_length, long_step_limit = h_no_eta, 1.0
        if final_step:
            sampler_change_reason = "final"
            rk_type = multistep_final_sampler if multistep_final_sampler else "ddim"
        elif long_step_length >= long_step_limit:
            sampler_change_reason = "fallback"
            rk_type = substep_names[requested_stages] if multistep_classic else "ddim"
            rk_type = multistep_fallback_sampler if multistep_fallback_sampler else rk_type
        elif flow_multistep and stages == 0 and stages_before_flow_rule >= 1:
            sampler_change_reason = "warmup"
            rk_type = "ddim"
        elif stages == requested_stages:
            rk_type = multistep_names[requested_stages]
            multistep_stages = requested_stages
        elif multistep_classic or stages == 0:
            sampler_change_reason = "initial"
            rk_type = substep_names[requested_stages]
            rk_type = multistep_initial_sampler if multistep_initial_sampler else rk_type
        else:
            sampler_change_reason = "ramp"
            rk_type = multistep_names[stages]
            multistep_stages = stages
        if multistep_stages >= 1:
            c2 = (-h_prev1_no_eta / h).item()
        if multistep_stages >= 2:
            c3 = (-h_prev2_no_eta / h).item()
        if flow_multistep and multistep_stages >= 1:
            h_in_loop, c2_in_loop, c3_in_loop = h, c2, c3
            h = h_flow.to(h)
            h_prev1_no_eta, h_prev2_no_eta, h_prev3_no_eta = h_prev1_flow, h_prev2_flow, h_prev3_flow
            c2 = (-h_prev1_no_eta / h).item()
            if multistep_stages >= 2:
                c3 = (-h_prev2_no_eta / h).item()

    if rk_type[-3] == "h" and rk_type[-1] == "s": #hybrid method
        hybrid_order = multistep_buffer_size(rk_type) - 1
        substep_name = "res_4s_strehmel_weiner" if rk_type.endswith("4s") else "res_" + rk_type[-2:]
        if rk_type.startswith(("pec", "lawson")): # a stored prediction at the step's end is a coincident node for these
            distinct_slots = min(distinct_slots, count_history(prev_sigmas, sigma_down))
        stages = max(0, min(hybrid_order, history_limit, distinct_slots))
        # No step size guard here: on the hybrids the final step rule alone removed the large step grain, the guard changed little.
        if final_step:
            sampler_change_reason = "final"
            rk_type = multistep_final_sampler if multistep_final_sampler else substep_name
        elif stages == hybrid_order:
            hybrid_stages = hybrid_order
        elif multistep_classic or stages == 0 or hybrid_rung(rk_type, stages) is None:
            sampler_change_reason = "initial"
            rk_type = multistep_initial_sampler if multistep_initial_sampler else substep_name
        else:
            sampler_change_reason = "ramp"
            rk_type = hybrid_rung(rk_type, stages)
            hybrid_stages = stages

    # a step up whose sigma more than doubles runs first order
    if rk_type not in ("euler", "ddim") and (sigma_next - sigma) / sigma > 1:
        sampler_change_reason = "large_step"
        rk_type = multistep_fallback_sampler if multistep_fallback_sampler else ("ddim" if is_exponential(rk_type) else "euler")
        multistep_stages = 0
        hybrid_stages    = 0

    if rk_type in rk_coeff:
        a, b, ci = copy.deepcopy(rk_coeff[rk_type])
        
        a = [row + [0] * (len(ci) - len(row)) for row in a]

    match rk_type:
        case "deis": 
            local_sigmas = torch.cat((deis_prev_sigmas[1:multistep_stages+1].flip(0), sigma.unsqueeze(0), sigma_next.unsqueeze(0)))
            coeff_list = get_deis_coeff_list(local_sigmas, multistep_stages+1, deis_mode="rhoab")
            coeff_list = [[elem / h for elem in inner_list] for inner_list in coeff_list]
            if multistep_stages == 1:
                b1, b2 = coeff_list[-1]
                a = [
                        [0, 0],
                        [0, 0],
                ]
                b = [
                        [b1, b2],
                ]
                ci = [0, 0]
            if multistep_stages == 2:
                b1, b2, b3 = coeff_list[-1]
                a = [
                        [0, 0, 0],
                        [0, 0, 0],
                        [0, 0, 0],
                ]
                b = [
                        [b1, b2, b3],
                ]
                ci = [0, 0, 0]
            if multistep_stages == 3:
                b1, b2, b3, b4 = coeff_list[-1]
                a = [
                        [0, 0, 0, 0],
                        [0, 0, 0, 0],
                        [0, 0, 0, 0],
                        [0, 0, 0, 0],
                ]
                b = [
                    [b1, b2, b3, b4],
                ]
                ci = [0, 0, 0, 0]
            if multistep_stages > 0:
                for i in range(len(b[0])): 
                    b[0][i] *= ((sigma_down - sigma) / (sigma_next - sigma))

        case "dormand-prince_6s":
            FSAL = True

        case "ddim":
            b1 = phi(1, -h)
            a = [
                    [0],
            ]
            b = [
                    [b1],
            ]
            ci = [0]

        case "res_2s":
            c2 = float(get_extra_options_kv("c2", str(c2), extra_options))

            ci = [0, c2]
            φ = Phi(h, ci, use_analytic_solution)
            
            a2_1 = c2 * φ(1,2)
            b2 = φ(2)/c2
            b1 = φ(1) - b2

            a = [
                    [0,0],
                    [a2_1, 0],
            ]
            b = [
                    [b1, b2],
            ]

        case "res_2s_stable":
            c2 = 1.0 #float(get_extra_options_kv("c2", str(c2), extra_options))

            ci = [0, c2]
            φ = Phi(h, ci, use_analytic_solution)
            
            a2_1 = c2 * φ(1,2)
            b2 = φ(2)/c2
            b1 = φ(1) - b2

            a = [
                    [0,0],
                    [a2_1, 0],
            ]
            b = [
                    [b1, b2],
            ]

        case "res_2s_rkmk2e":

            ci = [0, 1]
            φ = Phi(h, ci, use_analytic_solution)
            
            b2 = φ(2)

            a = [
                    [0,0],
                    [0, 0],
            ]
            b = [
                    [0, b2],
            ]

            gen_first_col_exp(a, b, ci, φ)



        case "abnorsett2_1h2s":

            c1, c2 = 0, 1
            ci = [c1, c2]
            φ = Phi(h, ci, use_analytic_solution)
            s1 = (torch.log(sigma / prev_sigmas[1]) / h).item()

            # b1 = φ(1) #+ φ(2)

            u2_1 = φ(2) / s1
            v1 = u2_1

            a = [
                    [0, 0],
                    [0, 0],
            ]
            b = [
                    [0, 0],
            ]
            u = [
                    [0, 0],
                    [u2_1, 0],
            ]
            v = [
                    [v1, 0],
            ]

            gen_first_col_exp_uv(a, b, ci, u, v, φ)


        case "abnorsett_2m":

            c1, c2 = 0, 1
            ci = [c1, c2]
            φ = Phi(h, ci, use_analytic_solution)
            s1 = (-h_prev1_no_eta / h).item()

            b2 = φ(2) / s1

            a = [
                    [0, 0],
                    [0, 0],
            ]
            b = [
                    [0, b2],
            ]

            gen_first_col_exp(a, b, ci, φ)


        case "abnorsett_3m":

            c1, c2, c3 = 0, 0, 1
            ci = [c1, c2, c3]
            φ = Phi(h, ci, use_analytic_solution)
            s1 = (-h_prev1_no_eta / h).item()
            s2 = (-h_prev2_no_eta / h).item()

            b2 = (2*φ(3) - s2*φ(2)) / (s1*(s1 - s2))
            b3 = (2*φ(3) - s1*φ(2)) / (s2*(s2 - s1))

            a = [
                    [0, 0, 0],
                    [0, 0, 0],
                    [0, 0, 0],
            ]
            b = [
                    [0, b2, b3],
            ]

            gen_first_col_exp(a, b, ci, φ)


        case "abnorsett_4m":

            c1, c2, c3, c4 = 0, 0, 0, 1
            ci = [c1, c2, c3, c4]
            φ = Phi(h, ci, use_analytic_solution)
            s1 = (-h_prev1_no_eta / h).item()
            s2 = (-h_prev2_no_eta / h).item()
            s3 = (-h_prev3_no_eta / h).item()

            b2 = (6*φ(4) - 2*(s2 + s3)*φ(3) + s2*s3*φ(2)) / (s1*(s1 - s2)*(s1 - s3))
            b3 = (6*φ(4) - 2*(s1 + s3)*φ(3) + s1*s3*φ(2)) / (s2*(s2 - s1)*(s2 - s3))
            b4 = (6*φ(4) - 2*(s1 + s2)*φ(3) + s1*s2*φ(2)) / (s3*(s3 - s1)*(s3 - s2))

            a = [
                    [0, 0, 0, 0],
                    [0, 0, 0, 0],
                    [0, 0, 0, 0],
                    [0, 0, 0, 0],
            ]
            b = [
                    [0, b2, b3, b4],
            ]

            gen_first_col_exp(a, b, ci, φ)


        case "abnorsett3_2h2s":

            c1, c2 = 0, 1
            ci = [c1, c2]
            φ = Phi(h, ci, use_analytic_solution)
            s1 = (torch.log(sigma / prev_sigmas[1]) / h).item()
            s2 = (torch.log(sigma / prev_sigmas[2]) / h).item()

            # b2 = 0

            u2_1 = (2*φ(3) - s2*φ(2)) / (s1*(s1 - s2))
            u2_2 = (2*φ(3) - s1*φ(2)) / (s2*(s2 - s1))
            v1 = u2_1
            v2 = u2_2

            a = [
                    [0, 0],
                    [0, 0],
            ]
            b = [
                    [0, 0],
            ]
            u = [
                    [   0,    0],
                    [u2_1, u2_2],
            ]
            v = [
                    [v1, v2],
            ]

            gen_first_col_exp_uv(a, b, ci, u, v, φ)


        case "abnorsett4_3h2s":

            c1, c2 = 0, 1
            ci = [c1, c2]
            φ = Phi(h, ci, use_analytic_solution)
            s1 = (torch.log(sigma / prev_sigmas[1]) / h).item()
            s2 = (torch.log(sigma / prev_sigmas[2]) / h).item()
            s3 = (torch.log(sigma / prev_sigmas[3]) / h).item()

            u2_1 = (6*φ(4) - 2*(s2 + s3)*φ(3) + s2*s3*φ(2)) / (s1*(s1 - s2)*(s1 - s3))
            u2_2 = (6*φ(4) - 2*(s1 + s3)*φ(3) + s1*s3*φ(2)) / (s2*(s2 - s1)*(s2 - s3))
            u2_3 = (6*φ(4) - 2*(s1 + s2)*φ(3) + s1*s2*φ(2)) / (s3*(s3 - s1)*(s3 - s2))
            v1 = u2_1
            v2 = u2_2
            v3 = u2_3

            a = [
                    [0, 0],
                    [0, 0],
            ]
            b = [
                    [0, 0],
            ]
            u = [
                    [   0,    0,    0],
                    [u2_1, u2_2, u2_3],
            ]
            v = [
                    [v1, v2, v3],
            ]

            gen_first_col_exp_uv(a, b, ci, u, v, φ)


        case "pec423_2h2s": # https://ora.ox.ac.uk/objects/uuid:cc001282-4285-4ca2-ad06-31787b540c61/files/m611df1a355ca243beb09824b70e5e774

            c1, c2 = 0, 1
            ci = [c1, c2]
            φ = Phi(h, ci, use_analytic_solution)
            s1 = (torch.log(sigma / prev_sigmas[1]) / h).item()
            s2 = (torch.log(sigma / prev_sigmas[2]) / h).item()

            b2 = (6*φ(4) - 2*(s1 + s2)*φ(3) + s1*s2*φ(2)) / ((1 - s1)*(1 - s2))

            u2_1 = (2*φ(3) - s2*φ(2)) / (s1*(s1 - s2))
            u2_2 = (2*φ(3) - s1*φ(2)) / (s2*(s2 - s1))

            v1 = (6*φ(4) - 2*(1 + s2)*φ(3) + s2*φ(2)) / (s1*(s1 - 1)*(s1 - s2))
            v2 = (6*φ(4) - 2*(1 + s1)*φ(3) + s1*φ(2)) / (s2*(s2 - 1)*(s2 - s1))

            a = [
                    [0, 0],
                    [0, 0],
            ]
            b = [
                    [0, b2],
            ]
            u = [
                    [   0,    0],
                    [u2_1, u2_2],
            ]
            v = [
                    [v1, v2],
            ]

            gen_first_col_exp_uv(a, b, ci, u, v, φ)


        case "pec433_2h3s": # https://ora.ox.ac.uk/objects/uuid:cc001282-4285-4ca2-ad06-31787b540c61/files/m611df1a355ca243beb09824b70e5e774

            c1, c2, c3 = 0, 1, 1
            ci = [c1, c2, c3]
            φ = Phi(h, ci, use_analytic_solution)
            s1 = (torch.log(sigma / prev_sigmas[1]) / h).item()
            s2 = (torch.log(sigma / prev_sigmas[2]) / h).item()

            a3_2 = (6*φ(4) - 2*(s1 + s2)*φ(3) + s1*s2*φ(2)) / ((1 - s1)*(1 - s2))

            b2 = 0
            b3 = a3_2

            u2_1 = (2*φ(3) - s2*φ(2)) / (s1*(s1 - s2))
            u2_2 = (2*φ(3) - s1*φ(2)) / (s2*(s2 - s1))
            u3_1 = (6*φ(4) - 2*(1 + s2)*φ(3) + s2*φ(2)) / (s1*(s1 - 1)*(s1 - s2))
            u3_2 = (6*φ(4) - 2*(1 + s1)*φ(3) + s1*φ(2)) / (s2*(s2 - 1)*(s2 - s1))

            v1 = u3_1
            v2 = u3_2

            a = [
                    [0,    0, 0],
                    [0,    0, 0],
                    [0, a3_2, 0],
            ]
            b = [
                    [0, b2, b3],
            ]
            u = [
                    [   0,    0, 0],
                    [u2_1, u2_2, 0],
                    [u3_1, u3_2, 0],
            ]
            v = [
                    [v1, v2, 0],
            ]

            gen_first_col_exp_uv(a, b, ci, u, v, φ)


        case "res_3s":
            c2 = float(get_extra_options_kv("c2", str(c2), extra_options))
            c3 = float(get_extra_options_kv("c3", str(c3), extra_options))
            
            ci = [0,c2,c3]
            φ = Phi(h, ci, use_analytic_solution)
            
            gamma = calculate_gamma(c2, c3)

            a3_2 = gamma * c2 * φ(2,2) + (c3 ** 2 / c2) * φ(2, 3)
            
            b3 = (1 / (gamma * c2 + c3)) * φ(2)   
            b2 = gamma * b3  #simplified version of: b2 = (gamma / (gamma * c2 + c3)) * phi_2_h  
            
            a = [
                    [0, 0, 0],
                    [0, 0, 0],
                    [0, a3_2, 0],
            ]
            b = [
                    [0, b2, b3],
            ]
            
            a, b = gen_first_col_exp(a,b,ci,φ)
            
        case "res_3s_non-monotonic":
            c2 = float(get_extra_options_kv("c2", "1.0", extra_options))
            c3 = float(get_extra_options_kv("c3", "0.5", extra_options))
            
            ci = [0,c2,c3]
            φ = Phi(h, ci, use_analytic_solution)
            
            gamma = calculate_gamma(c2, c3)

            a3_2 = gamma * c2 * φ(2,2) + (c3 ** 2 / c2) * φ(2, 3)
            
            b3 = (1 / (gamma * c2 + c3)) * φ(2)   
            b2 = gamma * b3  #simplified version of: b2 = (gamma / (gamma * c2 + c3)) * phi_2_h  
            
            a = [
                    [0, 0, 0],
                    [0, 0, 0],
                    [0, a3_2, 0],
            ]
            b = [
                    [0, b2, b3],
            ]
            
            a, b = gen_first_col_exp(a,b,ci,φ)
            
            
        case "res_3s_alt":
            c2 = 1/3
            c2 = float(get_extra_options_kv("c2", str(c2), extra_options))
            
            c1,c2,c3 = 0, c2, 2/3
            ci = [c1,c2,c3]
            φ = Phi(h, ci, use_analytic_solution)
            
            a = [
                    [0, 0,                   0],
                    [0, 0,                   0],
                    [0, (4/(9*c2)) * φ(2,3), 0],
            ]
            b = [
                    [0, 0, (1/c3)*φ(2)],
            ]
            
            a, b = gen_first_col_exp(a,b,ci,φ)
            
        case "res_3s_strehmel_weiner": # 
            c2 = 1/2
            c2 = float(get_extra_options_kv("c2", str(c2), extra_options))

            ci = [0,c2,1]
            φ = Phi(h, ci, use_analytic_solution)
            
            a = [
                    [0, 0, 0],
                    [0, 0, 0],
                    [0, (1/c2) * φ(2,3), 0],
            ]
            b = [
                    [0, 0, φ(2)],
            ]
            
            a, b = gen_first_col_exp(a,b,ci,φ)
            
            
        case "res_3s_cox_matthews": # Cox & Matthews; known as ETD3RK
            c2 = 1/2 # must be 1/2
            ci = [0,c2,1]
            φ = Phi(h, ci, use_analytic_solution)
            
            a = [
                    [0, 0, 0],
                    [0, 0, 0],
                    [0, (1/c2) * φ(1,3), 0],  # paper said 2 * φ(1,3), but this is the same and more consistent with res_3s_strehmel_weiner
            ]
            b = [
                    [0, 
                    -8*φ(3) + 4*φ(2),
                    4*φ(3) - φ(2)],
            ]
            
            a, b = gen_first_col_exp(a,b,ci,φ)
            
        case "res_3s_lie": # Lie; known as ETD2CF3
            c1,c2,c3 = 0, 1/3, 2/3
            ci = [c1,c2,c3]
            φ = Phi(h, ci, use_analytic_solution)
            
            a = [
                    [0, 0, 0],
                    [0, 0, 0],
                    [0, (4/3)*φ(2,3), 0],  # paper said 2 * φ(1,3), but this is the same and more consistent with res_3s_strehmel_weiner
            ]
            b = [
                    [0, 
                    6*φ(2) - 18*φ(3),
                    (-3/2)*φ(2) + 9*φ(3)],
            ]
            
            a, b = gen_first_col_exp(a,b,ci,φ)
        
        case "res_3s_sunstar": # https://arxiv.org/pdf/2410.00498 pg 5 (tableau 2.7)
            c1,c2,c3 = 0, 1/3, 2/3
            ci = [c1,c2,c3]
            φ = Phi(h, ci, use_analytic_solution)
            
            a = [
                    [0, 0, 0],
                    [0, 0, 0],
                    [0, (8/9)*φ(2,3), 0],  # paper said 2 * φ(1,3), but this is the same and more consistent with res_3s_strehmel_weiner
            ]
            b = [
                    [0, 
                    0,
                    (3/2)*φ(2)],
            ]
            
            a, b = gen_first_col_exp(a,b,ci,φ)
        
        
        case "res_4s_cox_matthews": # weak 4th order, Cox & Matthews; unresolved issue, see below
            c1,c2,c3,c4 = 0, 1/2, 1/2, 1
            ci = [c1,c2,c3,c4]
            φ = Phi(h, ci, use_analytic_solution)
            
            a2_1 = c2 * φ(1,2)
            a3_2 = c3 * φ(1,3)
            a4_1 = (1/2) * φ(1,3) * (φ(0,3) - 1) # φ(0,3) == torch.exp(-h*c3)
            a4_3 = φ(1,3)

            b1 = φ(1) - 3*φ(2) + 4*φ(3)

            b2 = 2*φ(2) - 4*φ(3)
            b3 = 2*φ(2) - 4*φ(3)
            b4 = 4*φ(3) - φ(2)

            a = [
                    [0,    0,0,0],
                    [a2_1, 0,0,0],
                    [0, a3_2,0,0],
                    [a4_1, 0, a4_3,0],
            ]
            b = [
                    [b1, b2, b3, b4],
            ]
            
            
        case "res_4s_cfree4": # weak 4th order, Cox & Matthews; unresolved issue, see below
            c1,c2,c3,c4 = 0, 1/2, 1/2, 1
            ci = [c1,c2,c3,c4]
            φ = Phi(h, ci, use_analytic_solution)
            
            a2_1 = c2 * φ(1,2)
            a3_2 = c3 * φ(1,2)
            a4_1 = (1/2) * φ(1,2) * (φ(0,2) - 1) # φ(0,3) == torch.exp(-h*c3)
            a4_3 = φ(1,2)

            b1 = (1/2)*φ(1) - (1/3)*φ(1,2)

            b2 = (1/3)*φ(1)
            b3 = (1/3)*φ(1)
            b4 = -(1/6)*φ(1) + (1/3)*φ(1,2)

            a = [
                    [0,    0,0,0],
                    [a2_1, 0,0,0],
                    [0, a3_2,0,0],
                    [a4_1, 0, a4_3,0],
            ]
            b = [
                    [b1, b2, b3, b4],
            ]

        case "res_4s_friedli": # https://ora.ox.ac.uk/objects/uuid:cc001282-4285-4ca2-ad06-31787b540c61/files/m611df1a355ca243beb09824b70e5e774
            c1,c2,c3,c4 = 0, 1/2, 1/2, 1
            ci = [c1,c2,c3,c4]
            φ = Phi(h, ci, use_analytic_solution)
            ψ = φ.psi
            
            a3_2 = 2*ψ(2,2)
            a4_2 = -(26/25)*φ(1) +  (2/25)*φ(2)
            a4_3 =  (26/25)*φ(1) + (48/25)*φ(2)


            b2 = 0
            b3 = 4*φ(2) - 8*φ(3)
            b4 =  -φ(2) + 4*φ(3)

            a = [
                    [0, 0,0,0],
                    [0, 0,0,0],
                    [0, a3_2,0,0],
                    [0, a4_2, a4_3,0],
            ]
            b = [
                    [0, b2, b3, b4],
            ]

            a, b = gen_first_col_exp(a,b,ci,φ)

        case "res_4s_munthe-kaas": # unstable RKMK4t
            c1,c2,c3,c4 = 0, 1/2, 1/2, 1
            ci = [c1,c2,c3,c4]
            φ = Phi(h, ci, use_analytic_solution)

            a = [
                    [0, 0,      0,        0],
                    [c2*φ(1,2), 0,      0,        0],
                    [(h/8)*φ(1,2), (1/2)*(1-h/4)*φ(1,2), 0,        0],
                    [0, 0,      φ(1), 0],
            ]
            b = [
                    [
                    (1/6)*φ(1)*(1+h/2),
                    (1/3)*φ(1),
                    (1/3)*φ(1),
                    (1/6)*φ(1)*(1-h/2)
                    ],
            ]

        case "res_4s_krogstad": # weak 4th order, Krogstad
            c1,c2,c3,c4 = 0, 1/2, 1/2, 1
            ci = [c1,c2,c3,c4]
            φ = Phi(h, ci, use_analytic_solution)
            
            a = [
                    [0, 0,      0,        0],
                    [0, 0,      0,        0],
                    [0, φ(2,3), 0,        0],
                    [0, 0,      2*φ(2,4), 0],
            ]
            b = [
                    [
                    0, 
                    2*φ(2) - 4*φ(3),
                    2*φ(2) - 4*φ(3),
                    -φ(2)  + 4*φ(3)
                    ],
            ]
            
            #a = [row + [0] * (len(ci) - len(row)) for row in a]
            a, b = gen_first_col_exp(a,b,ci,φ)
            
        case "res_4s_krogstad_alt": # weak 4th order, Krogstad https://ora.ox.ac.uk/objects/uuid:cc001282-4285-4ca2-ad06-31787b540c61/files/m611df1a355ca243beb09824b70e5e774
            c1,c2,c3,c4 = 0, 1/2, 1/2, 1
            ci = [c1,c2,c3,c4]
            φ = Phi(h, ci, use_analytic_solution)
            ψ = φ.psi
            
            a = [
                    [0, 0,        0,      0],
                    [0, 0,        0,      0],
                    [0, 4*ψ(2,2), 0,      0],
                    [0, 0,        2*φ(2), 0],
            ]
            b = [
                    [
                    0, 
                    2*φ(2) - 4*φ(3),
                    2*φ(2) - 4*φ(3),
                    -φ(2)  + 4*φ(3)
                    ],
            ]
            
            #a = [row + [0] * (len(ci) - len(row)) for row in a]
            a, b = gen_first_col_exp(a,b,ci,φ)
            
        case "res_4s_minchev": # https://ora.ox.ac.uk/objects/uuid:cc001282-4285-4ca2-ad06-31787b540c61/files/m611df1a355ca243beb09824b70e5e774
            c1,c2,c3,c4 = 0, 1/2, 1/2, 1
            ci = [c1,c2,c3,c4]
            φ = Phi(h, ci, use_analytic_solution)
            ψ = φ.psi
            
            a3_2 = (4/25)*ψ(1,2) + (24/25)*ψ(2,2)
            a4_2 = (21/5)*φ(2) - (108/5)*φ(3)
            a4_3 = (1/20)*φ(1) - (33/10)*φ(2) + (123/5)*φ(3)


            b2 = -(1/10)*φ(1) +  (1/5)*φ(2) - 4*φ(3) + 12*φ(4)
            b3 =  (1/30)*φ(1) + (23/5)*φ(2) - 8*φ(3) -  4*φ(4)
            b4 =  (1/30)*φ(1) -  (7/5)*φ(2) + 6*φ(3) -  4*φ(4)

            a = [
                    [0, 0,0,0],
                    [0, 0,0,0],
                    [0, a3_2,0,0],
                    [0, a4_2, a4_3,0],
            ]
            b = [
                    [0, b2, b3, b4],
            ]

            a, b = gen_first_col_exp(a,b,ci,φ)
            
        case "res_4s_strehmel_weiner": # weak 4th order, Strehmel & Weiner
            c1,c2,c3,c4 = 0, 1/2, 1/2, 1
            ci = [c1,c2,c3,c4]
            φ = Phi(h, ci, use_analytic_solution)
            
            a = [
                    [0, 0,         0,        0],
                    [0, 0,         0,        0],
                    [0, c3*φ(2,3), 0,        0],
                    [0, -2*φ(2,4), 4*φ(2,4), 0],
            ]
            b = [
                    [
                    0, 
                    0,
                    4*φ(2) - 8*φ(3), 
                    -φ(2) +  4*φ(3)
                    ],
            ]
            
            a, b = gen_first_col_exp(a,b,ci,φ)
            
        case "res_4s_strehmel_weiner_alt": # weak 4th order, Strehmel & Weiner https://ora.ox.ac.uk/objects/uuid:cc001282-4285-4ca2-ad06-31787b540c61/files/m611df1a355ca243beb09824b70e5e774
            c1,c2,c3,c4 = 0, 1/2, 1/2, 1
            ci = [c1,c2,c3,c4]
            φ = Phi(h, ci, use_analytic_solution)
            ψ = φ.psi
            
            a = [
                    [0, 0,        0,      0],
                    [0, 0,        0,      0],
                    [0, 2*ψ(2,2), 0,      0],
                    [0,  -2*φ(2), 4*φ(2), 0],
            ]
            b = [
                    [
                    0, 
                    0,
                    4*φ(2) - 8*φ(3), 
                    -φ(2) +  4*φ(3)
                    ],
            ]
            
            a, b = gen_first_col_exp(a,b,ci,φ)
            
            
        case "lawson2a_2s": # based on midpoint rule, stiff order 1 https://cds.cern.ch/record/848126/files/cer-002531460.pdf
            c1,c2 = 0,1/2
            ci = [c1, c2]
            φ = Phi(h, ci, use_analytic_solution)
            
            a2_1 = c2 * φ(0,2)
            b2 = φ(0,2)
            b1 = 0

            a = [
                    [0,0],
                    [a2_1, 0],
            ]
            b = [
                    [b1, b2],
            ]

        case "lawson2b_2s": # based on trapezoidal rule, stiff order 1 https://cds.cern.ch/record/848126/files/cer-002531460.pdf
            c1,c2 = 0,1
            ci = [c1, c2]
            φ = Phi(h, ci, use_analytic_solution)
            
            a2_1 = φ(0)
            b2 = 1/2
            b1 = (1/2)*φ(0)

            a = [
                    [0,0],
                    [a2_1, 0],
            ]
            b = [
                    [b1, b2],
            ]


        case "lawson4_4s": 
            c1,c2,c3,c4 = 0, 1/2, 1/2, 1
            ci = [c1,c2,c3,c4]
            φ = Phi(h, ci, use_analytic_solution)
            
            a2_1 = c2 * φ(0,2)
            a3_2 = 1/2
            a4_3 = φ(0,2)
            
            b1 = (1/6) * φ(0)
            b2 = (1/3) * φ(0,2)
            b3 = (1/3) * φ(0,2)
            b4 = 1/6

            a = [
                    [0,    0,    0,    0],
                    [a2_1, 0,    0,    0],
                    [0,    a3_2, 0,    0],
                    [0,    0,    a4_3, 0],
            ]
            b = [
                    [b1,b2,b3,b4],
            ]

        case "lawson41-gen_4s": # GenLawson4 https://ora.ox.ac.uk/objects/uuid:cc001282-4285-4ca2-ad06-31787b540c61/files/m611df1a355ca243beb09824b70e5e774
            c1,c2,c3,c4 = 0, 1/2, 1/2, 1
            ci = [c1,c2,c3,c4]
            φ = Phi(h, ci, use_analytic_solution)
            ψ = φ.psi


            a3_2 = 1/2
            a4_3 = ψ(0,2)
            
            b2 = (1/3) * ψ(0,2)
            b3 = (1/3) * ψ(0,2)
            b4 = 1/6

            a = [
                    [0, 0,        0, 0],
                    [0, 0,          0,        0],
                    [0, a3_2, 0,        0],
                    [0, 0, a4_3, 0],
            ]
            b = [
                    [0,
                    b2,
                    b3,
                    b4,],
            ]

            a, b = gen_first_col_exp(a,b,ci,φ)

        case "lawson41-gen-mod_4s": # GenLawson4 https://ora.ox.ac.uk/objects/uuid:cc001282-4285-4ca2-ad06-31787b540c61/files/m611df1a355ca243beb09824b70e5e774
            c1,c2,c3,c4 = 0, 1/2, 1/2, 1
            ci = [c1,c2,c3,c4]
            φ = Phi(h, ci, use_analytic_solution)
            ψ = φ.psi


            a3_2 = 1/2
            a4_3 = ψ(0,2)
            
            b2 = (1/3) * ψ(0,2)
            b3 = (1/3) * ψ(0,2)
            b4 = φ(2) - (1/3)*ψ(0,2)

            a = [
                    [0, 0,        0, 0],
                    [0, 0,          0,        0],
                    [0, a3_2, 0,        0],
                    [0, 0, a4_3, 0],
            ]
            b = [
                    [0,
                    b2,
                    b3,
                    b4,],
            ]

            a, b = gen_first_col_exp(a,b,ci,φ)



        case "lawson42-gen-mod_1h4s": # ModGenLawson42 https://ora.ox.ac.uk/objects/uuid:cc001282-4285-4ca2-ad06-31787b540c61/files/m611df1a355ca243beb09824b70e5e774

            c1, c2, c3, c4 = 0, 1/2, 1/2, 1
            ci = [c1, c2, c3, c4]
            φ = Phi(h, ci, use_analytic_solution)
            ψ = φ.psi
            s1 = (torch.log(sigma / prev_sigmas[1]) / h).item()

            a3_2 = 1/2
            a4_3 = ψ(0,2)

            b2 = (1/3) * ψ(0,2)
            b3 = (1/3) * ψ(0,2)
            b4 = (2*φ(3) - s1*φ(2) - (b2 + b3)*c2*(c2 - s1)) / (1 - s1)

            u2_1 = ψ(2,2) / s1
            u3_1 = u2_1 - a3_2*c2 / s1
            u4_1 = (φ(2) - a4_3*c2) / s1
            v1 = (2*φ(3) - φ(2) - (b2 + b3)*c2*(c2 - 1)) / (s1*(s1 - 1))

            a = [
                    [0, 0,    0, 0],
                    [0, 0,    0, 0],
                    [0, a3_2, 0, 0],
                    [0, 0, a4_3, 0],
            ]
            b = [
                    [0, b2, b3, b4,],
            ]
            u = [
                    [   0, 0, 0, 0],
                    [u2_1, 0, 0, 0],
                    [u3_1, 0, 0, 0],
                    [u4_1, 0, 0, 0],
            ]
            v = [
                    [v1, 0, 0, 0,],
            ]

            a, b = gen_first_col_exp_uv(a, b, ci, u, v, φ)


        case "lawson43-gen-mod_2h4s": # ModGenLawson43 https://ora.ox.ac.uk/objects/uuid:cc001282-4285-4ca2-ad06-31787b540c61/files/m611df1a355ca243beb09824b70e5e774

            c1, c2, c3, c4 = 0, 1/2, 1/2, 1
            ci = [c1, c2, c3, c4]
            φ = Phi(h, ci, use_analytic_solution)
            ψ = φ.psi
            s1 = (torch.log(sigma / prev_sigmas[1]) / h).item()
            s2 = (torch.log(sigma / prev_sigmas[2]) / h).item()

            a3_2 = 1/2
            a4_3 = ψ(0,2)

            b2 = (1/3) * ψ(0,2)
            b3 = (1/3) * ψ(0,2)
            b4 = (6*φ(4) - 2*(s1 + s2)*φ(3) + s1*s2*φ(2) - (b2 + b3)*c2*(c2 - s1)*(c2 - s2)) / ((1 - s1)*(1 - s2))

            u2_1 = (2*ψ(3,2) - s2*ψ(2,2)) / (s1*(s1 - s2))
            u3_1 = u2_1 - a3_2*c2*(c2 - s2) / (s1*(s1 - s2))
            u4_1 = (2*φ(3) - s2*φ(2) - a4_3*c2*(c2 - s2)) / (s1*(s1 - s2))
            v1 = (6*φ(4) - 2*(1 + s2)*φ(3) + s2*φ(2) - (b2 + b3)*c2*(c2 - 1)*(c2 - s2)) / (s1*(s1 - 1)*(s1 - s2))

            u2_2 = (2*ψ(3,2) - s1*ψ(2,2)) / (s2*(s2 - s1))
            u3_2 = u2_2 - a3_2*c2*(c2 - s1) / (s2*(s2 - s1))
            u4_2 = (2*φ(3) - s1*φ(2) - a4_3*c2*(c2 - s1)) / (s2*(s2 - s1))
            v2 = (6*φ(4) - 2*(1 + s1)*φ(3) + s1*φ(2) - (b2 + b3)*c2*(c2 - 1)*(c2 - s1)) / (s2*(s2 - 1)*(s2 - s1))

            a = [
                    [0, 0,    0, 0],
                    [0, 0,    0, 0],
                    [0, a3_2, 0, 0],
                    [0, 0, a4_3, 0],
            ]
            b = [
                    [0, b2, b3, b4,],
            ]
            u = [
                    [   0,    0, 0, 0],
                    [u2_1, u2_2, 0, 0],
                    [u3_1, u3_2, 0, 0],
                    [u4_1, u4_2, 0, 0],
            ]
            v = [
                    [v1, v2, 0, 0,],
            ]

            a, b = gen_first_col_exp_uv(a, b, ci, u, v, φ)


        case "lawson44-gen-mod_3h4s": # ModGenLawson44 https://ora.ox.ac.uk/objects/uuid:cc001282-4285-4ca2-ad06-31787b540c61/files/m611df1a355ca243beb09824b70e5e774

            c1, c2, c3, c4 = 0, 1/2, 1/2, 1
            ci = [c1, c2, c3, c4]
            φ = Phi(h, ci, use_analytic_solution)
            ψ = φ.psi
            s1 = (torch.log(sigma / prev_sigmas[1]) / h).item()
            s2 = (torch.log(sigma / prev_sigmas[2]) / h).item()
            s3 = (torch.log(sigma / prev_sigmas[3]) / h).item()

            a3_2 = 1/2
            a4_3 = ψ(0,2)

            b2 = (1/3) * ψ(0,2)
            b3 = (1/3) * ψ(0,2)
            b4 = (24*φ(5) - 6*(s1 + s2 + s3)*φ(4) + 2*(s1*s2 + s1*s3 + s2*s3)*φ(3) - s1*s2*s3*φ(2) - (b2 + b3)*c2*(c2 - s1)*(c2 - s2)*(c2 - s3)) / ((1 - s1)*(1 - s2)*(1 - s3))

            u2_1 = (6*ψ(4,2) - 2*(s2 + s3)*ψ(3,2) + s2*s3*ψ(2,2)) / (s1*(s1 - s2)*(s1 - s3))
            u3_1 = u2_1 - a3_2*c2*(c2 - s2)*(c2 - s3) / (s1*(s1 - s2)*(s1 - s3))
            u4_1 = (6*φ(4) - 2*(s2 + s3)*φ(3) + s2*s3*φ(2) - a4_3*c2*(c2 - s2)*(c2 - s3)) / (s1*(s1 - s2)*(s1 - s3))
            v1 = (24*φ(5) - 6*(1 + s2 + s3)*φ(4) + 2*(s2 + s3 + s2*s3)*φ(3) - s2*s3*φ(2) - (b2 + b3)*c2*(c2 - 1)*(c2 - s2)*(c2 - s3)) / (s1*(s1 - 1)*(s1 - s2)*(s1 - s3))

            u2_2 = (6*ψ(4,2) - 2*(s1 + s3)*ψ(3,2) + s1*s3*ψ(2,2)) / (s2*(s2 - s1)*(s2 - s3))
            u3_2 = u2_2 - a3_2*c2*(c2 - s1)*(c2 - s3) / (s2*(s2 - s1)*(s2 - s3))
            u4_2 = (6*φ(4) - 2*(s1 + s3)*φ(3) + s1*s3*φ(2) - a4_3*c2*(c2 - s1)*(c2 - s3)) / (s2*(s2 - s1)*(s2 - s3))
            v2 = (24*φ(5) - 6*(1 + s1 + s3)*φ(4) + 2*(s1 + s3 + s1*s3)*φ(3) - s1*s3*φ(2) - (b2 + b3)*c2*(c2 - 1)*(c2 - s1)*(c2 - s3)) / (s2*(s2 - 1)*(s2 - s1)*(s2 - s3))

            u2_3 = (6*ψ(4,2) - 2*(s1 + s2)*ψ(3,2) + s1*s2*ψ(2,2)) / (s3*(s3 - s1)*(s3 - s2))
            u3_3 = u2_3 - a3_2*c2*(c2 - s1)*(c2 - s2) / (s3*(s3 - s1)*(s3 - s2))
            u4_3 = (6*φ(4) - 2*(s1 + s2)*φ(3) + s1*s2*φ(2) - a4_3*c2*(c2 - s1)*(c2 - s2)) / (s3*(s3 - s1)*(s3 - s2))
            v3 = (24*φ(5) - 6*(1 + s1 + s2)*φ(4) + 2*(s1 + s2 + s1*s2)*φ(3) - s1*s2*φ(2) - (b2 + b3)*c2*(c2 - 1)*(c2 - s1)*(c2 - s2)) / (s3*(s3 - 1)*(s3 - s1)*(s3 - s2))

            a = [
                    [0, 0,    0, 0],
                    [0, 0,    0, 0],
                    [0, a3_2, 0, 0],
                    [0, 0, a4_3, 0],
            ]
            b = [
                    [0, b2, b3, b4,],
            ]
            u = [
                    [   0,    0,    0, 0],
                    [u2_1, u2_2, u2_3, 0],
                    [u3_1, u3_2, u3_3, 0],
                    [u4_1, u4_2, u4_3, 0],
            ]
            v = [
                    [v1, v2, v3, 0,],
            ]

            a, b = gen_first_col_exp_uv(a, b, ci, u, v, φ)


        # !! Lawson45 is disabled !!
        # because the current implementation of multistep buffer doesn't have the four slots needed
        case "lawson45-gen-mod_4h4s": # ModGenLawson45 https://ora.ox.ac.uk/objects/uuid:cc001282-4285-4ca2-ad06-31787b540c61/files/m611df1a355ca243beb09824b70e5e774

            c1, c2, c3, c4 = 0, 1/2, 1/2, 1
            ci = [c1, c2, c3, c4]
            φ = Phi(h, ci, use_analytic_solution)
            ψ = φ.psi
            s1 = (torch.log(sigma / prev_sigmas[1]) / h).item()
            s2 = (torch.log(sigma / prev_sigmas[2]) / h).item()
            s3 = (torch.log(sigma / prev_sigmas[3]) / h).item()
            s4 = (torch.log(sigma / prev_sigmas[4]) / h).item()

            a3_2 = 1/2
            a4_3 = ψ(0,2)

            b2 = (1/3) * ψ(0,2)
            b3 = (1/3) * ψ(0,2)
            b4 = (120*φ(6) - 24*(s1 + s2 + s3 + s4)*φ(5) + 6*(s1*s2 + s1*s3 + s1*s4 + s2*s3 + s2*s4 + s3*s4)*φ(4) - 2*(s1*s2*s3 + s1*s2*s4 + s1*s3*s4 + s2*s3*s4)*φ(3) + s1*s2*s3*s4*φ(2) - (b2 + b3)*c2*(c2 - s1)*(c2 - s2)*(c2 - s3)*(c2 - s4)) / ((1 - s1)*(1 - s2)*(1 - s3)*(1 - s4))

            u2_1 = (24*ψ(5,2) - 6*(s2 + s3 + s4)*ψ(4,2) + 2*(s2*s3 + s2*s4 + s3*s4)*ψ(3,2) - s2*s3*s4*ψ(2,2)) / (s1*(s1 - s2)*(s1 - s3)*(s1 - s4))
            u3_1 = u2_1 - a3_2*c2*(c2 - s2)*(c2 - s3)*(c2 - s4) / (s1*(s1 - s2)*(s1 - s3)*(s1 - s4))
            u4_1 = (24*φ(5) - 6*(s2 + s3 + s4)*φ(4) + 2*(s2*s3 + s2*s4 + s3*s4)*φ(3) - s2*s3*s4*φ(2) - a4_3*c2*(c2 - s2)*(c2 - s3)*(c2 - s4)) / (s1*(s1 - s2)*(s1 - s3)*(s1 - s4))
            v1 = (120*φ(6) - 24*(1 + s2 + s3 + s4)*φ(5) + 6*(s2 + s3 + s4 + s2*s3 + s2*s4 + s3*s4)*φ(4) - 2*(s2*s3 + s2*s4 + s3*s4 + s2*s3*s4)*φ(3) + s2*s3*s4*φ(2) - (b2 + b3)*c2*(c2 - 1)*(c2 - s2)*(c2 - s3)*(c2 - s4)) / (s1*(s1 - 1)*(s1 - s2)*(s1 - s3)*(s1 - s4))

            u2_2 = (24*ψ(5,2) - 6*(s1 + s3 + s4)*ψ(4,2) + 2*(s1*s3 + s1*s4 + s3*s4)*ψ(3,2) - s1*s3*s4*ψ(2,2)) / (s2*(s2 - s1)*(s2 - s3)*(s2 - s4))
            u3_2 = u2_2 - a3_2*c2*(c2 - s1)*(c2 - s3)*(c2 - s4) / (s2*(s2 - s1)*(s2 - s3)*(s2 - s4))
            u4_2 = (24*φ(5) - 6*(s1 + s3 + s4)*φ(4) + 2*(s1*s3 + s1*s4 + s3*s4)*φ(3) - s1*s3*s4*φ(2) - a4_3*c2*(c2 - s1)*(c2 - s3)*(c2 - s4)) / (s2*(s2 - s1)*(s2 - s3)*(s2 - s4))
            v2 = (120*φ(6) - 24*(1 + s1 + s3 + s4)*φ(5) + 6*(s1 + s3 + s4 + s1*s3 + s1*s4 + s3*s4)*φ(4) - 2*(s1*s3 + s1*s4 + s3*s4 + s1*s3*s4)*φ(3) + s1*s3*s4*φ(2) - (b2 + b3)*c2*(c2 - 1)*(c2 - s1)*(c2 - s3)*(c2 - s4)) / (s2*(s2 - 1)*(s2 - s1)*(s2 - s3)*(s2 - s4))

            u2_3 = (24*ψ(5,2) - 6*(s1 + s2 + s4)*ψ(4,2) + 2*(s1*s2 + s1*s4 + s2*s4)*ψ(3,2) - s1*s2*s4*ψ(2,2)) / (s3*(s3 - s1)*(s3 - s2)*(s3 - s4))
            u3_3 = u2_3 - a3_2*c2*(c2 - s1)*(c2 - s2)*(c2 - s4) / (s3*(s3 - s1)*(s3 - s2)*(s3 - s4))
            u4_3 = (24*φ(5) - 6*(s1 + s2 + s4)*φ(4) + 2*(s1*s2 + s1*s4 + s2*s4)*φ(3) - s1*s2*s4*φ(2) - a4_3*c2*(c2 - s1)*(c2 - s2)*(c2 - s4)) / (s3*(s3 - s1)*(s3 - s2)*(s3 - s4))
            v3 = (120*φ(6) - 24*(1 + s1 + s2 + s4)*φ(5) + 6*(s1 + s2 + s4 + s1*s2 + s1*s4 + s2*s4)*φ(4) - 2*(s1*s2 + s1*s4 + s2*s4 + s1*s2*s4)*φ(3) + s1*s2*s4*φ(2) - (b2 + b3)*c2*(c2 - 1)*(c2 - s1)*(c2 - s2)*(c2 - s4)) / (s3*(s3 - 1)*(s3 - s1)*(s3 - s2)*(s3 - s4))

            u2_4 = (24*ψ(5,2) - 6*(s1 + s2 + s3)*ψ(4,2) + 2*(s1*s2 + s1*s3 + s2*s3)*ψ(3,2) - s1*s2*s3*ψ(2,2)) / (s4*(s4 - s1)*(s4 - s2)*(s4 - s3))
            u3_4 = u2_4 - a3_2*c2*(c2 - s1)*(c2 - s2)*(c2 - s3) / (s4*(s4 - s1)*(s4 - s2)*(s4 - s3))
            u4_4 = (24*φ(5) - 6*(s1 + s2 + s3)*φ(4) + 2*(s1*s2 + s1*s3 + s2*s3)*φ(3) - s1*s2*s3*φ(2) - a4_3*c2*(c2 - s1)*(c2 - s2)*(c2 - s3)) / (s4*(s4 - s1)*(s4 - s2)*(s4 - s3))
            v4 = (120*φ(6) - 24*(1 + s1 + s2 + s3)*φ(5) + 6*(s1 + s2 + s3 + s1*s2 + s1*s3 + s2*s3)*φ(4) - 2*(s1*s2 + s1*s3 + s2*s3 + s1*s2*s3)*φ(3) + s1*s2*s3*φ(2) - (b2 + b3)*c2*(c2 - 1)*(c2 - s1)*(c2 - s2)*(c2 - s3)) / (s4*(s4 - 1)*(s4 - s1)*(s4 - s2)*(s4 - s3))

            a = [
                    [0, 0,    0, 0],
                    [0, 0,    0, 0],
                    [0, a3_2, 0, 0],
                    [0, 0, a4_3, 0],
            ]
            b = [
                    [0, b2, b3, b4,],
            ]
            u = [
                    [   0,    0,    0,    0],
                    [u2_1, u2_2, u2_3, u2_4],
                    [u3_1, u3_2, u3_3, u3_4],
                    [u4_1, u4_2, u4_3, u4_4],
            ]
            v = [
                    [v1, v2, v3, v4,],
            ]

            a, b = gen_first_col_exp_uv(a, b, ci, u, v, φ)


        case "etdrk2_2s": # https://arxiv.org/pdf/2402.15142v1
            c1,c2 = 0, 1
            ci = [c1,c2]
            φ = Phi(h, ci, use_analytic_solution)   
            
            a = [
                    [0, 0],
                    [φ(1), 0],
            ]
            b = [
                    [φ(1)-φ(2), φ(2)],
            ]

        case "etdrk3_a_3s": #non-monotonic # https://arxiv.org/pdf/2402.15142v1
            c1,c2,c3 = 0, 1, 2/3
            ci = [c1,c2,c3]
            φ = Phi(h, ci, use_analytic_solution)   
            
            a2_1 = c2*φ(1)
            a3_2 = (4/9)*φ(2,3)
            a3_1 = c3*φ(1,3) - a3_2
            
            b2 = φ(2) - (1/2)*φ(1)
            b3 = (3/4) * φ(1)
            b1 = φ(1) - b2 - b3 
            
            a = [
                    [0, 0, 0],
                    [a2_1, 0, 0],
                    [a3_1, a3_2, 0 ]
            ]
            b = [
                    [b1, b2, b3],
            ]

        case "etdrk3_b_3s": # https://arxiv.org/pdf/2402.15142v1
            c1,c2,c3 = 0, 4/9, 2/3
            ci = [c1,c2,c3]
            φ = Phi(h, ci, use_analytic_solution)   
            
            a2_1 = c2*φ(1,2)
            a3_2 = φ(2,3)
            a3_1 = c3*φ(1,3) - a3_2
            
            b2 = 0
            b3 = (3/2) * φ(2)
            b1 = φ(1) - b2 - b3 
            
            a = [
                    [0, 0, 0],
                    [a2_1, 0, 0],
                    [a3_1, a3_2, 0 ]
            ]
            b = [
                    [b1, b2, b3],
            ]

        case "etdrk4_4s": # https://ora.ox.ac.uk/objects/uuid:cc001282-4285-4ca2-ad06-31787b540c61/files/m611df1a355ca243beb09824b70e5e774
            c1,c2,c3,c4 = 0, 1/2, 1/2, 1
            ci = [c1,c2,c3,c4]
            φ = Phi(h, ci, use_analytic_solution)
            ψ = φ.psi
            
            a3_2 =   ψ(1,2)
            a4_3 = 2*ψ(1,2)

            b2 = 2*φ(2) - 4*φ(3)
            b3 = 2*φ(2) - 4*φ(3)
            b4 =  -φ(2) + 4*φ(3)

            a = [
                    [0, 0,0,0],
                    [0, 0,0,0],
                    [0, a3_2,0,0],
                    [0, 0, a4_3,0],
            ]
            b = [
                    [0, b2, b3, b4],
            ]

            a, b = gen_first_col_exp(a,b,ci,φ)


        case "etdrk4_4s_alt": # pg 70 col 1 computed with (4.9) https://ora.ox.ac.uk/objects/uuid:cc001282-4285-4ca2-ad06-31787b540c61/files/m611df1a355ca243beb09824b70e5e774
            c1,c2,c3,c4 = 0, 1/2, 1/2, 1
            ci = [c1,c2,c3,c4]
            φ = Phi(h, ci, use_analytic_solution)
            ψ = φ.psi
            
            a2_1 = ψ(1,2)  #unsure about this, looks bad and is pretty different from col #1 implementations for everything else except the other 4s alt and 5s ostermann??? from the link
            a3_1 = 0
            a4_1 = φ(1) - 2*ψ(1,2)
            
            a3_2 =   ψ(1,2)
            a4_3 = 2*ψ(1,2)

            b1 = φ(1) - 3*φ(2) + 4*φ(3)
            b2 = 2*φ(2) - 4*φ(3)
            b3 = 2*φ(2) - 4*φ(3)
            b4 =  -φ(2) + 4*φ(3)

            a = [
                    [   0, 0,      0,0],
                    [a2_1, 0,      0,0],
                    [a3_1, a3_2,   0,0],
                    [a4_1, 0,   a4_3,0],
            ]
            b = [
                    [b1, b2, b3, b4],
            ]

            #a, b = gen_first_col_exp(a,b,ci,φ)

            
        case "dpmpp_2s":
            c2 = float(get_extra_options_kv("c2", str(c2), extra_options))
            
            ci = [0,c2]
            φ = Phi(h, ci, use_analytic_solution)
            
            b2 = (1/(2*c2)) * φ(1)

            a = [
                    [0, 0],
                    [0, 0],
            ]
            b = [
                    [0, b2],
            ]
            
            a, b = gen_first_col_exp(a,b,ci,φ)
            
        case "dpmpp_sde_2s":
            c2 = 1.0 #hardcoded to 1.0 to more closely emulate the configuration for k-diffusion's implementation
            
            ci = [0,c2]
            φ = Phi(h, ci, use_analytic_solution)
            
            b2 = (1/(2*c2)) * φ(1)

            a = [
                    [0, 0],
                    [0, 0],
            ]
            b = [
                    [0, b2],
            ]
            
            a, b = gen_first_col_exp(a,b,ci,φ)

        case "dpmpp_3s":
            if multistep_stages == 0:
                c2, c3 = 1/3, 2/3
            c2 = float(get_extra_options_kv("c2", str(c2), extra_options))
            c3 = float(get_extra_options_kv("c3", str(c3), extra_options))
            
            ci = [0,c2,c3]
            φ = Phi(h, ci, use_analytic_solution)   
            
            a3_2 = (c3**2 / c2) * φ(2,3)
            b3 = (1/c3) * φ(2)

            a = [
                    [0, 0, 0],
                    [0, 0, 0],
                    [0, a3_2, 0],  
            ]
            b = [
                    [0, 0, b3],
            ]
            
            a, b = gen_first_col_exp(a,b,ci,φ)
            
        case "res_5s": #non-monotonic #4th order
                
            c1, c2, c3, c4, c5 = 0, 1/2, 1/2, 1, 1/2
            ci = [c1,c2,c3,c4,c5]
            φ = Phi(h, ci, use_analytic_solution)   

            a3_2 = φ(2,3)
            a4_2 = φ(2,4)
            a5_2 = (1/2)*φ(2,5) - φ(3,4) + (1/4)*φ(2,4) - (1/2)*φ(3,5)
            
            a4_3 = a4_2
            a5_3 = a5_2
            
            a5_4 = (1/4)*φ(2,5) - a5_2
            
            b4 = -φ(2) + 4*φ(3)
            b5 = 4*φ(2) - 8*φ(3)
            
            a = [
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0],
                    [0, a3_2, 0, 0, 0],
                    [0, a4_2, a4_3, 0, 0],
                    [0, a5_2, a5_3, a5_4, 0],
            ]
            b = [
                    [0, 0, 0, b4, b5],
            ]
            
            a, b = gen_first_col_exp(a,b,ci,φ)
            
        case "res_5s_hochbruck-ostermann": #non-monotonic #4th order
                
            c1, c2, c3, c4, c5 = 0, 1/2, 1/2, 1, 1/2
            ci = [c1,c2,c3,c4,c5]
            φ = Phi(h, ci, use_analytic_solution)   
            ψ = φ.psi
            
            a3_2 = 4*ψ(2,2)
            a4_2 = φ(2)
            a5_2 = (1/4)*φ(2) - φ(3) + 2*ψ(2,2) - 4*ψ(3,2)
            
            a4_3 = φ(2)
            a5_3 = a5_2
            
            a5_4 = ψ(2,2) - a5_2
            
            b4 =  -φ(2) + 4*φ(3)
            b5 = 4*φ(2) - 8*φ(3)

            a = [
                    [0, 0   , 0   , 0   , 0],
                    [0, 0   , 0   , 0   , 0],
                    [0, a3_2, 0   , 0   , 0],
                    [0, a4_2, a4_3, 0   , 0],
                    [0, a5_2, a5_3, a5_4, 0],
            ]
            b = [
                    [0, 0, 0, b4, b5],
            ]
            
            a, b = gen_first_col_exp(a,b,ci,φ)

            
        case "res_6s": #non-monotonic #4th order
                
            c1, c2, c3, c4, c5, c6 = 0, 1/2, 1/2, 1/3, 1/3, 5/6
            ci = [c1, c2, c3, c4, c5, c6]
            φ = Phi(h, ci, use_analytic_solution)
            
            a2_1 = c2 * φ(1,2)
            
            a3_1 = 0
            a3_2 = (c3**2 / c2) * φ(2,3)
            
            a4_1 = 0
            a4_2 = (c4**2 / c2) * φ(2,4)
            a4_3 = (c4**2 * φ(2,4) - a4_2 * c2) / c3
            
            a5_1 = 0
            a5_2 = 0 #zero
            a5_3 = (-c4 * c5**2 * φ(2,5) + 2*c5**3 * φ(3,5))   /   (c3 * (c3 - c4))
            a5_4 = (-c3 * c5**2 * φ(2,5) + 2*c5**3 * φ(3,5))   /   (c4 * (c4 - c3))
            
            a6_1 = 0
            a6_2 = 0 #zero
            a6_3 = (-c4 * c6**2 * φ(2,6) + 2*c6**3 * φ(3,6))   /   (c3 * (c3 - c4))
            a6_4 = (-c3 * c6**2 * φ(2,6) + 2*c6**3 * φ(3,6))   /   (c4 * (c4 - c3))
            a6_5 = (c6**2 * φ(2,6) - a6_3*c3 - a6_4*c4)   /   c5
            #a6_5_alt = (2*c6**3 * φ(3,6) - a6_3*c3**2 - a6_4*c4**2)   /   c5**2
                    
            b1 = 0
            b2 = 0
            b3 = 0
            b4 = 0
            b5 = (-c6*φ(2) + 2*φ(3)) / (c5 * (c5 - c6))
            b6 = (-c5*φ(2) + 2*φ(3)) / (c6 * (c6 - c5))

            a = [
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, a3_2, 0, 0, 0, 0],
                    [0, a4_2, a4_3, 0, 0, 0],
                    [0, a5_2, a5_3, a5_4, 0, 0],
                    [0, a6_2, a6_3, a6_4, a6_5, 0],
            ]
            b = [
                    [0, b2, b3, b4, b5, b6],
            ]
            
            a, b = gen_first_col_exp(a,b,ci,φ)

        case "res_8s": #non-monotonic # EXPRK5S8 https://ora.ox.ac.uk/objects/uuid:cc001282-4285-4ca2-ad06-31787b540c61/files/m611df1a355ca243beb09824b70e5e774
                
            c1, c2, c3, c4, c5, c6, c7, c8 = 0, 1/2, 1/2, 1/4,    1/2, 1/5, 2/3, 1
            ci = [c1, c2, c3, c4, c5, c6, c7, c8]
            #φ = Phi(h, ci, analytic_solution=use_analytic_solution)
            
            ci = [mpf(c_val) for c_val in ci]
            c1, c2, c3, c4, c5, c6, c7, c8 = [c_val for c_val in ci]

            φ = Phi(mpf(h.item()), ci, analytic_solution=use_analytic_solution)
            ψ = φ.psi
            
            a3_2 = 2*ψ(2,2)
            
            a4_3 = 2*ψ(2,4)

            a5_3 = -2*ψ(2,2) + 16*ψ(3,2)
            a5_4 =  8*ψ(2,2) - 32*ψ(3,2)
            
            a6_4 =  8*ψ(2,6) - 32*ψ(3,6)
            a6_5 = -2*ψ(2,6) + 16*ψ(3,6)
            
            a7_4 = (-125/162)  * a6_4
            a7_5 =  (125/1944) * a6_4 -  (4/3) * ψ(2,7) +  (40/3)*ψ(3,7)
            a7_6 = (3125/3888) * a6_4 + (25/3) * ψ(2,7) - (100/3)*ψ(3,7)
            
            Φ = (5/32)*a6_4 - (25/28)*ψ(2,6) + (81/175)*ψ(2,7) - (162/25)*ψ(3,7) + (150/7)*ψ(4,6) + (972/35)*ψ(4,7) + 6*φ(4)
            
            a8_5 =  -(16/3)*φ(2) + (208/3)*φ(3) -      40*Φ
            a8_6 = (250/21)*φ(2) - (250/3)*φ(3) + (250/7)*Φ
            a8_7 =  (27/14)*φ(2) -      27*φ(3) + (135/7)*Φ
            
            b6 = (125/14)*φ(2) - (625/14)*φ(3) + (1125/14)*φ(4)
            b7 = (-27/14)*φ(2) + (162/7) *φ(3) -  (405/7) *φ(4)
            b8 =   (1/2) *φ(2) -  (13/2) *φ(3) +   (45/2) *φ(4)
            
            b1   =    φ(1)   - b6 - b7 - b8
            
            a = [
                    [0 , 0   , 0   , 0   , 0   , 0   , 0   , 0],
                    [0 , 0   , 0   , 0   , 0   , 0   , 0   , 0],
                    
                    [0 , a3_2, 0   , 0   , 0   , 0   , 0   , 0],
                    [0 , 0   , a4_3, 0   , 0   , 0   , 0   , 0],
                    
                    [0 , 0   , a5_3, a5_4, 0   , 0   , 0   , 0],
                    [0 , 0   , 0   , a6_4, a6_5, 0   , 0   , 0],
                    
                    [0 , 0   , 0   , a7_4, a7_5, a7_6, 0   , 0],
                    [0 , 0   , 0   , 0   , a8_5, a8_6, a8_7, 0],
            ]
            b = [
                    [0, 0, 0, 0, 0, b6, b7, b8],
            ]
            
            a, b = gen_first_col_exp(a,b,ci,φ)

            a = [[float(val) for val in row] for row in a]
            b = [[float(val) for val in row] for row in b]
            ci = [c1, c2, c3, c4, c5, c6, c7, c8]



        case "res_10s":
                
            c1, c2, c3, c4, c5, c6, c7, c8, c9, c10 = 0, 1/2, 1/2, 1/3, 1/2,     1/3, 1/4, 3/10, 3/4, 1
            ci = [c1, c2, c3, c4, c5, c6, c7, c8, c9, c10]
            #φ = Phi(h, ci, analytic_solution=use_analytic_solution)
            
            ci = [mpf(c_val) for c_val in ci]
            c1, c2, c3, c4, c5, c6, c7, c8, c9, c10 = [c_val for c_val in ci]

            φ = Phi(mpf(h.item()), ci, analytic_solution=use_analytic_solution)

            a3_2 = (c3**2 / c2) * φ(2,3)
            a4_2 = (c4**2 / c2) * φ(2,4)
                        
            b8 =  (c9*c10*φ(2) - 2*(c9+c10)*φ(3) + 6*φ(4))   /   (c8 * (c8-c9) * (c8-c10))
            b9 =  (c8*c10*φ(2) - 2*(c8+c10)*φ(3) + 6*φ(4))   /   (c9 * (c9-c8) * (c9-c10))
            
            b10 = (c8*c9*φ(2)  - 2*(c8+c9) *φ(3) + 6*φ(4))   /   (c10 * (c10-c8) * (c10-c9))
            
            a = [
                    [0, 0, 0, 0, 0,      0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0,      0, 0, 0, 0, 0],
                    [0, a3_2, 0, 0, 0,      0, 0, 0, 0, 0],
                    [0, a4_2, 0, 0, 0,      0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0,      0, 0, 0, 0, 0],
                    
                    [0, 0, 0, 0, 0,      0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0,      0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0,      0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0,      0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0,      0, 0, 0, 0, 0],
            ]
            b = [
                    [0, 0, 0, 0, 0,      0, 0, b8, b9, b10],
            ]
            
            # a5_3, a5_4
            # a6_3, a6_4
            # a7_3, a7_4
            for i in range(5, 8): # i=5,6,7   j,k ∈ {3, 4}, j != k
                jk = [(3, 4), (4, 3)]
                jk = list(permutations([3, 4], 2)) 
                for j,k in jk:
                    a[i-1][j-1] = (-ci[i-1]**2 * ci[k-1] * φ(2,i)    +   2*ci[i-1]**3 * φ(3,i))   /   (ci[j-1] * (ci[j-1] - ci[k-1]))
                
            for i in range(8, 11): # i=8,9,10   j,k,l ∈ {5, 6, 7}, j != k != l      [    (5, 6, 7), (5, 7, 6),    (6, 5, 7), (6, 7, 5),    (7, 5, 6), (7, 6, 5)]    6 total coeff
                jkl = list(permutations([5, 6, 7], 3)) 
                for j,k,l in jkl:
                    a[i-1][j-1] = (ci[i-1]**2 * ci[k-1] * ci[l-1] * φ(2,i)   -   2*ci[i-1]**3 * (ci[k-1] + ci[l-1]) * φ(3,i)   +   6*ci[i-1]**4 * φ(4,i))    /    (ci[j-1] * (ci[j-1] - ci[k-1]) * (ci[j-1] - ci[l-1]))
            
            gen_first_col_exp(a, b, ci, φ)
            
            a = [[float(val) for val in row] for row in a]
            b = [[float(val) for val in row] for row in b]
            c1, c2, c3, c4, c5, c6, c7, c8, c9, c10 = 0, 1/2, 1/2, 1/3, 1/2,     1/3, 1/4, 3/10, 3/4, 1
            ci = [c1, c2, c3, c4, c5, c6, c7, c8, c9, c10]
            

        case "res_15s":
                
            c1,c2,c3,c4,c5,c6,c7,c8,c9,c10,c11,c12,c13,c14,c15 = 0, 1/2, 1/2, 1/3, 1/2,    1/5, 1/4, 18/25, 1/3, 3/10,    1/6, 90/103, 1/3, 3/10, 1/5
            c1 = 0
            c2 = c3 = c5 = 1/2
            c4 = c9 = c13 = 1/3
            c6 = c15 = 1/5
            c7 = 1/4
            c8 = 18/25
            c10 = c14 = 3/10
            c11 = 1/6
            c12 = 90/103
            c15 = 1/5
            ci = [c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15]
            ci = [mpf(c_val) for c_val in ci]

            φ = Phi(mpf(h.item()), ci, analytic_solution=use_analytic_solution)

            a = [[mpf(0) for _ in range(15)] for _ in range(15)]
            b = [[mpf(0) for _ in range(15)]]

            for i in range(3, 5): # i=3,4     j=2
                j=2
                a[i-1][j-1] = (ci[i-1]**2 / ci[j-1]) * φ(j,i)
            
            
            for i in range(5, 8): # i=5,6,7   j,k ∈ {3, 4}, j != k
                jk = list(permutations([3, 4], 2)) 
                for j,k in jk:
                    a[i-1][j-1] = (-ci[i-1]**2 * ci[k-1] * φ(2,i)    +   2*ci[i-1]**3 * φ(3,i))   /   prod_diff(ci[j-1], ci[k-1])

            for i in range(8, 12): # i=8,9,10,11  j,k,l ∈ {5, 6, 7}, j != k != l      [    (5, 6, 7), (5, 7, 6),    (6, 5, 7), (6, 7, 5),    (7, 5, 6), (7, 6, 5)]    6 total coeff
                jkl = list(permutations([5, 6, 7], 3)) 
                for j,k,l in jkl:
                    a[i-1][j-1] = (ci[i-1]**2 * ci[k-1] * ci[l-1] * φ(2,i)   -   2*ci[i-1]**3 * (ci[k-1] + ci[l-1]) * φ(3,i)   +   6*ci[i-1]**4 * φ(4,i))    /    (ci[j-1] * (ci[j-1] - ci[k-1]) * (ci[j-1] - ci[l-1]))

            for i in range(12,16): # i=12,13,14,15
                jkld = list(permutations([8,9,10,11], 4)) 
                for j,k,l,d in jkld:
                    numerator = -ci[i-1]**2  *  ci[d-1]*ci[k-1]*ci[l-1]  *  φ(2,i)     +     2*ci[i-1]**3  *  (ci[d-1]*ci[k-1] + ci[d-1]*ci[l-1] + ci[k-1]*ci[l-1])  *  φ(3,i)     -     6*ci[i-1]**4  *  (ci[d-1] + ci[k-1] + ci[l-1])  *  φ(4,i)     +     24*ci[i-1]**5  *  φ(5,i)
                    a[i-1][j-1] = numerator / prod_diff(ci[j-1], ci[k-1], ci[l-1], ci[d-1])

            """ijkl = list(permutations([12,13,14,15], 4)) 
            for i,j,k,l in ijkl:
                #numerator = -ci[j-1]*ci[k-1]*ci[l-1]*φ(2)   +   2*(ci[j-1]*ci[k-1]   +   ci[j-1]*ci[l-1]   +   ci[k-1]*ci[l-1])*φ(3)   -   6*(ci[j-1] + ci[k-1]   +   ci[l-1])*φ(4)   +   24*φ(5)
                #b[0][i-1] = numerator / prod_diff(ci[i-1], ci[j-1], ci[k-1], ci[l-1])
                for jjj in range (2, 6): # 2,3,4,5
                    b[0][i-1] += mu_numerator(jjj, ci[j-1], ci[i-1], ci[k-1], ci[l-1]) * φ(jjj) 
                b[0][i-1] /= prod_diff(ci[i-1], ci[j-1], ci[k-1], ci[l-1])"""
                    
            ijkl = list(permutations([12,13,14,15], 4)) 
            for i,j,k,l in ijkl:
                numerator = 0
                for jjj in range(2, 6):  # 2, 3, 4, 5
                    numerator += mu_numerator(jjj, ci[j-1], ci[i-1], ci[k-1], ci[l-1]) * φ(jjj)
                #print(i,j,k,l)

                b[0][i-1] = numerator / prod_diff(ci[i-1], ci[j-1], ci[k-1], ci[l-1])
            
            
            ijkl = list(permutations([12, 13, 14, 15], 4))
            selected_permutations = {} 
            sign = 1  

            for i in range(12, 16):
                results = []
                for j, k, l, d in ijkl:
                    if i != j and i != k and i != l and i != d:
                        numerator = 0
                        for jjj in range(2, 6):  # 2, 3, 4, 5
                            numerator += mu_numerator(jjj, ci[j-1], ci[i-1], ci[k-1], ci[l-1]) * φ(jjj)
                        theta_value = numerator / prod_diff(ci[i-1], ci[j-1], ci[k-1], ci[l-1])
                        results.append((theta_value, (i, j, k, l, d)))

                results.sort(key=lambda x: abs(x[0]))

                for theta_value, permutation in results:
                    if sign == 1 and theta_value > 0:
                        selected_permutations[i] = (theta_value, permutation)
                        sign *= -1  
                        break
                    elif sign == -1 and theta_value < 0:  
                        selected_permutations[i] = (theta_value, permutation)
                        sign *= -1 
                        break

            for i in range(12, 16):
                if i in selected_permutations:
                    theta_value, (i, j, k, l, d) = selected_permutations[i]
                    b[0][i-1] = theta_value  
                    
            for i in selected_permutations:
                theta_value, permutation = selected_permutations[i]
                #print(f"i={i}")
                #print(f"  Selected Theta: {theta_value:.6f}, Permutation: {permutation}")
            
            
            gen_first_col_exp(a, b, ci, φ)

            a = [[float(val) for val in row] for row in a]
            b = [[float(val) for val in row] for row in b]
            ci = [c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15]
            

        case "res_16s": # ExpRK6s16, Luan and Alhsmy, arXiv 2311.08600, sixth order with every stiff order condition in the strong form
                
            c1 = 0
            c2 = c3 = c5 = c8 = c12 = 1/2
            c4 = c11 = c15 = 1/3
            c6 = c9 = c13 = 1/5
            c7 = c10 = c14 = 1/4
            c16 = 1
            ci = [c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15, c16]
            ci = [mpf(c_val) for c_val in ci]
            φ = Phi(mpf(h.item()), ci, analytic_solution=use_analytic_solution)
            
            a3_2 = (1/2) * φ(2,3)

            a = [[mpf(0) for _ in range(16)] for _ in range(16)]
            b = [[mpf(0) for _ in range(16)]]

            for i in range(3, 5): # i=3,4     j=2
                j=2
                a[i-1][j-1] = (ci[i-1]**2 / ci[j-1]) * φ(j,i)
            
            for i in range(5, 8): # i=5,6,7   j,k ∈ {3, 4}, j != k
                jk = list(permutations([3, 4], 2)) 
                for j,k in jk:
                    a[i-1][j-1] = (-ci[i-1]**2 * ci[k-1] * φ(2,i)    +   2*ci[i-1]**3 * φ(3,i))   /   prod_diff(ci[j-1], ci[k-1])
                    
            for i in range(8, 12): # i=8,9,10,11  j,k,l ∈ {5, 6, 7}, j != k != l      [    (5, 6, 7), (5, 7, 6),    (6, 5, 7), (6, 7, 5),    (7, 5, 6), (7, 6, 5)]    6 total coeff
                jkl = list(permutations([5, 6, 7], 3)) 
                for j,k,l in jkl:
                    a[i-1][j-1] = (ci[i-1]**2 * ci[k-1] * ci[l-1] * φ(2,i)   -   2*ci[i-1]**3 * (ci[k-1] + ci[l-1]) * φ(3,i)   +   6*ci[i-1]**4 * φ(4,i))    /    (ci[j-1] * (ci[j-1] - ci[k-1]) * (ci[j-1] - ci[l-1]))

            for i in range(12,17): # i=12,13,14,15,16
                jkld = list(permutations([8,9,10,11], 4)) 
                for j,k,l,d in jkld:
                    numerator = -ci[i-1]**2  *  ci[d-1]*ci[k-1]*ci[l-1]  *  φ(2,i)     +     2*ci[i-1]**3  *  (ci[d-1]*ci[k-1] + ci[d-1]*ci[l-1] + ci[k-1]*ci[l-1])  *  φ(3,i)     -     6*ci[i-1]**4  *  (ci[d-1] + ci[k-1] + ci[l-1])  *  φ(4,i)     +     24*ci[i-1]**5  *  φ(5,i)
                    a[i-1][j-1] = numerator / prod_diff(ci[j-1], ci[k-1], ci[l-1], ci[d-1])
            
            # Final weights of ExpRK6s16 (Luan and Alhsmy, arXiv 2311.08600, the strong form of the
            # scheme whose weak form is res_15s). The update combines stages 12 to 16, at nodes 1/2,
            # 1/5, 1/4, 1/3 and 1, and the stiff order conditions on the weights read
            #     sum_i b_i c_i^(k-1) / (k-1)! = phi_k(-h)   for k = 2 to 6,
            # five conditions on five weights, so the weights are the unique solution of that linear
            # system (the paper's theta formulas are this solution in closed form), and b_1 follows
            # from the k = 1 condition in gen_first_col_exp below. To re-verify: the five residuals
            # above are zero at any h, and the stiff order check in the dev notes reports order 6.
            # Derived with the assistance of Claude Fable 5.1.
            weight_nodes = ci[11:16]
            weight_conditions = mp.matrix([[c ** (k - 1) / factorial(k - 1) for c in weight_nodes] for k in range(2, 7)])
            weight_targets = mp.matrix([φ(k) for k in range(2, 7)])
            weight_values = mp.lu_solve(weight_conditions, weight_targets)
            for stage, weight in zip(range(11, 16), weight_values):
                b[0][stage] = weight

            gen_first_col_exp(a, b, ci, φ)

            a = [[float(val) for val in row] for row in a]
            b = [[float(val) for val in row] for row in b]
            ci = [c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15, c16]
            
        case "irk_exp_diag_2s":
            c1 = 1/3
            c2 = 2/3
            c1 = float(get_extra_options_kv("c1", str(c1), extra_options))
            c2 = float(get_extra_options_kv("c2", str(c2), extra_options))

            ci = [c1, c2]
            φ = Phi(h, ci, use_analytic_solution)

            # Exponential SDIRK with nodes c1, c2 and one diagonal. In the stage form
            # x_i = x_0 + h sum_j a_ij (D_j - x_0), row i must sum to c_i phi_1(-c_i h) so that
            # x_0 keeps e^(-c_i h); the diagonal is exponential Euler at c1 and the off-diagonal
            # entry is the remainder of row 2. The weights are the exponential collocation
            # weights for the two nodes, b_i = integral_0^1 e^(-h(1-t)) l_i(t) dt with l_i the
            # Lagrange basis, in closed form through phi_1(-h) and phi_2(-h). Checks: b1 + b2 =
            # phi_1(-h), b1 c1 + b2 c2 = phi_2(-h) (stiff order 2), c1 = 0 gives the res_2s
            # weights. The original entries carried the same forms with one exponent sign
            # flipped in a2_1 and a factor e^((1-c_i) h) on b_i. Derived by Claude, 2026-10-29.
            lam  = c1 * φ(1,1)
            a2_1 = c2 * φ(1,2) - lam
            b1   = (φ(2) - c2 * φ(1)) / (c1 - c2)
            b2   = (φ(2) - c1 * φ(1)) / (c2 - c1)

            a = [
                    [lam, 0],
                    [a2_1, lam],
            ]
            b = [
                    [b1, b2],
            ]

    ci = ci[:]
    #if rk_type.startswith("lob") == False:
    ci.append(1)
    
    if EO("exp2lin_override_coeff") and is_exponential(rk_type):
        a = scale_all(a, -sigma.item())
        b = scale_all(b, -sigma.item())

    if flow_multistep and multistep_stages >= 1:
        # The tableau above was built on the flow clock. It is the sampler run on y = x / (1 - sigma), whose noise
        # level sigma / (1 - sigma) has -log equal to that clock:
        #     y_down = y_0 + h_flow * sum(b_j * (D_j - y_0)),   sum(b_j) * h_flow = 1 - exp(-h_flow)
        # Multiplying by (1 - sigma_down), and using (1 - sigma_down) * exp(-h_flow) / (1 - sigma) = sigma_down / sigma:
        #     x_down = x_0 + (1 - sigma_down) * h_flow * sum(b_j * (D_j - x_0))
        # (sigma and sigma_down at the latent's real noise level; their ratio is the same on a rescaled schedule.)
        # The loop computes x_0 + h_in_loop * sum(b_j * (D_j - x_0)), so each b_j is rescaled to match, and the
        # history positions go back to the loop's own scale, where they give the stored sigmas.
        # Checks: with one answer the step is ddim on both clocks; tests/test_flow_multistep_clock.py compares the
        # multistep forms with the same sampler run directly on y. Derivation by Claude, 2026-11-13.
        back_to_loop_scale = ((1 - flow_sigma_down) * h / h_in_loop).item()
        b = [[weight * back_to_loop_scale for weight in row] for row in b]
        h = h_in_loop
        if not rk_type.startswith("abnorsett"):
            ci[1] = c2_in_loop
            if multistep_stages >= 2:
                ci[2] = c3_in_loop

    history_weight_limit = EO("multistep_history_weight_limit", 8.0)
    history_stages = max(multistep_stages, hybrid_stages)
    if history_stages >= 1 and history_weight_limit > 0 and is_exponential(primary_rk_type):
        if hybrid_stages >= 1:
            history_rows = [list(row_a) + list(row_u) for row_a, row_u in zip(a, u)] + [list(b[0]) + list(v[0])]
            history_weight_size = max(sum(abs(float(weight)) for weight in row) for row in history_rows)
        else:
            history_weight_size = sum(abs(float(weight)) for weight in b[0])
        if history_weight_size > history_weight_limit:
            RESplain(f"step {step}: {primary_rk_type} history weights {history_weight_size:.2f} over {history_weight_limit}, one history point fewer", debug='debug')
            return get_rk_methods_beta(primary_rk_type, h, c1_requested, c2_requested, c3_requested, h_prev, step, history_steps, prev_sigmas, sigmas, sigma, sigma_next, sigma_down, extra_options,
                                       history_cap=history_stages - 1, flow_model=flow_model, sigma_scale=sigma_scale)

    # Log when sampler differs from primary
    is_normal_multistep = (
        (primary_rk_type.endswith("2m") and rk_type.endswith("2s") and multistep_stages >= 1) or
        (primary_rk_type.endswith("3m") and rk_type.endswith("3s") and multistep_stages >= 2) or
        (primary_rk_type.endswith("4m") and rk_type.endswith("4s") and multistep_stages >= 3) or
        (primary_rk_type.startswith("deis") and rk_type == "deis" and multistep_stages >= int(primary_rk_type[-2]) - 1)
    )
    if rk_type != primary_rk_type and not is_normal_multistep:
        if sampler_change_reason == "fallback":
            h_val = long_step_length.item() if isinstance(long_step_length, torch.Tensor) else long_step_length
            reason_str = f" (fallback, h={h_val:.4f})"
        elif sampler_change_reason == "warmup":
            reason_str = " (multistep warmup)"
        elif sampler_change_reason == "initial":
            reason_str = " (initial warmup step)"
        elif sampler_change_reason == "ramp" and hybrid_stages:
            reason_str = f" (order ramp, {hybrid_stages}h)"
        elif sampler_change_reason == "ramp":
            reason_str = f" (order ramp, {multistep_stages + 1}m)"
        elif sampler_change_reason == "final":
            reason_str = " (final step)"
        elif sampler_change_reason == "large_step":
            reason_str = f" (large step, sigma ratio {float(sigma_next / sigma):.2f})"
        else:
            reason_str = ""
        RESplain(f"step {step}: {primary_rk_type} -> {rk_type}{reason_str}", debug='debug')

    return a, b, u, v, ci, multistep_stages, hybrid_stages, FSAL


def scale_all(data, scalar):
    if isinstance(data, torch.Tensor):
        return data * scalar
    elif isinstance(data, list):
        return [scale_all(x, scalar) for x in data]
    elif isinstance(data, (float, int)):
        return data * scalar
    else:
        return data  # passthrough unscaled if unknown type... or None, etc


def gen_first_col_exp(a, b, c, φ):
    for i in range(len(c)): 
        a[i][0] = c[i] * φ(1,i+1) - sum(a[i])
    for i in range(len(b)): 
        b[i][0] =        φ(1)     - sum(b[i])
    return a, b

def gen_first_col_exp_uv(a, b, c, u, v, φ):
    for i in range(len(c)): 
        a[i][0] = c[i] * φ(1,i+1) - sum(a[i]) - sum(u[i])
    for i in range(len(b)): 
        b[i][0] =        φ(1)     - sum(b[i]) - sum(v[i])
    return a, b

def rho(j, ci, ck, cl):
    if j == 2:
        numerator = ck*cl
    if j == 3:
        numerator = (-2 * (ck + cl))
    if j == 4:
        numerator = 6
    return numerator / denominator(ci, ck, cl)
    
    
def mu(j, cd, ci, ck, cl):
    if j == 2:
        numerator = -cd * ck * cl
    if j == 3:
        numerator = 2 * (cd * ck + cd * cl + ck * cl)
    if j == 4:
        numerator = -6 * (cd + ck + cl)
    if j == 5:
        numerator = 24
    return numerator / denominator(ci, cd, ck, cl)

def mu_numerator(j, cd, ci, ck, cl):
    if j == 2:
        numerator = -cd * ck * cl
    if j == 3:
        numerator = 2 * (cd * ck + cd * cl + ck * cl)
    if j == 4:
        numerator = -6 * (cd + ck + cl)
    if j == 5:
        numerator = 24
    return numerator #/ denominator(ci, cd, ck, cl)



def prod_diff(cj, ck, cl=None, cd=None):
    if cl is None and cd is None:
        return cj * (cj - ck)
    if cd is None:
        return cj * (cj - ck) * (cj - cl)
    else:
        return cj * (cj - ck) * (cj - cl) * (cj - cd)

def denominator(ci, *args):
    result = ci 
    for arg in args:
        result *= (ci - arg)
    return result



def check_condition_4_2(nodes):

    c12, c13, c14, c15 = nodes

    term_1 = (1 / 5) * (c12 + c13 + c14 + c15)
    term_2 = (1 / 4) * (c12 * c13 + c12 * c14 + c12 * c15 + c13 * c14 + c13 * c15 + c14 * c15)
    term_3 = (1 / 3) * (c12 * c13 * c14 + c12 * c13 * c15 + c12 * c14 * c15 + c13 * c14 * c15)
    term_4 = (1 / 2) * (c12 * c13 * c14 * c15)

    result = term_1 - term_2 + term_3 - term_4

    return abs(result - (1 / 6)) < 1e-6  

