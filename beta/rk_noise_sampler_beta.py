import math
import torch

from torch  import Tensor
from typing import Optional, Callable, Tuple, Dict, Any, Union, TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from .rk_method_beta import RK_Method_Exponential, RK_Method_Linear

import comfy.model_patcher
import comfy.supported_models

from .noise_classes import NOISE_GENERATOR_CLASSES, NOISE_GENERATOR_CLASSES_SIMPLE, PackedNoiseGenerator, GaussianNoiseGenerator
from .constants     import MAX_STEPS
from .rk_coefficients_beta import SAMPLERS_WITH_SHARED_SUBSTEP_NOISE

from ..helper       import ExtraOptions, has_nested_attr, clamp_dtype, get_torch_device
from ..latents      import normalize_zscore, get_orthogonal, get_collinear, is_packed_latent
from ..res4lyf      import RESplain




NOISE_MODE_NAMES = ["none",
                    #"hard_sq",
                    "hard",
                    "lorentzian", 
                    "soft", 
                    "soft-linear",
                    "softer",
                    "eps",
                    "sinusoidal",
                    "exp", 
                    "vpsde",
                    "er4",
                    "hard_var", 
                    ]



def get_data_from_step(x, x_next, sigma, sigma_next): # assumes 100% linear trajectory
    h = sigma_next - sigma
    return (sigma_next * x - sigma * x_next) / h

def get_epsilon_from_step(x, x_next, sigma, sigma_next):
    h = sigma_next - sigma
    return (x - x_next) / h



class NoiseGeneratorWithUseCount:
    # Wraps a noise generator and counts how many times it has been used.
    def __init__(self, noise_generator, out_dtype, out_device, sigma_max, sigma_min, times_used):
        self.noise_generator = noise_generator
        self.out_dtype       = out_dtype
        self.out_device      = out_device
        self.times_used      = 0
        for _ in range(times_used):
            self(sigma=sigma_max, sigma_next=sigma_min)

    def __call__(self, **kwargs):
        self.times_used += 1
        return self.noise_generator(**kwargs).to(dtype=self.out_dtype, device=self.out_device)

    def update(self, **kwargs):
        self.noise_generator.update(**kwargs)



class RK_NoiseSampler:
    def __init__(self,
                RK            : Union["RK_Method_Exponential", "RK_Method_Linear"],
                model,
                step          : int=0,
                device        : str=None,
                dtype         : torch.dtype=torch.float64,
                extra_options : str=""
                ):

        self.device                 = device if device is not None else get_torch_device()
        self.dtype                  = dtype
        
        self.model                  = model

        if has_nested_attr(model, "inner_model.inner_model.model_sampling"):
            model_sampling = model.inner_model.inner_model.model_sampling
        elif has_nested_attr(model, "model.model_sampling"):
            model_sampling = model.model.model_sampling
            
        self.sigma_max              = model_sampling.sigma_max.to(dtype=self.dtype, device=self.device)
        self.sigma_min              = model_sampling.sigma_min.to(dtype=self.dtype, device=self.device)
        
                        
        self.RK                     = RK
        self.sigma_fn               = RK.sigma_fn
        self.t_fn                   = RK.t_fn
        self.h_fn                   = RK.h_fn

        self.row_offset             = 1 if not RK.IMPLICIT else 0
        self.bongmath_note_shown    = False
        
        self.step                   = step
        
        self.noise_generator          = None
        self.noise_generator_substep         = None
        
        self.noise_mode_sde         = None
        self.noise_mode_sde_substep = None
        
        self.LOCK_H_SCALE           = True
        
        self.CONST                  = isinstance(model_sampling, comfy.model_sampling.CONST)
        self.VARIANCE_PRESERVING    = isinstance(model_sampling, comfy.model_sampling.CONST)
        
        self.extra_options          = extra_options
        self.EO                     = ExtraOptions(extra_options)
        
        self.DOWN_SUBSTEP           = self.EO("down_substep")
        self.DOWN_STEP              = self.EO("down_step")
        self.SDE_NOISE_NORMALIZE    = self.EO("sde_noise_normalize", True)

        self.init_noise             = None

        self.av_split               = None
        self.av_total               = None
        self.av_shift_video         = None
        self.av_shift_audio         = None
        self.av_audio_noise_scale   = 1.0
        self.av_audio_eta_scale     = 1.0
        self.latent_shapes          = self._find_latent_shapes(model)
        if not self.EO("av_disable"):
            self._init_av_streams(model)




    @staticmethod
    def _find_latent_shapes(model):
        conds = getattr(getattr(model, "inner_model", None), "conds", None)
        if not isinstance(conds, dict):
            return None
        for cond_list in conds.values():
            for cond in cond_list or []:
                model_conds = cond.get('model_conds', {})
                if 'latent_shapes' in model_conds:
                    return model_conds['latent_shapes'].cond
        return None

    def _init_av_streams(self, model) -> None:
        # av_shift_audio stays None when both streams share one schedule (the column split and the audio noise knob still apply there)
        guider          = getattr(model,       "inner_model", None)
        inner_model     = getattr(guider,      "inner_model", None)
        diffusion_model = getattr(inner_model, "diffusion_model", None)

        latent_shapes = self.latent_shapes
        if latent_shapes is None or len(latent_shapes) != 2:
            return

        self.av_split             = int(math.prod(latent_shapes[0][1:]))
        self.av_total             = self.av_split + int(math.prod(latent_shapes[1][1:]))
        self.av_audio_noise_scale = self.EO("av_audio_noise_scale", 1.0)
        self.av_audio_eta_scale   = self.EO("av_audio_eta_scale",   1.0)

        shift_audio = getattr(diffusion_model, "sigma_shift_audio", None)
        # when model_sampling uses audio_scale skip shifting the audio schedule
        # todo: remove this shifting code eventually once audio is always pre-scaled properly
        if hasattr(guider, "model_patcher"):
            model_sampling = guider.model_patcher.get_model_object("model_sampling")
        else:
            model_sampling = getattr(inner_model, "model_sampling", None)
        is_audio_scale_set = getattr(model_sampling, "audio_scale", 1.0) != 1.0
        if shift_audio is not None and not is_audio_scale_set:
            model_options       = getattr(guider, "model_options", {})
            transformer_options = model_options.get("transformer_options", {}) if isinstance(model_options, dict) else {}

            self.av_shift_video = float(transformer_options.get("minimax_h3_sigma_shift_video", getattr(diffusion_model, "sigma_shift_video", 12.0)))
            self.av_shift_audio = float(transformer_options.get("minimax_h3_sigma_shift_audio", shift_audio))

            RESplain("AV stream shifts applied. shift_video:", self.av_shift_video, "shift_audio:", self.av_shift_audio, debug=True)
        elif is_audio_scale_set:
            RESplain("AV stream split active, shifts handled by model_sampling.audio_scale", debug=True)

    def _av_sigma_audio(self, sigma:float) -> float:
        base = sigma / (self.av_shift_video + sigma * (1.0 - self.av_shift_video))
        return self.av_shift_audio * base / (1.0 + (self.av_shift_audio - 1.0) * base)

    @staticmethod
    def _av_renoise_var(sigma_from:float, sigma_to:float) -> float:
        # variance a full-eta RF ancestral step injects stepping from sigma_from to sigma_to on one schedule
        sigma_down = sigma_to * sigma_to / sigma_from
        return sigma_to ** 2 - sigma_down ** 2 * (1.0 - sigma_to) ** 2 / (1.0 - sigma_down) ** 2

    def scale_av_noise(self, noise:Tensor, sigma_from, sigma_to) -> Tensor:
        # audio columns get the noise magnitude their own shifted schedule calls for over this step
        # apply to unit-variance noise after any normalization, before the sigma_up multiply
        if self.av_split is None or noise.shape[-1] != self.av_total:
            return noise

        ratio = self.av_audio_noise_scale

        if self.av_shift_audio is not None:
            s_from, s_to = float(sigma_from), float(sigma_to)
            if s_to > 0.0 and s_from > s_to:
                video_var = self._av_renoise_var(s_from, s_to)
                if video_var > 0.0:
                    audio_var = self._av_renoise_var(self._av_sigma_audio(s_from), self._av_sigma_audio(s_to))
                    ratio *= (max(audio_var, 0.0) / video_var) ** 0.5

        if ratio == 1.0:
            return noise
        noise[..., self.av_split:] *= ratio
        return noise

    def blend_av_eta(self, x_noised:Tensor, x_next:Tensor) -> Tensor:
        # interpolate the audio columns between the deterministic landing (x_next) and the full eta result
        # 0.0 gives audio a pure ODE step while video keeps its eta, 1.0 leaves the eta step untouched
        if self.av_split is None or self.av_audio_eta_scale == 1.0 or x_noised.shape[-1] != self.av_total:
            return x_noised
        w = self.av_audio_eta_scale
        x_noised[..., self.av_split:] = (1.0 - w) * x_next[..., self.av_split:] + w * x_noised[..., self.av_split:]
        return x_noised

    def init_noise_generators(self,
                            x                      : Tensor,
                            sde_noise_seed         : int,
                            sde_noise_times_used            : int,
                            sde_noise_times_used_substep    : int,
                            noise_sampler_type     : str,
                            noise_sampler_type2    : str,
                            noise_mode_sde         : str,
                            noise_mode_sde_substep : str,
                            overshoot_mode         : str,
                            overshoot_mode_substep : str,
                            noise_boost_step       : float,
                            noise_boost_substep    : float,
                            alpha                  : float,
                            alpha2                 : float,
                            k                      : float = 1.0,
                            k2                     : float = 1.0,
                            scale                  : float = 0.1,
                            scale2                 : float = 0.1,
                            latent_shapes                  = None,
                            ) -> None:

        self.noise_sampler_type     = noise_sampler_type
        self.noise_sampler_type2    = noise_sampler_type2
        self.noise_mode_sde         = noise_mode_sde
        self.noise_mode_sde_substep = noise_mode_sde_substep
        self.overshoot_mode         = overshoot_mode
        self.overshoot_mode_substep = overshoot_mode_substep
        self.noise_boost_step       = noise_boost_step
        self.noise_boost_substep    = noise_boost_substep
        self.s_in                   = x.new_ones([1], dtype=self.dtype, device=self.device)

        noise_dtype  = clamp_dtype(self.EO("noise_dtype", torch.float32), x.device)
        noise_device = torch.device(self.EO("noise_device", x.device.type))
        empty_tensor_with_the_noise_dtype_and_device = torch.empty(x.shape, dtype=noise_dtype, device=noise_device)

        # plus one when on the CPU, same as ComfyUI native
        seed_for_the_sde_noise_generator = sde_noise_seed + 1 if noise_device.type == "cpu" else sde_noise_seed
        RESplain(f"SDE noise generator: seed {seed_for_the_sde_noise_generator}, substep generator seed {seed_for_the_sde_noise_generator + 1}, {noise_dtype} on {noise_device}, step generator used {sde_noise_times_used} times before this sampler, substep generator {sde_noise_times_used_substep} times", debug=True)

        if latent_shapes is None:
            latent_shapes = self.latent_shapes

        if noise_sampler_type == "fractal":
            sde_noise_generator_for_steps = self._build_noise_generator(NOISE_GENERATOR_CLASSES.get(noise_sampler_type), empty_tensor_with_the_noise_dtype_and_device, seed_for_the_sde_noise_generator, latent_shapes)
            sde_noise_generator_for_steps.update(alpha=alpha, k=k, scale=scale)
        else:
            sde_noise_generator_for_steps = self._build_noise_generator(NOISE_GENERATOR_CLASSES_SIMPLE.get(noise_sampler_type), empty_tensor_with_the_noise_dtype_and_device, seed_for_the_sde_noise_generator, latent_shapes)

        if noise_sampler_type2 == "fractal":
            sde_noise_generator_for_substeps = self._build_noise_generator(NOISE_GENERATOR_CLASSES.get(noise_sampler_type2), empty_tensor_with_the_noise_dtype_and_device, seed_for_the_sde_noise_generator + 1, latent_shapes)
            sde_noise_generator_for_substeps.update(alpha=alpha2, k=k2, scale=scale2)
        else:
            sde_noise_generator_for_substeps = self._build_noise_generator(NOISE_GENERATOR_CLASSES_SIMPLE.get(noise_sampler_type2), empty_tensor_with_the_noise_dtype_and_device, seed_for_the_sde_noise_generator + 1, latent_shapes)

        self.noise_generator  = NoiseGeneratorWithUseCount(sde_noise_generator_for_steps,    x.dtype, x.device, self.sigma_max, self.sigma_min, sde_noise_times_used)
        self.noise_generator_substep = NoiseGeneratorWithUseCount(sde_noise_generator_for_substeps, x.dtype, x.device, self.sigma_max, self.sigma_min, sde_noise_times_used_substep)


    def _build_noise_generator(self, cls, x:Tensor, seed:int, latent_shapes):
        generator = torch.Generator(device=x.device).manual_seed(seed)
        # sde_noise_normalize=false also stops the gaussian generator centering its noise, so it matches a bare torch.randn
        settings = {"normalize": self.SDE_NOISE_NORMALIZE} if cls is GaussianNoiseGenerator else {}
        # packed multi-stream latents get one generator per stream so structured noise sees each stream's real shape
        if is_packed_latent(latent_shapes) and x.dim() == 3:
            return PackedNoiseGenerator(cls, x=x, latent_shapes=latent_shapes, seed=seed, generator=generator, sigma_min=self.sigma_min, sigma_max=self.sigma_max, **settings)
        return cls(x=x, seed=seed, generator=generator, sigma_min=self.sigma_min, sigma_max=self.sigma_max, **settings)

    def set_substep_list(self, RK:Union["RK_Method_Exponential", "RK_Method_Linear"]) -> None:
        
        self.multistep_stages = RK.multistep_stages
        self.rows = RK.rows
        self.C    = RK.C
        self.s_ = self.sigma_fn(self.t_fn(self.sigma) + self.h * self.C)
        self.s_ = torch.where(self.s_ < 0, self.sigma_min.to(self.s_), self.s_)
    
    
    def get_substep_list(self, RK:Union["RK_Method_Exponential", "RK_Method_Linear"], sigma, h) -> None:
        s_ = RK.sigma_fn(RK.t_fn(sigma) + h * RK.C)
        return s_
    
    
    def get_sde_coeff(self, sigma_next:Tensor, sigma_down:Tensor=None, sigma_up:Tensor=None, eta:float=0.0, VP_OVERRIDE=None) -> Tuple[Tensor,Tensor,Tensor]:
        VARIANCE_PRESERVING = VP_OVERRIDE if VP_OVERRIDE is not None else self.VARIANCE_PRESERVING

        if VARIANCE_PRESERVING:
            if sigma_down is not None:
                alpha_ratio = (1 - sigma_next) / (1 - sigma_down)
                sigma_up = (sigma_next ** 2 - sigma_down ** 2 * alpha_ratio ** 2) ** 0.5 
                
            elif sigma_up is not None:
                if sigma_up >= sigma_next:
                    RESplain("Maximum VPSDE noise level exceeded: falling back to hard noise mode.", debug=True)
                    if eta >= 1:
                        sigma_up = sigma_next * 0.9999 #avoid sqrt(neg_num) later 
                    else:
                        sigma_up = sigma_next * eta 
                    
                if VP_OVERRIDE is not None:
                    sigma_signal   =              1 - sigma_next
                else:
                    sigma_signal   = self.sigma_max - sigma_next
                sigma_residual = (sigma_next ** 2 - sigma_up ** 2) ** .5
                alpha_ratio    = sigma_signal + sigma_residual
                sigma_down     = sigma_residual / alpha_ratio     
        
        else:
            alpha_ratio = torch.ones_like(sigma_next)
            
            if sigma_down is not None:
                sigma_up   = (sigma_next ** 2 - sigma_down ** 2) ** .5   # not sure this is correct           #TODO: CHECK THIS
            elif sigma_up is not None:
                sigma_down = (sigma_next ** 2 - sigma_up   ** 2) ** .5    
        
        return alpha_ratio, sigma_down, sigma_up



    def set_sde_step(self, sigma:Tensor, sigma_next:Tensor, eta:float, overshoot:float, s_noise:float) -> None:
        self.sigma_0    = sigma
        self.sigma_next = sigma_next
        self.substep_noise = None
        self.bong_iter_count_when_noise_drawn = None
        
        self.s_noise    = s_noise
        self.eta        = eta
        self.overshoot  = overshoot
        
        self.sigma_up_eta, self.sigma_eta, self.sigma_down_eta, self.alpha_ratio_eta \
            = self.get_sde_step(sigma, sigma_next, eta, self.noise_mode_sde, self.DOWN_STEP, SUBSTEP=False)
            
        self.sigma_up, self.sigma, self.sigma_down, self.alpha_ratio \
            = self.get_sde_step(sigma, sigma_next, overshoot, self.overshoot_mode, self.DOWN_STEP, SUBSTEP=False)
        
        self.h          = self.h_fn(self.sigma_down, self.sigma)
        self.h_no_eta   = self.h_fn(self.sigma_next, self.sigma)
        self.h          = self.h + self.noise_boost_step * (self.h_no_eta - self.h)
        self.overshoot_pullback = (self.sigma - self.sigma_next) / (self.sigma - self.sigma_down) if self.sigma_down != self.sigma_next else 1.0
        

        
        
        
    def set_sde_substep(self,
                        row                 : int,
                        multistep_stages    : int,
                        eta_substep         : float,
                        overshoot_substep   : float,
                        s_noise_substep     : float,
                        full_iter           : int = 0,
                        diag_iter           : int = 0,
                        implicit_steps_full : int = 0,
                        implicit_steps_diag : int = 0
                        ) -> None:    
        
        # start with stepsizes for no overshoot/noise addition/noise swapping
        self.sub_sigma_up_eta    = self.sub_sigma_up                          = 0.0
        self.sub_sigma_eta       = self.sub_sigma                             = self.s_[row]
        self.sub_sigma_down_eta  = self.sub_sigma_down  = self.sub_sigma_next = self.s_[row+self.row_offset+multistep_stages]
        self.sub_alpha_ratio_eta = self.sub_alpha_ratio                       = 1.0
        
        self.s_noise_substep     = s_noise_substep
        self.eta_substep         = eta_substep
        self.overshoot_substep   = overshoot_substep


        sub_sigma_target     = self.s_[row+self.row_offset+multistep_stages]
        stage_beyond_start   = self.C[row+self.row_offset+multistep_stages] < 0
        if row < self.rows   and   sub_sigma_target > 0   and   not stage_beyond_start:
            if   diag_iter > 0 and diag_iter == implicit_steps_diag and self.EO("implicit_substep_skip_final_eta"):
                pass
            elif diag_iter > 0 and                                      self.EO("implicit_substep_only_first_eta"):
                pass
            elif full_iter > 0 and full_iter == implicit_steps_full and self.EO("implicit_step_skip_final_eta"):
                pass
            elif full_iter > 0 and                                      self.EO("implicit_step_only_first_eta"):
                pass
            elif (full_iter > 0 or diag_iter > 0)                   and self.noise_sampler_type2 == "brownian":
                pass # brownian noise does not increment its seed when generated, deactivate on implicit repeats to avoid burn
            elif full_iter > 0 and                                      self.EO("implicit_step_only_first_all_eta"):
                self.sigma_down_eta   = self.sigma_next
                self.sigma_up_eta    *= 0
                self.alpha_ratio_eta /= self.alpha_ratio_eta
                
                self.sigma_down       = self.sigma_next
                self.sigma_up        *= 0
                self.alpha_ratio     /= self.alpha_ratio
                
                self.h_new = self.h = self.h_no_eta
            
            elif (row < self.rows-self.row_offset-multistep_stages   or   diag_iter < implicit_steps_diag)   or   self.EO("substep_eta_use_final"):
                self.sub_sigma_up,     self.sub_sigma,     self.sub_sigma_down,     self.sub_alpha_ratio     = self.get_sde_substep(sigma               = self.s_[row],
                                                                                                                                    sigma_next          = self.s_[row+self.row_offset+multistep_stages],
                                                                                                                                    eta                 = overshoot_substep,
                                                                                                                                    noise_mode_override = self.overshoot_mode_substep,
                                                                                                                                    DOWN                = self.DOWN_SUBSTEP)
                
                self.sub_sigma_up_eta, self.sub_sigma_eta, self.sub_sigma_down_eta, self.sub_alpha_ratio_eta = self.get_sde_substep(sigma               = self.s_[row],
                                                                                                                                    sigma_next          = self.s_[row+self.row_offset+multistep_stages],
                                                                                                                                    eta                 = eta_substep,
                                                                                                                                    noise_mode_override = self.noise_mode_sde_substep,
                                                                                                                                    DOWN                = self.DOWN_SUBSTEP)

        if self.h_fn(self.sub_sigma_next, self.sigma) != 0:
            self.h_new      = self.h * (self.h_fn(self.sub_sigma_down,     self.sigma) / self.h_fn(self.sub_sigma_next, self.sigma))
            self.h_eta      = self.h * (self.h_fn(self.sub_sigma_down_eta, self.sigma) / self.h_fn(self.sub_sigma_next, self.sigma))
            self.h_new_orig = self.h_new.clone()
            self.h_new      = self.h_new + self.noise_boost_substep * (self.h - self.h_eta)
        else:
            self.h_new = self.h_eta = self.h
            self.h_new_orig = self.h_new.clone()
        self.sub_overshoot_pullback = (self.sigma - self.sub_sigma_next) / (self.sigma - self.sub_sigma_down) if self.sub_sigma_down != self.sub_sigma_next and self.sigma - self.sub_sigma_down > 0 else 1.0
        self.h_stage      = self.sub_overshoot_pullback * self.h_new
        self.h_stage_orig = self.sub_overshoot_pullback * self.h_new_orig
        
        
        

    def get_sde_substep(self,
                        sigma               :Tensor,
                        sigma_next          :Tensor,
                        eta                 :float         = 0.0  ,
                        noise_mode_override :Optional[str] = None ,
                        DOWN                :bool          = False,
                        ) -> Tuple[Tensor,Tensor,Tensor,Tensor]:
        
        return self.get_sde_step(sigma=sigma, sigma_next=sigma_next, eta=eta, noise_mode_override=noise_mode_override, DOWN=DOWN, SUBSTEP=True,)

    def get_sde_step(self,
                        sigma               :Tensor,
                        sigma_next          :Tensor,
                        eta                 :float         = 0.0  ,
                        noise_mode_override :Optional[str] = None ,
                        DOWN                :bool          = False,
                        SUBSTEP             :bool          = False,
                        VP_OVERRIDE                        = None,
                        ) -> Tuple[Tensor,Tensor,Tensor,Tensor]:
        
        VARIANCE_PRESERVING = VP_OVERRIDE if VP_OVERRIDE is not None else self.VARIANCE_PRESERVING
            
        if noise_mode_override is not None:
            noise_mode = noise_mode_override
        elif SUBSTEP:
            noise_mode = self.noise_mode_sde_substep
        else:
            noise_mode = self.noise_mode_sde
        
        if DOWN: #calculates noise level by first scaling sigma_down from sigma_next, instead of sigma_up from sigma_next
            eta_fn = lambda eta_scale: 1-eta_scale
            sud_fn = lambda sd: (sd, None)
        else:
            eta_fn = lambda eta_scale:   eta_scale
            sud_fn = lambda su: (None, su)
        
        su, sd, sud = None, None, None
        eta_ratio   = None
        sigma_base  = sigma_next
        
        sigmax      = self.sigma_max if VP_OVERRIDE is None else 1
        sigma_n      = sigma      / sigmax
        sigma_next_n = sigma_next / sigmax

        if VARIANCE_PRESERVING:
            sigma_n_below_pure_noise = sigma_n.clamp(max=1 - 1e-4)
            noise_to_image      = sigma_n_below_pure_noise / (1 - sigma_n_below_pure_noise)
            noise_to_image_next = sigma_next_n             / (1 - sigma_next_n)
            noise_fraction      = sigma_n
            noise_fraction_next = sigma_next_n
        else:
            noise_to_image      = sigma_n
            noise_to_image_next = sigma_next_n
            noise_fraction      = sigma      / (1 + sigma)
            noise_fraction_next = sigma_next / (1 + sigma_next)

        match noise_mode:
            case "hard":
                eta_ratio = eta
            case "exp":
                h = -(noise_to_image_next/noise_to_image).log()
                eta_ratio = (1 - (-2*eta*h).exp())**.5
            case "soft":
                sd = sigma_next * (1 - eta * (1 - sigma_next_n / sigma_n))
            case "softer":
                sd = sigma_next * torch.sqrt(1 - (eta**2 * (sigma_n**2 - sigma_next_n**2)) / sigma_n**2)
            case "soft-linear":
                sd = sigma_next + eta * (sigma_next - sigma)
                if sd < 0:
                    sd = sigma_next
            case "sinusoidal":
                eta_ratio = eta * torch.sin(torch.pi * noise_fraction_next) ** 2
            case "eps":
                eta_ratio = eta * torch.sqrt(1 - (noise_to_image_next/noise_to_image) ** 2)

            case "lorentzian":
                eta_ratio  = eta
                alpha      = 1 / (sigma_next_n.to(sigma.dtype)**2 + 1)
                sigma_base = (sigmax * (1 - alpha) ** 0.5).to(sigma.dtype)

            case "hard_var":
                eta_ratio = eta
                noise_fraction_var = (-1 + torch.sqrt(1 + 4 * noise_fraction)) / 2
                if noise_fraction_next > noise_fraction_var:
                    sigma_base = sigma_next * torch.sqrt((noise_fraction - noise_fraction_next).abs() + 1e-10) / noise_fraction_next

            case "hard_sq":
                sigma_hat = sigma * (1 + eta)
                su        = (sigma_hat ** 2 - sigma ** 2) ** .5    #su

                if VARIANCE_PRESERVING:
                    alpha_ratio, sd, su = self.get_sde_coeff(sigma_next, None, su, eta, VARIANCE_PRESERVING)
                else:
                    sd          = sigma_next
                    sigma       = sigma_hat
                    alpha_ratio = torch.ones_like(sigma)

            case "vpsde":
                alpha_ratio, sd, su = self.get_vpsde_step_RF(sigma, sigma_next, eta)

            case "er4":
                noise_scaler = lambda s: s * ((s ** eta).exp() + 10.0)
                alpha_ratio = noise_scaler(sigma_next_n) / noise_scaler(sigma_n)
                sigma_up    = (sigma_next ** 2 - sigma ** 2 * alpha_ratio ** 2) ** 0.5
                eta_ratio = sigma_up / sigma_next

                
        if eta_ratio is not None:
            sud = sigma_base * eta_fn(eta_ratio)
            alpha_ratio, sd, su = self.get_sde_coeff(sigma_next, *sud_fn(sud), eta, VARIANCE_PRESERVING)
        elif su is None and sd is not None:
            alpha_ratio, sd, su = self.get_sde_coeff(sigma_next, sd, None, eta, VARIANCE_PRESERVING)
            if su >= sigma_next:
                alpha_ratio, sd, su = self.get_sde_coeff(sigma_next, None, su, eta, VARIANCE_PRESERVING)
        
        su          = torch.nan_to_num(su,          0.0)
        sd          = torch.nan_to_num(sd,    float(sigma_next))
        alpha_ratio = torch.nan_to_num(alpha_ratio, 1.0)

        return su, sigma, sd, alpha_ratio
    
    def get_vpsde_step_RF(self, sigma:Tensor, sigma_next:Tensor, eta:float) -> Tuple[Tensor,Tensor,Tensor]:
        dt          = sigma - sigma_next
        sigma_up    = eta * sigma * dt**0.5
        alpha_ratio = 1 - dt * (eta**2/4) * (1 + sigma)
        sigma_down  = sigma_next - (eta/4)*sigma*(1-sigma)*(sigma - sigma_next)
        return sigma_up, sigma_down, alpha_ratio
    
    def linear_noise_init(self, y:Tensor, sigma_curr:Tensor, x_base:Optional[Tensor]=None, x_curr:Optional[Tensor]=None, mask:Optional[Tensor]=None) -> Tensor: 

        y_noised = (self.sigma_max - sigma_curr) * y + sigma_curr * self.init_noise

        if x_curr is not None:
            x_curr = x_curr + sigma_curr * (self.init_noise - y)
            x_base = x_base + self.sigma * (self.init_noise - y)
            return y_noised, x_base, x_curr

        if mask is not None:
            y_noised = mask * y_noised + (1-mask) * y
        
        return y_noised

    def linear_noise_step(self, y:Tensor, sigma_curr:Optional[Tensor]=None, x_base:Optional[Tensor]=None, x_curr:Optional[Tensor]=None, brownian_sigma:Optional[Tensor]=None, brownian_sigma_next:Optional[Tensor]=None, mask:Optional[Tensor]=None) -> Tensor:
        if self.sigma_up_eta == 0   or   self.sigma_next == 0:
            return y, x_base, x_curr
        
        sigma_curr = self.sub_sigma if sigma_curr is None else sigma_curr

        brownian_sigma      = sigma_curr              if brownian_sigma      is None else brownian_sigma
        brownian_sigma_next = self.sigma_next.clone() if brownian_sigma_next is None else brownian_sigma_next
        
        if brownian_sigma == brownian_sigma_next:
            brownian_sigma_next *= 0.999
            
        if brownian_sigma_next > brownian_sigma and not self.EO("disable_brownian_swap"): # should this really be done?
            brownian_sigma, brownian_sigma_next = brownian_sigma_next, brownian_sigma
        
        noise = self.noise_generator(sigma=brownian_sigma, sigma_next=brownian_sigma_next)
        if self.SDE_NOISE_NORMALIZE:
            noise = normalize_zscore(noise, channelwise=True, inplace=True)

        y_noised = (self.sigma_max - sigma_curr) * y + sigma_curr * noise
        
        if x_curr is not None:
            x_curr = x_curr + sigma_curr * (noise - y)
            x_base = x_base + self.sigma * (noise - y)
            return y_noised, x_base, x_curr
        
        if mask is not None:
            y_noised = mask * y_noised + (1-mask) * y
        
        return y_noised


    def linear_noise_substep(self, y:Tensor, sigma_curr:Optional[Tensor]=None, x_base:Optional[Tensor]=None, x_curr:Optional[Tensor]=None, brownian_sigma:Optional[Tensor]=None, brownian_sigma_next:Optional[Tensor]=None, mask:Optional[Tensor]=None) -> Tensor:
        if self.sub_sigma_up_eta == 0   or   self.sub_sigma_next == 0:
            return y, x_base, x_curr
        
        sigma_curr = self.sub_sigma if sigma_curr is None else sigma_curr

        brownian_sigma      = sigma_curr                  if brownian_sigma      is None else brownian_sigma
        brownian_sigma_next = self.sub_sigma_next.clone() if brownian_sigma_next is None else brownian_sigma_next

        if brownian_sigma == brownian_sigma_next:
            brownian_sigma_next *= 0.999

        if brownian_sigma_next > brownian_sigma and not self.EO("disable_brownian_swap"): # should this really be done?
            brownian_sigma, brownian_sigma_next = brownian_sigma_next, brownian_sigma
        
        noise = self.noise_generator_substep(sigma=brownian_sigma, sigma_next=brownian_sigma_next)
        if self.SDE_NOISE_NORMALIZE:
            noise = normalize_zscore(noise, channelwise=True, inplace=True)

        y_noised = (self.sigma_max - sigma_curr) * y + sigma_curr * noise
        
        if x_curr is not None:
            x_curr = x_curr + sigma_curr * (noise - y)
            x_base = x_base + self.sigma * (noise - y)
            return y_noised, x_base, x_curr
        
        if mask is not None:
            y_noised = mask * y_noised + (1-mask) * y
        
        return y_noised


    def swap_noise_step(self, x_0:Tensor, x_next:Tensor, brownian_sigma:Optional[Tensor]=None, brownian_sigma_next:Optional[Tensor]=None, mask:Optional[Tensor]=None) -> Tensor:
        if self.sigma_up_eta == 0   or   self.sigma_next == 0:
            return x_next

        brownian_sigma      = self.sigma.clone()      if brownian_sigma      is None else brownian_sigma
        brownian_sigma_next = self.sigma_next.clone() if brownian_sigma_next is None else brownian_sigma_next
        
        if brownian_sigma == brownian_sigma_next:
            brownian_sigma_next *= 0.999
            
        eps_next      = (x_0 - x_next) / (self.sigma - self.sigma_next)
        denoised_next = x_0 - self.sigma * eps_next
        
        if brownian_sigma_next > brownian_sigma and not self.EO("disable_brownian_swap"): # should this really be done?
            brownian_sigma, brownian_sigma_next = brownian_sigma_next, brownian_sigma
        
        noise = self.noise_generator(sigma=brownian_sigma, sigma_next=brownian_sigma_next)
        if self.SDE_NOISE_NORMALIZE:
            noise = normalize_zscore(noise, channelwise=True, inplace=True)
        noise = self.scale_av_noise(noise, self.sigma, self.sigma_next)

        x_noised = self.alpha_ratio_eta * (denoised_next + self.sigma_down_eta * eps_next) + self.sigma_up_eta * noise * self.s_noise
        x_noised = self.blend_av_eta(x_noised, x_next)

        if mask is not None:
            x = mask * x_noised + (1-mask) * x_next
        else:
            x = x_noised
        
        return x


    def is_substep_noise_shared(self) -> bool:
        return self.RK.rk_type in SAMPLERS_WITH_SHARED_SUBSTEP_NOISE and not self.EO(("substep_noise_independent", "classic_noise"))

    def get_substep_noise(self, sigma:Tensor, sigma_next:Tensor) -> Tensor:
        if not self.is_substep_noise_shared():
            return self.noise_generator_substep(sigma=sigma, sigma_next=sigma_next)
        if self.substep_noise is None:
            self.substep_noise = self.noise_generator_substep(sigma=sigma, sigma_next=sigma_next)
            self.bong_iter_count_when_noise_drawn = self.RK.bong_iter_count
        return self.substep_noise.clone()

    def should_skip_substep_noise_swap(self) -> bool:
        # # check if bongmath has already spread this step's substep noise so we can prevent it from compounding during substep sde noise injection
        if self.substep_noise is None or self.RK.bong_iter_count == self.bong_iter_count_when_noise_drawn:
            return False
        if not self.bongmath_note_shown:
            self.bongmath_note_shown = True
            RESplain(f"{self.RK.rk_type} shares one substep SDE noise per step: with bongmath on it is added at the first substep only and bongmath carries it to the rest.", level='debug')
        return True

    def swap_noise_substep(self, x_0:Tensor, x_next:Tensor, brownian_sigma:Optional[Tensor]=None, brownian_sigma_next:Optional[Tensor]=None, mask:Optional[Tensor]=None, guide:Optional[Tensor]=None) -> Tensor:
        if self.sub_sigma_up_eta == 0   or   self.sub_sigma_next == 0:
            return x_next
        if self.should_skip_substep_noise_swap():
            return x_next
        
        brownian_sigma      = self.sub_sigma.clone()      if brownian_sigma      is None else brownian_sigma
        brownian_sigma_next = self.sub_sigma_next.clone() if brownian_sigma_next is None else brownian_sigma_next

        if brownian_sigma == brownian_sigma_next:
            brownian_sigma_next *= 0.999
            
        eps_next      = (x_0 - x_next) / (self.sigma - self.sub_sigma_next)
        denoised_next = x_0 - self.sigma * eps_next
        
        if brownian_sigma_next > brownian_sigma and not self.EO("disable_brownian_swap"): # should this really be done?
            brownian_sigma, brownian_sigma_next = brownian_sigma_next, brownian_sigma
        
        noise = self.get_substep_noise(brownian_sigma, brownian_sigma_next)
        if self.SDE_NOISE_NORMALIZE:
            noise = normalize_zscore(noise, channelwise=True, inplace=True)
        noise = self.scale_av_noise(noise, self.sub_sigma, self.sub_sigma_next)

        x_noised = self.sub_alpha_ratio_eta * (denoised_next + self.sub_sigma_down_eta * eps_next) + self.sub_sigma_up_eta * noise * self.s_noise_substep
        x_noised = self.blend_av_eta(x_noised, x_next)

        if mask is not None:
            x = mask * x_noised + (1-mask) * x_next
        else:
            x = x_noised
        
        return x




    def swap_noise_inv_substep(self, x_0:Tensor, x_next:Tensor, eta_substep:float, row:int, row_offset_multistep_stages:int, brownian_sigma:Optional[Tensor]=None, brownian_sigma_next:Optional[Tensor]=None, mask:Optional[Tensor]=None, guide:Optional[Tensor]=None) -> Tensor:
        if self.sub_sigma_up_eta == 0   or   self.sub_sigma_next == 0:
            return x_next
        if self.should_skip_substep_noise_swap():
            return x_next
        
        brownian_sigma      = self.sub_sigma.clone()      if brownian_sigma      is None else brownian_sigma
        brownian_sigma_next = self.sub_sigma_next.clone() if brownian_sigma_next is None else brownian_sigma_next

        if brownian_sigma == brownian_sigma_next:
            brownian_sigma_next *= 0.999
            
        eps_next      = (x_0 - x_next) / ((1-self.sigma) - (1-self.sub_sigma_next))
        denoised_next = x_0 - (1-self.sigma) * eps_next
        
        if brownian_sigma_next > brownian_sigma and not self.EO("disable_brownian_swap"): # should this really be done?
            brownian_sigma, brownian_sigma_next = brownian_sigma_next, brownian_sigma
        
        noise = self.get_substep_noise(brownian_sigma, brownian_sigma_next)
        if self.SDE_NOISE_NORMALIZE:
            noise = normalize_zscore(noise, channelwise=True, inplace=True)
        # inverted-domain (unsampling) injection: audio columns are left unscaled for reverse steps

        sub_sigma_up,     sub_sigma,     sub_sigma_down,     sub_alpha_ratio     = self.get_sde_substep(sigma               = 1-self.s_[row],
                                                                                                                            sigma_next          = 1-self.s_[row_offset_multistep_stages],
                                                                                                                            eta                 = eta_substep,
                                                                                                                            noise_mode_override = self.noise_mode_sde_substep,
                                                                                                                            DOWN                = self.DOWN_SUBSTEP)

        x_noised = sub_alpha_ratio * (denoised_next + sub_sigma_down * eps_next) + sub_sigma_up * noise * self.s_noise_substep

        if mask is not None:
            x = mask * x_noised + (1-mask) * x_next
        else:
            x = x_noised
        
        return x


    def swap_noise(self,
                    x_0                 :Tensor,
                    x_next              :Tensor,
                    sigma_0             :Tensor,
                    sigma               :Tensor,
                    sigma_next          :Tensor,
                    sigma_down          :Tensor,
                    sigma_up            :Tensor,
                    alpha_ratio         :Tensor,
                    s_noise             :float,
                    SUBSTEP             :bool             = False,
                    brownian_sigma      :Optional[Tensor] = None,
                    brownian_sigma_next :Optional[Tensor] = None,
                    ) -> Tensor:
        
        if sigma_up == 0:
            return x_next
        
        if brownian_sigma is None:
            brownian_sigma = sigma.clone()
        if brownian_sigma_next is None:
            brownian_sigma_next = sigma_next.clone()
        if sigma_next == 0:
            return x_next
        if brownian_sigma == brownian_sigma_next:
            brownian_sigma_next *= 0.999
        eps_next      = (x_0 - x_next) / (sigma_0 - sigma_next)
        denoised_next = x_0 - sigma_0 * eps_next
        
        if brownian_sigma_next > brownian_sigma:
            s_tmp               = brownian_sigma
            brownian_sigma      = brownian_sigma_next
            brownian_sigma_next = s_tmp
        
        if not SUBSTEP:
            noise = self.noise_generator(sigma=brownian_sigma, sigma_next=brownian_sigma_next)
        else:
            noise = self.noise_generator_substep(sigma=brownian_sigma, sigma_next=brownian_sigma_next)
            
        if self.SDE_NOISE_NORMALIZE:
            noise = normalize_zscore(noise, channelwise=True, inplace=True)
        noise = self.scale_av_noise(noise, sigma, sigma_next)

        x = alpha_ratio * (denoised_next + sigma_down * eps_next) + sigma_up * noise * s_noise
        x = self.blend_av_eta(x, x_next)
        return x

    # not used. WARNING: some parameters have a different order than swap_noise!
    def add_noise_pre(self,
                        x_0                :Tensor,
                        x                  :Tensor,
                        sigma_up           :Tensor,
                        sigma_0            :Tensor,
                        sigma              :Tensor,
                        sigma_next         :Tensor,
                        real_sigma_down    :Tensor,
                        alpha_ratio        :Tensor,
                        s_noise            :float,
                        noise_mode         :str,
                        SDE_NOISE_EXTERNAL :bool             = False,
                        sde_noise_t        :Optional[Tensor] = None,
                        SUBSTEP            :bool             = False,
                        ) -> Tensor:
        
        if not self.CONST and noise_mode == "hard_sq": 
            if self.LOCK_H_SCALE:
                x = self.swap_noise(x_0             = x_0,
                                    x               = x,
                                    sigma           = sigma,
                                    sigma_0         = sigma_0,
                                    sigma_next      = sigma_next,
                                    real_sigma_down = real_sigma_down,
                                    sigma_up        = sigma_up,
                                    alpha_ratio     = alpha_ratio,
                                    s_noise         = s_noise,
                                    SUBSTEP         = SUBSTEP,
                                    )
            else:
                x = self.add_noise( x                  = x,
                                    sigma_up           = sigma_up,
                                    sigma              = sigma,
                                    sigma_next         = sigma_next,
                                    alpha_ratio        = alpha_ratio,
                                    s_noise            = s_noise,
                                    SDE_NOISE_EXTERNAL = SDE_NOISE_EXTERNAL,
                                    sde_noise_t        = sde_noise_t,
                                    SUBSTEP            = SUBSTEP,
                                    )
                
        return x
        
    # only used for handle_tiled_etc_noise_steps() in rk_guide_func_beta.py
    def add_noise_post(self,
                        x_0                :Tensor,
                        x                  :Tensor,
                        sigma_up           :Tensor,
                        sigma_0            :Tensor,
                        sigma              :Tensor,
                        sigma_next         :Tensor,
                        real_sigma_down    :Tensor,
                        alpha_ratio        :Tensor,
                        s_noise            :float,
                        noise_mode         :str,
                        SDE_NOISE_EXTERNAL :bool             = False,
                        sde_noise_t        :Optional[Tensor] = None,
                        SUBSTEP            :bool             = False,
                        ) -> Tensor:
        
        if self.CONST   or   (not self.CONST and noise_mode != "hard_sq"):
            if self.LOCK_H_SCALE:
                x = self.swap_noise(x_0             = x_0,
                                    x               = x,
                                    sigma           = sigma,
                                    sigma_0         = sigma_0,
                                    sigma_next      = sigma_next,
                                    real_sigma_down = real_sigma_down,
                                    sigma_up        = sigma_up,
                                    alpha_ratio     = alpha_ratio,
                                    s_noise         = s_noise,
                                    SUBSTEP         = SUBSTEP,
                                    )
            else:
                x = self.add_noise( x                  = x,
                                    sigma_up           = sigma_up,
                                    sigma              = sigma,
                                    sigma_next         = sigma_next,
                                    alpha_ratio        = alpha_ratio,
                                    s_noise            = s_noise,
                                    SDE_NOISE_EXTERNAL = SDE_NOISE_EXTERNAL,
                                    sde_noise_t        = sde_noise_t,
                                    SUBSTEP            = SUBSTEP,
                                    )
        return x

    def add_noise(self,
                    x                 :Tensor,
                    sigma_up          :Tensor,
                    sigma             :Tensor,
                    sigma_next        :Tensor,
                    alpha_ratio       :Tensor,
                    s_noise           :float,
                    SDE_NOISE_EXTERNAL :bool             = False,
                    sde_noise_t        :Optional[Tensor] = None,
                    SUBSTEP            :bool             = False,
                    ) -> Tensor:

        if sigma_next > 0.0 and sigma_up > 0.0:
            if sigma_next > sigma:
                sigma, sigma_next = sigma_next, sigma
            
            if sigma == sigma_next:
                sigma_next = sigma * 0.9999
            if not SUBSTEP:
                noise = self.noise_generator (sigma=sigma, sigma_next=sigma_next)
            else:
                noise = self.noise_generator_substep(sigma=sigma, sigma_next=sigma_next)

            #noise_ortho = get_orthogonal(noise, x)
            #noise_ortho = noise_ortho / noise_ortho.std()model,
            if self.SDE_NOISE_NORMALIZE:
                noise = normalize_zscore(noise, channelwise=True, inplace=True)

            if SDE_NOISE_EXTERNAL:
                noise = (1-s_noise) * noise + s_noise * sde_noise_t
            noise = self.scale_av_noise(noise, sigma, sigma_next)
            # av eta blend is not applied here, this path never sees the deterministic landing point

            x_next = alpha_ratio * x + noise * sigma_up * s_noise
            
            return x_next
        
        else:
            return x
    
    def sigma_from_to(self,                           
                        x_0        : Tensor,
                        x_down     : Tensor,
                        sigma      : Tensor,
                        sigma_down : Tensor,
                        sigma_next : Tensor) -> Tensor:   #sigma, sigma_from, sigma_to
        
        eps      = (x_0 - x_down) / (sigma - sigma_down)
        denoised =  x_0 - sigma * eps
        x_next   = denoised + sigma_next * eps              # VESDE vs VPSDE equiv.?
        return x_next

    def undo_overshoot_step(self, x_0:Tensor, x:Tensor) -> Tensor:
        if self.overshoot_pullback == 1:
            return x
        return x_0 + self.overshoot_pullback * (x - x_0)

    def prepare_sigmas(self,
                        sigmas             : Tensor,
                        sigmas_override    : Tensor,
                        d_noise            : float,
                        d_noise_start_step : int,
                        sampler_mode       : str) -> Tuple[Tensor,bool]:
        #SIGMA_MIN = torch.full_like(self.sigma_min, 0.00227896) if self.sigma_min < 0.00227896 else self.sigma_min        # prevent black image with unsampling flux, which has a sigma_min of 0.0002
        SIGMA_MIN = self.sigma_min #torch.full_like(self.sigma_min, max(0.01, self.sigma_min.item()))
        if sigmas_override is not None:
            sigmas = sigmas_override.clone().to(sigmas.device).to(sigmas.dtype)
            
        if d_noise_start_step == 0:
            sigmas = sigmas.clone() * d_noise
        
        UNSAMPLE_FROM_ZERO = False
        if sigmas[0] == 0.0:      #remove padding used to prevent comfy from adding noise to the latent (for unsampling, etc.)
            UNSAMPLE = True
            if sigmas[-1] == 0.0:
                UNSAMPLE_FROM_ZERO = True
            #sigmas   = sigmas[1:-1]   # was cleaving off 1.0 at the end when restart looping
            sigmas   = sigmas[1:]
            if sigmas[-1] == 0.0:
                sigmas = sigmas[:-1]
        else:
            UNSAMPLE = False
        
        if hasattr(self.model, "sigmas"):
            self.model.sigmas = sigmas
            
        if sampler_mode == "standard":
            UNSAMPLE = False
        
        consecutive_duplicate_mask = torch.cat((torch.tensor([True], device=sigmas.device), torch.diff(sigmas) != 0))
        sigmas = sigmas[consecutive_duplicate_mask]
                
        if sigmas[-1] == 0:
            if sigmas[-2] < SIGMA_MIN:
                sigmas[-2] = SIGMA_MIN
            elif (sigmas[-2] - SIGMA_MIN).abs() > 1e-4:
                sigmas = torch.cat((sigmas[:-1], SIGMA_MIN.unsqueeze(0), sigmas[-1:]))
                
        elif UNSAMPLE_FROM_ZERO and not torch.isclose(sigmas[0], SIGMA_MIN):
            sigmas = torch.cat([SIGMA_MIN.unsqueeze(0), sigmas])
        
        self.sigmas       = sigmas
        self.UNSAMPLE     = UNSAMPLE
        self.d_noise      = d_noise
        self.sampler_mode = sampler_mode
        
        return sigmas, UNSAMPLE
    
    
    



def extract_latent_swap_noise(self, x:Tensor, x_noise_swapped:Tensor, sigma:Tensor, old_noise:Tensor) -> Tensor:
    return (x - x_noise_swapped) / sigma + old_noise

def update_latent_swap_noise(self, x:Tensor, sigma:Tensor, old_noise:Tensor, new_noise:Tensor) -> Tensor:
    return x + sigma * (new_noise - old_noise)




