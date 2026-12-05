class set_precision:
    def __init__(self):
        pass
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                    "latent_image": ("LATENT", ),      
                    "precision":    (["16", "32", "64"], ),
                    "set_default":  ("BOOLEAN", {"default": False})
                     },
                }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("passthrough",)
    FUNCTION     = "main"
    CATEGORY     = "RES4LYF/precision"
    DEPRECATED   = True


    def main(self, **kwargs):
        raise RuntimeError("Set Precision was removed in RES4LYF 2.0. Use the ClownOptions Precision node instead.")



class set_precision_universal:
    def __init__(self):
        pass
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                    "precision":    (["bf16", "fp16", "fp32", "fp64", "passthrough"], {"default": "fp32"}),
                    "set_default":  ("BOOLEAN",                                       {"default": False})
                    },
            "optional": {
                    "cond_pos":     ("CONDITIONING",),
                    "cond_neg":     ("CONDITIONING",),
                    "sigmas":       ("SIGMAS", ),
                    "latent_image": ("LATENT", ),
                    },
                }

    RETURN_TYPES = ("CONDITIONING", 
                    "CONDITIONING", 
                    "SIGMAS", 
                    "LATENT",)
    
    RETURN_NAMES = ("cond_pos",
                    "cond_neg",
                    "sigmas",
                    "latent_image",)

    FUNCTION     = "main"
    CATEGORY     = "RES4LYF/precision"
    DEPRECATED   = True


    def main(self, **kwargs):
        raise RuntimeError("Set Precision Universal was removed in RES4LYF 2.0. Use the ClownOptions Precision node instead.")



class set_precision_advanced:
    def __init__(self):
        pass
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                    "latent_image":     ("LATENT", ),      
                    "global_precision": (["64", "32", "16"], ),
                    "shark_precision":  (["64", "32", "16"], ),
                     },
                }

    RETURN_TYPES = ("LATENT","LATENT","LATENT","LATENT","LATENT",)
    
    RETURN_NAMES = ("passthrough",
                    "latent_cast_to_global",
                    "latent_16",
                    "latent_32",
                    "latent_64",
                    )
    
    FUNCTION     = "main"
    CATEGORY     = "RES4LYF/precision"
    DEPRECATED   = True


    def main(self, **kwargs):
        raise RuntimeError("Set Precision Advanced was removed in RES4LYF 2.0. Use the ClownOptions Precision node instead.")


