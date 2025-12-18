from pathlib import Path
import importlib.util

# QwenVL Override addon for ComfyUI
# Depends on upstream: ComfyUI/custom_nodes/ComfyUI-QwenVL (1038lab/ComfyUI-QwenVL)
# License note: upstream is GPL-3.0; this addon should be distributed under GPL-3.0 as well.

CUSTOM_NODES_DIR = Path(__file__).resolve().parent.parent
UPSTREAM_DIR = CUSTOM_NODES_DIR / "ComfyUI-QwenVL"
UPSTREAM_FILE = UPSTREAM_DIR / "AILab_QwenVL.py"

if not UPSTREAM_FILE.exists():
    raise RuntimeError(
        "[QwenVL Override] Upstream not found. Expected: "
        f"{UPSTREAM_FILE}. Make sure 'ComfyUI-QwenVL' is installed next to this addon."
    )

_spec = importlib.util.spec_from_file_location("qwenvl_upstream", str(UPSTREAM_FILE))
_up = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
_spec.loader.exec_module(_up)

# Ensure configs are loaded
if not getattr(_up, "MODEL_CONFIGS", None):
    _up.load_model_configs()

Quantization = _up.Quantization
ATTENTION_MODES = _up.ATTENTION_MODES

# Copy tooltips so we don't mutate upstream dict in place
TOOLTIPS = dict(getattr(_up, "TOOLTIPS", {}))

MODEL_CONFIGS = _up.MODEL_CONFIGS
SYSTEM_PROMPTS = _up.SYSTEM_PROMPTS

TOOLTIPS["preset_prompt_override"] = (
    "Optional runtime override for the preset instruction. "
    "If non-empty, it replaces the dropdown preset. "
    "If it matches a preset name, that preset template is used; otherwise the text is used as the full instruction."
)


class QwenVLOverrideBase(_up.QwenVLBase):
    def _resolve_instruction(self, preset_prompt: str, custom_prompt: str, preset_prompt_override: str) -> str:
        instruction = SYSTEM_PROMPTS.get(preset_prompt, preset_prompt)

        if preset_prompt_override and str(preset_prompt_override).strip():
            candidate = str(preset_prompt_override).strip()
            instruction = SYSTEM_PROMPTS.get(candidate, candidate)

        if custom_prompt and str(custom_prompt).strip():
            instruction = str(custom_prompt).strip()

        return instruction


class AILab_QwenVL_Override(QwenVLOverrideBase):
    @classmethod
    def INPUT_TYPES(cls):
        models = [name for name in MODEL_CONFIGS.keys() if not name.startswith("_")]
        default_model = models[0] if models else "Qwen3-VL-4B-Instruct"
        prompts = MODEL_CONFIGS.get("_preset_prompts", ["Describe this image in detail."])
        preferred_prompt = "🖼️ Detailed Description"
        default_prompt = preferred_prompt if preferred_prompt in prompts else prompts[0]
        return {
            "required": {
                "model_name": (models, {"default": default_model, "tooltip": TOOLTIPS.get("model_name", "")}),
                "quantization": (Quantization.get_values(), {"default": Quantization.FP16.value, "tooltip": TOOLTIPS.get("quantization", "")}),
                "attention_mode": (ATTENTION_MODES, {"default": "auto", "tooltip": TOOLTIPS.get("attention_mode", "")}),
                "preset_prompt": (prompts, {"default": default_prompt, "tooltip": TOOLTIPS.get("preset_prompt", "")}),
                "custom_prompt": ("STRING", {"default": "", "multiline": True, "tooltip": TOOLTIPS.get("custom_prompt", "")}),
                "preset_prompt_override": ("STRING", {"default": "", "multiline": True, "tooltip": TOOLTIPS["preset_prompt_override"]}),
                "max_tokens": ("INT", {"default": 512, "min": 64, "max": 2048, "tooltip": TOOLTIPS.get("max_tokens", "")}),
                "keep_model_loaded": ("BOOLEAN", {"default": True, "tooltip": TOOLTIPS.get("keep_model_loaded", "")}),
                "seed": ("INT", {"default": 1, "min": 1, "max": 2**32 - 1, "tooltip": TOOLTIPS.get("seed", "")}),
            },
            "optional": {
                "image": ("IMAGE",),
                "video": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("RESPONSE",)
    FUNCTION = "process"
    CATEGORY = "🧪AILab/QwenVL"

    def process(
        self,
        model_name,
        quantization,
        preset_prompt,
        custom_prompt,
        preset_prompt_override,
        attention_mode,
        max_tokens,
        keep_model_loaded,
        seed,
        image=None,
        video=None,
    ):
        prompt = self._resolve_instruction(preset_prompt, custom_prompt, preset_prompt_override)

        self.load_model(
            model_name=model_name,
            quant_value=quantization,
            attention_mode=attention_mode,
            use_compile=False,
            device_choice="auto",
            keep_model_loaded=keep_model_loaded,
        )

        try:
            text = self.generate(
                prompt_text=prompt,
                image=image,
                video=video,
                frame_count=16,
                max_tokens=max_tokens,
                temperature=0.6,
                top_p=0.9,
                num_beams=1,
                repetition_penalty=1.2,
            )
            return (text,)
        finally:
            if not keep_model_loaded:
                self.clear()


class AILab_QwenVL_Override_Advanced(QwenVLOverrideBase):
    @classmethod
    def INPUT_TYPES(cls):
        models = [name for name in MODEL_CONFIGS.keys() if not name.startswith("_")]
        default_model = models[0] if models else "Qwen3-VL-4B-Instruct"
        prompts = MODEL_CONFIGS.get("_preset_prompts", ["Describe this image in detail."])
        preferred_prompt = "🖼️ Detailed Description"
        default_prompt = preferred_prompt if preferred_prompt in prompts else prompts[0]
        return {
            "required": {
                "model_name": (models, {"default": default_model, "tooltip": TOOLTIPS.get("model_name", "")}),
                "quantization": (Quantization.get_values(), {"default": Quantization.FP16.value, "tooltip": TOOLTIPS.get("quantization", "")}),
                "attention_mode": (ATTENTION_MODES, {"default": "auto", "tooltip": TOOLTIPS.get("attention_mode", "")}),
                "use_torch_compile": ("BOOLEAN", {"default": False, "tooltip": TOOLTIPS.get("use_torch_compile", "")}),
                "device": (["auto", "cuda", "cpu", "mps"], {"default": "auto", "tooltip": TOOLTIPS.get("device", "")}),
                "preset_prompt": (prompts, {"default": default_prompt, "tooltip": TOOLTIPS.get("preset_prompt", "")}),
                "custom_prompt": ("STRING", {"default": "", "multiline": True, "tooltip": TOOLTIPS.get("custom_prompt", "")}),
                "preset_prompt_override": ("STRING", {"default": "", "multiline": True, "tooltip": TOOLTIPS["preset_prompt_override"]}),
                "max_tokens": ("INT", {"default": 512, "min": 64, "max": 4096, "tooltip": TOOLTIPS.get("max_tokens", "")}),
                "temperature": ("FLOAT", {"default": 0.6, "min": 0.1, "max": 1.0, "tooltip": TOOLTIPS.get("temperature", "")}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "tooltip": TOOLTIPS.get("top_p", "")}),
                "num_beams": ("INT", {"default": 1, "min": 1, "max": 8, "tooltip": TOOLTIPS.get("num_beams", "")}),
                "repetition_penalty": ("FLOAT", {"default": 1.2, "min": 0.5, "max": 2.0, "tooltip": TOOLTIPS.get("repetition_penalty", "")}),
                "frame_count": ("INT", {"default": 16, "min": 1, "max": 64, "tooltip": TOOLTIPS.get("frame_count", "")}),
                "keep_model_loaded": ("BOOLEAN", {"default": True, "tooltip": TOOLTIPS.get("keep_model_loaded", "")}),
                "seed": ("INT", {"default": 1, "min": 1, "max": 2**32 - 1, "tooltip": TOOLTIPS.get("seed", "")}),
            },
            "optional": {
                "image": ("IMAGE",),
                "video": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("RESPONSE",)
    FUNCTION = "process"
    CATEGORY = "🧪AILab/QwenVL"

    def process(
        self,
        model_name,
        quantization,
        attention_mode,
        use_torch_compile,
        device,
        preset_prompt,
        custom_prompt,
        preset_prompt_override,
        max_tokens,
        temperature,
        top_p,
        num_beams,
        repetition_penalty,
        frame_count,
        keep_model_loaded,
        seed,
        image=None,
        video=None,
    ):
        prompt = self._resolve_instruction(preset_prompt, custom_prompt, preset_prompt_override)

        self.load_model(
            model_name=model_name,
            quant_value=quantization,
            attention_mode=attention_mode,
            use_compile=use_torch_compile,
            device_choice=device,
            keep_model_loaded=keep_model_loaded,
        )

        try:
            text = self.generate(
                prompt_text=prompt,
                image=image,
                video=video,
                frame_count=frame_count,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                num_beams=num_beams,
                repetition_penalty=repetition_penalty,
            )
            return (text,)
        finally:
            if not keep_model_loaded:
                self.clear()


NODE_CLASS_MAPPINGS = {
    "AILab_QwenVL_Override": AILab_QwenVL_Override,
    "AILab_QwenVL_Override_Advanced": AILab_QwenVL_Override_Advanced,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AILab_QwenVL_Override": "QwenVL Override",
    "AILab_QwenVL_Override_Advanced": "QwenVL Override (Advanced)",
}
