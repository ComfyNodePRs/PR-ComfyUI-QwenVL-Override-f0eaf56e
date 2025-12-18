from __future__ import annotations

from pathlib import Path
import importlib.util
import torch

"""
ComfyUI-QwenVL-Override

Adds nodes:
- QwenVL Override
- QwenVL Override (Advanced)

Fixes the common 'stuck output / stale presets' issues by:
- Not holding stale references to upstream MODEL_CONFIGS / SYSTEM_PROMPTS (upstream replaces these dicts on reload).
- Forcing ComfyUI to re-run when relevant inputs change (IS_CHANGED includes text fields).
- Always reading presets from upstream config.json (the dropdown comes from upstream _preset_prompts and templates from _system_prompts).
"""

def _find_upstream_file() -> Path:
    """
    Locate upstream ComfyUI-QwenVL/AILab_QwenVL.py.
    Supports typical layouts and common zip nesting mistakes.
    """
    here = Path(__file__).resolve()
    candidates = []

    # Walk up a few levels and check likely locations
    for p in [here.parent] + list(here.parents)[:10]:
        # Typical: .../custom_nodes/ComfyUI-QwenVL-Override/qwenvl_override.py
        candidates.append(p.parent / "ComfyUI-QwenVL" / "AILab_QwenVL.py")
        # If already at custom_nodes
        candidates.append(p / "ComfyUI-QwenVL" / "AILab_QwenVL.py")
        # Nested repo case
        candidates.append(p.parent.parent / "ComfyUI-QwenVL" / "AILab_QwenVL.py")

    for c in candidates:
        if c.exists():
            return c

    raise RuntimeError(
        "[QwenVL Override] Upstream not found.\n"
        "Install upstream next to this addon:\n"
        "  ComfyUI/custom_nodes/ComfyUI-QwenVL/AILab_QwenVL.py"
    )

UPSTREAM_FILE = _find_upstream_file()

_spec = importlib.util.spec_from_file_location("qwenvl_upstream", str(UPSTREAM_FILE))
_up = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
_spec.loader.exec_module(_up)

# Keep references to upstream constants that are stable
Quantization = _up.Quantization
ATTENTION_MODES = _up.ATTENTION_MODES

def _reload_upstream():
    """
    Reload upstream config.json into upstream globals.
    IMPORTANT: upstream assigns NEW dicts to MODEL_CONFIGS/SYSTEM_PROMPTS, so we must read them off `_up` after reloading.
    """
    _up.load_model_configs()
    model_configs = _up.MODEL_CONFIGS
    system_prompts = _up.SYSTEM_PROMPTS
    return model_configs, system_prompts

def _upstream_config_mtime() -> float:
    # Best-effort: find upstream config.json (defined in upstream module)
    config_path = getattr(_up, "CONFIG_PATH", None)
    if config_path is None:
        return 0.0
    try:
        return Path(config_path).stat().st_mtime
    except Exception:
        return 0.0

def _models_list():
    model_configs, _ = _reload_upstream()
    return [name for name in model_configs.keys() if not name.startswith("_")]

def _prompts_list():
    model_configs, _ = _reload_upstream()
    return model_configs.get("_preset_prompts", ["Describe this image in detail."])

def _tooltips():
    # Copy tooltips so we don't mutate upstream dict in place
    tips = dict(getattr(_up, "TOOLTIPS", {}))
    tips["preset_prompt_override"] = (
        "Runtime override for the preset instruction. "
        "If non-empty, it replaces the dropdown preset. "
        "If it matches a preset name, that preset template is used; otherwise the text is used as the full instruction."
    )
    return tips

def _resolve_instruction(preset_prompt: str, custom_prompt: str, preset_prompt_override: str) -> str:
    _, system_prompts = _reload_upstream()

    # Dropdown preset key -> template text (or fallback to the key itself)
    instruction = system_prompts.get(preset_prompt, preset_prompt)

    # Runtime override: if matches a preset key, use template; else treat as raw instruction text
    if preset_prompt_override and str(preset_prompt_override).strip():
        candidate = str(preset_prompt_override).strip()
        instruction = system_prompts.get(candidate, candidate)

    # Upstream behavior: custom_prompt overrides everything if filled
    if custom_prompt and str(custom_prompt).strip():
        instruction = str(custom_prompt).strip()

    return instruction

def _changed_hash(**kwargs) -> int:
    # Include config mtime so edits to upstream config.json are noticed (useful while testing presets)
    cfg_mtime = _upstream_config_mtime()
    key = (
        str(kwargs.get("model_name", "")),
        str(kwargs.get("quantization", "")),
        str(kwargs.get("attention_mode", "")),
        str(kwargs.get("device", "")),
        bool(kwargs.get("use_torch_compile", False)),
        str(kwargs.get("preset_prompt", "")),
        str(kwargs.get("custom_prompt", "")),
        str(kwargs.get("preset_prompt_override", "")),
        int(kwargs.get("seed", 0)),
        int(kwargs.get("max_tokens", 0)),
        float(kwargs.get("temperature", 0.0)),
        float(kwargs.get("top_p", 0.0)),
        int(kwargs.get("num_beams", 0)),
        float(kwargs.get("repetition_penalty", 0.0)),
        int(kwargs.get("frame_count", 0)),
        bool(kwargs.get("keep_model_loaded", True)),
        cfg_mtime,
    )
    return hash(key)

class AILab_QwenVL_Override(_up.QwenVLBase):
    @classmethod
    def INPUT_TYPES(cls):
        tips = _tooltips()
        models = _models_list()
        prompts = _prompts_list()

        default_model = models[0] if models else "Qwen3-VL-4B-Instruct"
        preferred_prompt = "🖼️ Detailed Description"
        default_prompt = preferred_prompt if preferred_prompt in prompts else prompts[0]

        return {
            "required": {
                "model_name": (models, {"default": default_model, "tooltip": tips.get("model_name", "")}),
                "quantization": (Quantization.get_values(), {"default": Quantization.FP16.value, "tooltip": tips.get("quantization", "")}),
                "attention_mode": (ATTENTION_MODES, {"default": "auto", "tooltip": tips.get("attention_mode", "")}),
                "preset_prompt": (prompts, {"default": default_prompt, "tooltip": tips.get("preset_prompt", "")}),
                "custom_prompt": ("STRING", {"default": "", "multiline": True, "tooltip": tips.get("custom_prompt", "")}),
                "preset_prompt_override": ("STRING", {"default": "", "multiline": True, "tooltip": tips["preset_prompt_override"]}),
                "max_tokens": ("INT", {"default": 512, "min": 64, "max": 2048, "tooltip": tips.get("max_tokens", "")}),
                "keep_model_loaded": ("BOOLEAN", {"default": True, "tooltip": tips.get("keep_model_loaded", "")}),
                "seed": ("INT", {"default": 1, "min": 1, "max": 2**32 - 1, "tooltip": tips.get("seed", "")}),
            },
            "optional": {
                "image": ("IMAGE",),
                "video": ("IMAGE",),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return _changed_hash(**kwargs)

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
        # Make sampling deterministic if desired (and ensure changes to text still matter)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        prompt = _resolve_instruction(preset_prompt, custom_prompt, preset_prompt_override)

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

class AILab_QwenVL_Override_Advanced(_up.QwenVLBase):
    @classmethod
    def INPUT_TYPES(cls):
        tips = _tooltips()
        models = _models_list()
        prompts = _prompts_list()

        default_model = models[0] if models else "Qwen3-VL-4B-Instruct"
        preferred_prompt = "🖼️ Detailed Description"
        default_prompt = preferred_prompt if preferred_prompt in prompts else prompts[0]

        return {
            "required": {
                "model_name": (models, {"default": default_model, "tooltip": tips.get("model_name", "")}),
                "quantization": (Quantization.get_values(), {"default": Quantization.FP16.value, "tooltip": tips.get("quantization", "")}),
                "attention_mode": (ATTENTION_MODES, {"default": "auto", "tooltip": tips.get("attention_mode", "")}),
                "use_torch_compile": ("BOOLEAN", {"default": False, "tooltip": tips.get("use_torch_compile", "")}),
                "device": (["auto", "cuda", "cpu", "mps"], {"default": "auto", "tooltip": tips.get("device", "")}),
                "preset_prompt": (prompts, {"default": default_prompt, "tooltip": tips.get("preset_prompt", "")}),
                "custom_prompt": ("STRING", {"default": "", "multiline": True, "tooltip": tips.get("custom_prompt", "")}),
                "preset_prompt_override": ("STRING", {"default": "", "multiline": True, "tooltip": tips["preset_prompt_override"]}),
                "max_tokens": ("INT", {"default": 512, "min": 64, "max": 4096, "tooltip": tips.get("max_tokens", "")}),
                "temperature": ("FLOAT", {"default": 0.6, "min": 0.1, "max": 1.0, "tooltip": tips.get("temperature", "")}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "tooltip": tips.get("top_p", "")}),
                "num_beams": ("INT", {"default": 1, "min": 1, "max": 8, "tooltip": tips.get("num_beams", "")}),
                "repetition_penalty": ("FLOAT", {"default": 1.2, "min": 0.5, "max": 2.0, "tooltip": tips.get("repetition_penalty", "")}),
                "frame_count": ("INT", {"default": 16, "min": 1, "max": 64, "tooltip": tips.get("frame_count", "")}),
                "keep_model_loaded": ("BOOLEAN", {"default": True, "tooltip": tips.get("keep_model_loaded", "")}),
                "seed": ("INT", {"default": 1, "min": 1, "max": 2**32 - 1, "tooltip": tips.get("seed", "")}),
            },
            "optional": {
                "image": ("IMAGE",),
                "video": ("IMAGE",),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return _changed_hash(**kwargs)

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
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        prompt = _resolve_instruction(preset_prompt, custom_prompt, preset_prompt_override)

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
