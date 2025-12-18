# ComfyUI-QwenVL-Override
# Standalone addon nodes that *reuse upstream presets/config* from ComfyUI-QwenVL,
# but do NOT subclass upstream node classes (to avoid signature mismatches across versions).

import gc
import json
from enum import Enum
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import psutil
import torch
from PIL import Image
from huggingface_hub import snapshot_download
from transformers import AutoModelForVision2Seq, AutoProcessor, AutoTokenizer, BitsAndBytesConfig

import folder_paths


def _find_upstream_node_dir() -> Path:
    """
    Find the upstream ComfyUI-QwenVL folder so this addon always reads presets from upstream config.json.
    Expected layout:
      ComfyUI/custom_nodes/ComfyUI-QwenVL
      ComfyUI/custom_nodes/ComfyUI-QwenVL-Override
    """
    here = Path(__file__).resolve()
    candidates = []
    for p in [here.parent] + list(here.parents)[:10]:
        candidates.append(p.parent / "ComfyUI-QwenVL")
        candidates.append(p / "ComfyUI-QwenVL")
        candidates.append(p.parent.parent / "ComfyUI-QwenVL")
    for c in candidates:
        if (c / "config.json").exists():
            return c
    # Fallback: use our own directory (will still work but presets won't be upstream)
    return Path(__file__).parent


# IMPORTANT: point NODE_DIR/CONFIG_PATH to UPSTREAM (so presets are read from the original plugin)
NODE_DIR = _find_upstream_node_dir()
CONFIG_PATH = NODE_DIR / "config.json"

MODEL_CONFIGS = {}
SYSTEM_PROMPTS = {}

TOOLTIPS = {
    "model_name": "Pick the Qwen-VL checkpoint. First run downloads weights into models/LLM/Qwen-VL, so leave disk space.",
    "quantization": "Precision vs VRAM. FP16 gives the best quality if memory allows; 8-bit suits 8–16 GB GPUs; 4-bit fits 6 GB or lower but is slower.",
    "attention_mode": "auto tries flash-attn v2 when installed and falls back to SDPA. Only override when debugging attention backends.",
    "preset_prompt": "Built-in instruction describing how Qwen-VL should analyze the media input.",
    "custom_prompt": "Optional override—when filled it completely replaces the preset template.",
    "max_tokens": "Maximum number of new tokens to decode. Larger values yield longer answers but consume more time and memory.",
    "keep_model_loaded": "Keeps the model resident in VRAM/RAM after the run so the next prompt skips loading.",
    "seed": "Seed controlling sampling and frame picking; reuse it to reproduce results.",
    "use_torch_compile": "Enable torch.compile('reduce-overhead') on supported CUDA/Torch 2.1+ builds for extra throughput after the first compile.",
    "device": "Force execution on cuda/cpu/mps or leave auto to follow hardware detection.",
    "temperature": "Sampling randomness when num_beams == 1. 0.2–0.4 is focused, 0.7+ is creative.",
    "top_p": "Nucleus sampling cutoff when num_beams == 1. Lower values keep only top tokens; 0.9–0.95 allows more variety.",
    "num_beams": "Beam-search width. Values >1 disable temperature/top_p and trade speed for more stable answers.",
    "repetition_penalty": "Values >1 (e.g., 1.1–1.3) penalize repeated phrases; 1.0 leaves logits untouched.",
    "frame_count": "Number of frames extracted from video inputs before prompting Qwen-VL. More frames provide context but cost time.",
    "preset_prompt_override_text": "Optional override instruction (widget). Used when no override input socket is connected.",
    "preset_prompt_override_input": "Optional override instruction (socket). If connected and non-empty, it takes precedence over the widget.",
    "custom_prompt_input": "Optional custom prompt (socket). If connected and non-empty, it overrides everything (same as upstream custom_prompt).",
}


class Quantization(str, Enum):
    Q4 = "4-bit (VRAM-friendly)"
    Q8 = "8-bit (Balanced)"
    FP16 = "None (FP16)"

    @classmethod
    def get_values(cls):
        return [item.value for item in cls]

    @classmethod
    def from_value(cls, value):
        for item in cls:
            if item.value == value:
                return item
        raise ValueError(f"Unsupported quantization: {value}")


ATTENTION_MODES = ["auto", "flash_attention_2", "sdpa"]


def load_model_configs():
    global MODEL_CONFIGS, SYSTEM_PROMPTS
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
            MODEL_CONFIGS = json.load(fh)
            SYSTEM_PROMPTS = MODEL_CONFIGS.get("_system_prompts", {})
    except Exception as exc:
        print(f"[QwenVL Override] Config load failed: {exc}")
        MODEL_CONFIGS = {}
        SYSTEM_PROMPTS = {}
    custom = NODE_DIR / "custom_models.json"
    if custom.exists():
        try:
            with open(custom, "r", encoding="utf-8") as fh:
                data = json.load(fh) or {}
            models = data.get("hf_models", {}) or data.get("models", {})
            if models:
                MODEL_CONFIGS.update(models)
                print(f"[QwenVL Override] Loaded {len(models)} custom models")
        except Exception as exc:
            print(f"[QwenVL Override] custom_models.json skipped: {exc}")


if not MODEL_CONFIGS:
    load_model_configs()


def _config_mtime() -> float:
    try:
        return CONFIG_PATH.stat().st_mtime
    except Exception:
        return 0.0


def get_device_info():
    gpu = {"available": False, "total_memory": 0, "free_memory": 0}
    device_type = "cpu"
    recommended = "cpu"
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        total = props.total_memory / 1024**3
        gpu = {
            "available": True,
            "total_memory": total,
            "free_memory": total - (torch.cuda.memory_allocated(0) / 1024**3),
        }
        device_type = "nvidia_gpu"
        recommended = "cuda"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device_type = "apple_silicon"
        recommended = "mps"
        gpu = {"available": True, "total_memory": 0, "free_memory": 0}
    sys_mem = psutil.virtual_memory()
    return {
        "gpu": gpu,
        "system_memory": {
            "total": sys_mem.total / 1024**3,
            "available": sys_mem.available / 1024**3,
        },
        "device_type": device_type,
        "recommended_device": recommended,
    }


def flash_attn_available():
    if not torch.cuda.is_available():
        return False
    try:
        import flash_attn  # noqa: F401
    except Exception:
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 8


def resolve_attention_mode(mode):
    if mode == "sdpa":
        return "sdpa"
    if mode == "flash_attention_2":
        if flash_attn_available():
            return "flash_attention_2"
        print("[QwenVL Override] Flash-Attn forced but unavailable, falling back to SDPA")
        return "sdpa"
    if flash_attn_available():
        return "flash_attention_2"
    # keep quiet; upstream prints a line here, but it's noisy
    return "sdpa"


def ensure_model(model_name):
    info = MODEL_CONFIGS.get(model_name)
    if not info:
        raise ValueError(f"Model '{model_name}' not in config")
    repo_id = info["repo_id"]
    models_dir = Path(folder_paths.models_dir) / "LLM" / "Qwen-VL"
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / repo_id.split("/")[-1]
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(target),
        local_dir_use_symlinks=False,
        ignore_patterns=["*.md", ".git*"],
    )
    return str(target)


def enforce_memory(model_name, quantization, device_info):
    info = MODEL_CONFIGS.get(model_name, {})
    requirements = info.get("vram_requirement", {})
    mapping = {
        Quantization.Q4: requirements.get("4bit", 0),
        Quantization.Q8: requirements.get("8bit", 0),
        Quantization.FP16: requirements.get("full", 0),
    }
    needed = mapping.get(quantization, 0)
    if not needed:
        return quantization
    if device_info["recommended_device"] in {"cpu", "mps"}:
        needed *= 1.5
        available = device_info["system_memory"]["available"]
    else:
        available = device_info["gpu"]["free_memory"]
    if needed * 1.2 > available:
        if quantization == Quantization.FP16:
            print("[QwenVL Override] Auto-switch to 8-bit due to VRAM pressure")
            return Quantization.Q8
        if quantization == Quantization.Q8:
            print("[QwenVL Override] Auto-switch to 4-bit due to VRAM pressure")
            return Quantization.Q4
        raise RuntimeError("Insufficient memory for 4-bit mode")
    return quantization


def quantization_config(model_name, quantization):
    info = MODEL_CONFIGS.get(model_name, {})
    if info.get("quantized"):
        return None, None
    if quantization == Quantization.Q4:
        cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        return cfg, None
    if quantization == Quantization.Q8:
        return BitsAndBytesConfig(load_in_8bit=True), None
    return None, torch.float16 if torch.cuda.is_available() else torch.float32


class QwenVLBase:
    def __init__(self):
        self.device_info = get_device_info()
        self.model = None
        self.processor = None
        self.tokenizer = None
        self.current_signature = None
        print(f"[QwenVL Override] Node on {self.device_info['device_type']}")

    def clear(self):
        self.model = None
        self.processor = None
        self.tokenizer = None
        self.current_signature = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load_model(
        self,
        model_name,
        quant_value,
        attention_mode,
        use_compile,
        device_choice,
        keep_model_loaded,
    ):
        quant = enforce_memory(model_name, Quantization.from_value(quant_value), self.device_info)
        attn_impl = resolve_attention_mode(attention_mode)
        device = self.device_info["recommended_device"] if device_choice == "auto" else device_choice
        signature = (model_name, quant.value, attn_impl, device, use_compile)
        if keep_model_loaded and self.model is not None and self.current_signature == signature:
            return
        self.clear()
        model_path = ensure_model(model_name)
        quant_config, dtype = quantization_config(model_name, quant)
        load_kwargs = {
            "device_map": {"": 0} if device == "cuda" and torch.cuda.is_available() else device,
            "dtype": dtype,
            "attn_implementation": attn_impl,
            "use_safetensors": True,
        }
        if quant_config:
            load_kwargs["quantization_config"] = quant_config
        print(f"[QwenVL Override] Loading {model_name} ({quant.value}, attn={attn_impl})")
        self.model = AutoModelForVision2Seq.from_pretrained(model_path, **load_kwargs).eval()
        self.model.config.use_cache = True
        if hasattr(self.model, "generation_config"):
            self.model.generation_config.use_cache = True
        if use_compile and torch.cuda.is_available():
            try:
                self.model = torch.compile(self.model, mode="reduce-overhead")
                print("[QwenVL Override] torch.compile enabled")
            except Exception as exc:
                print(f"[QwenVL Override] torch.compile skipped: {exc}")
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.current_signature = signature

    @staticmethod
    def tensor_to_pil(tensor):
        if tensor is None:
            return None
        if tensor.dim() == 4:
            tensor = tensor[0]
        array = (tensor.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        return Image.fromarray(array)

    @torch.no_grad()
    def generate(
        self,
        prompt_text,
        image,
        video,
        frame_count,
        max_tokens,
        temperature,
        top_p,
        num_beams,
        repetition_penalty,
    ):
        conversation = [{"role": "user", "content": []}]
        if image is not None:
            conversation[0]["content"].append({"type": "image", "image": self.tensor_to_pil(image)})
        if video is not None:
            frames = [self.tensor_to_pil(frame) for frame in video]
            if len(frames) > frame_count:
                idx = np.linspace(0, len(frames) - 1, frame_count, dtype=int)
                frames = [frames[i] for i in idx]
            if frames:
                conversation[0]["content"].append({"type": "video", "video": frames})
        conversation[0]["content"].append({"type": "text", "text": prompt_text})
        chat = self.processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
        images = [item["image"] for item in conversation[0]["content"] if item["type"] == "image"]
        video_frames = [frame for item in conversation[0]["content"] if item["type"] == "video" for frame in item["video"]]
        videos = [video_frames] if video_frames else None
        processed = self.processor(text=chat, images=images or None, videos=videos, return_tensors="pt")
        model_device = next(self.model.parameters()).device
        model_inputs = {k: (v.to(model_device) if torch.is_tensor(v) else v) for k, v in processed.items()}
        stop_tokens = [self.tokenizer.eos_token_id]
        if hasattr(self.tokenizer, "eot_id") and self.tokenizer.eot_id is not None:
            stop_tokens.append(self.tokenizer.eot_id)
        kwargs = {
            "max_new_tokens": max_tokens,
            "repetition_penalty": repetition_penalty,
            "num_beams": num_beams,
            "eos_token_id": stop_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if num_beams == 1:
            kwargs.update({"do_sample": True, "temperature": temperature, "top_p": top_p})
        else:
            kwargs["do_sample"] = False
        outputs = self.model.generate(**model_inputs, **kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        input_len = model_inputs["input_ids"].shape[-1]
        text = self.tokenizer.decode(outputs[0, input_len:], skip_special_tokens=True)
        return text.strip()

    def run(
        self,
        model_name,
        quantization,
        preset_prompt,
        custom_prompt,
        preset_prompt_override_text,
        preset_prompt_override_input,
        custom_prompt_input,
        image,
        video,
        frame_count,
        max_tokens,
        temperature,
        top_p,
        num_beams,
        repetition_penalty,
        seed,
        keep_model_loaded,
        attention_mode,
        use_torch_compile,
        device,
    ):
        # Reload configs each run so dropdown + templates always reflect upstream config.json
        load_model_configs()

        torch.manual_seed(seed)

        # Determine override value (socket > widget)
        override_val = ""
        if custom_prompt_input is not None and str(custom_prompt_input).strip():
            # behave like upstream: custom prompt overrides everything
            instruction = str(custom_prompt_input).strip()
        else:
            instruction = SYSTEM_PROMPTS.get(preset_prompt, preset_prompt)

            if preset_prompt_override_input is not None and str(preset_prompt_override_input).strip():
                override_val = str(preset_prompt_override_input).strip()
            elif preset_prompt_override_text and str(preset_prompt_override_text).strip():
                override_val = str(preset_prompt_override_text).strip()

            if override_val:
                instruction = SYSTEM_PROMPTS.get(override_val, override_val)

            if custom_prompt and str(custom_prompt).strip():
                instruction = str(custom_prompt).strip()

        self.load_model(
            model_name,
            quantization,
            attention_mode,
            use_torch_compile,
            device,
            keep_model_loaded,
        )
        try:
            text = self.generate(
                instruction,
                image,
                video,
                frame_count,
                max_tokens,
                temperature,
                top_p,
                num_beams,
                repetition_penalty,
            )
            return (text,)
        finally:
            if not keep_model_loaded:
                self.clear()


def _is_changed_hash(**kwargs) -> int:
    # Ensure ComfyUI re-executes when any relevant input changes (fixes "stuck output")
    cfg = _config_mtime()
    key = (
        str(kwargs.get("model_name", "")),
        str(kwargs.get("quantization", "")),
        str(kwargs.get("attention_mode", "")),
        str(kwargs.get("preset_prompt", "")),
        str(kwargs.get("custom_prompt", "")),
        str(kwargs.get("preset_prompt_override_text", "")),
        str(kwargs.get("preset_prompt_override_input", "")),
        str(kwargs.get("custom_prompt_input", "")),
        int(kwargs.get("max_tokens", 0)),
        int(kwargs.get("seed", 0)),
        bool(kwargs.get("keep_model_loaded", True)),
        cfg,
    )
    return hash(key)


def _is_changed_hash_adv(**kwargs) -> int:
    cfg = _config_mtime()
    key = (
        str(kwargs.get("model_name", "")),
        str(kwargs.get("quantization", "")),
        str(kwargs.get("attention_mode", "")),
        str(kwargs.get("device", "")),
        bool(kwargs.get("use_torch_compile", False)),
        str(kwargs.get("preset_prompt", "")),
        str(kwargs.get("custom_prompt", "")),
        str(kwargs.get("preset_prompt_override_text", "")),
        str(kwargs.get("preset_prompt_override_input", "")),
        str(kwargs.get("custom_prompt_input", "")),
        int(kwargs.get("max_tokens", 0)),
        float(kwargs.get("temperature", 0.0)),
        float(kwargs.get("top_p", 0.0)),
        int(kwargs.get("num_beams", 0)),
        float(kwargs.get("repetition_penalty", 0.0)),
        int(kwargs.get("frame_count", 0)),
        int(kwargs.get("seed", 0)),
        bool(kwargs.get("keep_model_loaded", True)),
        cfg,
    )
    return hash(key)


class AILab_QwenVL_Override(QwenVLBase):
    @classmethod
    def INPUT_TYPES(cls):
        load_model_configs()
        models = [name for name in MODEL_CONFIGS.keys() if not name.startswith("_")]
        default_model = models[0] if models else "Qwen3-VL-4B-Instruct"
        prompts = MODEL_CONFIGS.get("_preset_prompts", ["Describe this image in detail."])
        preferred_prompt = "🖼️ Detailed Description"
        default_prompt = preferred_prompt if preferred_prompt in prompts else prompts[0]

        return {
            "required": {
                "model_name": (models, {"default": default_model, "tooltip": TOOLTIPS["model_name"]}),
                "quantization": (Quantization.get_values(), {"default": Quantization.FP16.value, "tooltip": TOOLTIPS["quantization"]}),
                "attention_mode": (ATTENTION_MODES, {"default": "auto", "tooltip": TOOLTIPS["attention_mode"]}),
                "preset_prompt": (prompts, {"default": default_prompt, "tooltip": TOOLTIPS["preset_prompt"]}),
                "custom_prompt": ("STRING", {"default": "", "multiline": True, "tooltip": TOOLTIPS["custom_prompt"]}),
                # Widget text (works without any wiring)
                "preset_prompt_override_text": ("STRING", {"default": "", "multiline": True, "tooltip": TOOLTIPS["preset_prompt_override_text"]}),
                "max_tokens": ("INT", {"default": 512, "min": 64, "max": 2048, "tooltip": TOOLTIPS["max_tokens"]}),
                "keep_model_loaded": ("BOOLEAN", {"default": True, "tooltip": TOOLTIPS["keep_model_loaded"]}),
                "seed": ("INT", {"default": 1, "min": 1, "max": 2**32 - 1, "tooltip": TOOLTIPS["seed"]}),
            },
            "optional": {
                # Optional sockets (so disconnecting truly resets)
                "preset_prompt_override_input": ("STRING", {"forceInput": True, "tooltip": TOOLTIPS["preset_prompt_override_input"]}),
                "custom_prompt_input": ("STRING", {"forceInput": True, "tooltip": TOOLTIPS["custom_prompt_input"]}),
                "image": ("IMAGE",),
                "video": ("IMAGE",),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return _is_changed_hash(**kwargs)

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
        preset_prompt_override_text,
        attention_mode,
        max_tokens,
        keep_model_loaded,
        seed,
        preset_prompt_override_input=None,
        custom_prompt_input=None,
        image=None,
        video=None,
    ):
        return self.run(
            model_name,
            quantization,
            preset_prompt,
            custom_prompt,
            preset_prompt_override_text,
            preset_prompt_override_input,
            custom_prompt_input,
            image,
            video,
            16,
            max_tokens,
            0.6,
            0.9,
            1,
            1.2,
            seed,
            keep_model_loaded,
            attention_mode,
            False,
            "auto",
        )


class AILab_QwenVL_Override_Advanced(QwenVLBase):
    @classmethod
    def INPUT_TYPES(cls):
        load_model_configs()
        models = [name for name in MODEL_CONFIGS.keys() if not name.startswith("_")]
        default_model = models[0] if models else "Qwen3-VL-4B-Instruct"
        prompts = MODEL_CONFIGS.get("_preset_prompts", ["Describe this image in detail."])
        preferred_prompt = "🖼️ Detailed Description"
        default_prompt = preferred_prompt if preferred_prompt in prompts else prompts[0]

        return {
            "required": {
                "model_name": (models, {"default": default_model, "tooltip": TOOLTIPS["model_name"]}),
                "quantization": (Quantization.get_values(), {"default": Quantization.FP16.value, "tooltip": TOOLTIPS["quantization"]}),
                "attention_mode": (ATTENTION_MODES, {"default": "auto", "tooltip": TOOLTIPS["attention_mode"]}),
                "use_torch_compile": ("BOOLEAN", {"default": False, "tooltip": TOOLTIPS["use_torch_compile"]}),
                "device": (["auto", "cuda", "cpu", "mps"], {"default": "auto", "tooltip": TOOLTIPS["device"]}),
                "preset_prompt": (prompts, {"default": default_prompt, "tooltip": TOOLTIPS["preset_prompt"]}),
                "custom_prompt": ("STRING", {"default": "", "multiline": True, "tooltip": TOOLTIPS["custom_prompt"]}),
                "preset_prompt_override_text": ("STRING", {"default": "", "multiline": True, "tooltip": TOOLTIPS["preset_prompt_override_text"]}),
                "max_tokens": ("INT", {"default": 512, "min": 64, "max": 4096, "tooltip": TOOLTIPS["max_tokens"]}),
                "temperature": ("FLOAT", {"default": 0.6, "min": 0.1, "max": 1.0, "tooltip": TOOLTIPS["temperature"]}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "tooltip": TOOLTIPS["top_p"]}),
                "num_beams": ("INT", {"default": 1, "min": 1, "max": 8, "tooltip": TOOLTIPS["num_beams"]}),
                "repetition_penalty": ("FLOAT", {"default": 1.2, "min": 0.5, "max": 2.0, "tooltip": TOOLTIPS["repetition_penalty"]}),
                "frame_count": ("INT", {"default": 16, "min": 1, "max": 64, "tooltip": TOOLTIPS["frame_count"]}),
                "keep_model_loaded": ("BOOLEAN", {"default": True, "tooltip": TOOLTIPS["keep_model_loaded"]}),
                "seed": ("INT", {"default": 1, "min": 1, "max": 2**32 - 1, "tooltip": TOOLTIPS["seed"]}),
            },
            "optional": {
                "preset_prompt_override_input": ("STRING", {"forceInput": True, "tooltip": TOOLTIPS["preset_prompt_override_input"]}),
                "custom_prompt_input": ("STRING", {"forceInput": True, "tooltip": TOOLTIPS["custom_prompt_input"]}),
                "image": ("IMAGE",),
                "video": ("IMAGE",),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return _is_changed_hash_adv(**kwargs)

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
        preset_prompt_override_text,
        max_tokens,
        temperature,
        top_p,
        num_beams,
        repetition_penalty,
        frame_count,
        keep_model_loaded,
        seed,
        preset_prompt_override_input=None,
        custom_prompt_input=None,
        image=None,
        video=None,
    ):
        return self.run(
            model_name,
            quantization,
            preset_prompt,
            custom_prompt,
            preset_prompt_override_text,
            preset_prompt_override_input,
            custom_prompt_input,
            image,
            video,
            frame_count,
            max_tokens,
            temperature,
            top_p,
            num_beams,
            repetition_penalty,
            seed,
            keep_model_loaded,
            attention_mode,
            use_torch_compile,
            device,
        )


NODE_CLASS_MAPPINGS = {
    "AILab_QwenVL_Override": AILab_QwenVL_Override,
    "AILab_QwenVL_Override_Advanced": AILab_QwenVL_Override_Advanced,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AILab_QwenVL_Override": "QwenVL Override",
    "AILab_QwenVL_Override_Advanced": "QwenVL Override (Advanced)",
}
