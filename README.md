# ComfyUI-QwenVL-Override

Adds two nodes:

- **QwenVL Override**
- **QwenVL Override (Advanced)**

They behave like the upstream QwenVL nodes, but add a `preset_prompt_override` text box that can override the dropdown preset at runtime (without editing upstream `config.json`).

## Install

1. Install upstream first (required):
   - `ComfyUI/custom_nodes/ComfyUI-QwenVL`

2. Install this addon next to it:
   - `ComfyUI/custom_nodes/ComfyUI-QwenVL-Override`

3. Restart ComfyUI (and hard-refresh your browser).

## Notes

If outputs ever look “stuck”, this addon forces re-execution when:
- `preset_prompt`, `custom_prompt`, or `preset_prompt_override` changes
- relevant generation settings change
- upstream `config.json` timestamp changes (useful while editing presets)
