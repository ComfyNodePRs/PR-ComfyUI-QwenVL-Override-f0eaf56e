# ComfyUI-QwenVL-Override

Adds two new nodes:

- **QwenVL Override**
- **QwenVL Override (Advanced)**

They behave like the upstream QwenVL nodes, but add a `preset_prompt_override` text box that can override the dropdown preset at runtime.

## Install

1. Install upstream first (required):
   - `ComfyUI/custom_nodes/ComfyUI-QwenVL`

2. Install this addon next to it:
   - place this folder at `ComfyUI/custom_nodes/ComfyUI-QwenVL-Override`

3. Restart ComfyUI.

## How `preset_prompt_override` works

- If empty: uses the dropdown `preset_prompt`
- If equals a preset name (e.g. `🖼️ Simple Description`): uses that preset template from upstream `config.json`
- Otherwise: uses the override text as the full instruction
