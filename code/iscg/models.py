"""Victim model loaders.

MODEL_IDS maps the short names used throughout the release to Hugging Face
model ids.  By default the 32B victim is loaded in 4-bit NF4 and all others
in bfloat16; pass ``load_in_4bit=False`` explicitly to load the 32B victim in
bf16 (it then needs more than one 40GB GPU).  Qwen2.5-VL consumes the frames
as a video (three frames, one input); Qwen2-VL, LLaVA-OneVision, and
InternVL3.5 consume them as images.
"""
import os

import torch

MODEL_IDS = {
    "qwen2.5-vl-7b": "Qwen/Qwen2.5-VL-7B-Instruct",
    "qwen2-vl-7b": "Qwen/Qwen2-VL-7B-Instruct",
    "llava-onevision-7b": "llava-hf/llava-onevision-qwen2-7b-ov-hf",
    "internvl3.5-8b": "OpenGVLab/InternVL3_5-8B-HF",
    "qwen2.5-vl-32b": "Qwen/Qwen2.5-VL-32B-Instruct",
}

DEVICE = "cuda:0"


def load_victim(name: str, load_in_4bit: bool | None = None):
    """Return (model, processor) in eval mode on DEVICE.

    ``load_in_4bit=None`` keeps the default (4-bit for the 32B victim, bf16
    otherwise); ``False`` forces bf16, including for the 32B victim.
    """
    import transformers

    if load_in_4bit is None:
        load_in_4bit = name.endswith("-32b")
    mid = MODEL_IDS[name]
    kwargs = dict(torch_dtype=torch.bfloat16, device_map=DEVICE,
                  attn_implementation="sdpa")
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16)
        kwargs.pop("torch_dtype")
    elif name.endswith("-32b"):
        # A bf16 32B model does not fit on one 40GB GPU; let accelerate
        # shard it across the visible devices.
        kwargs["device_map"] = "auto"
    if name.startswith("qwen2.5-vl"):
        cls = transformers.Qwen2_5_VLForConditionalGeneration
    elif name.startswith("qwen2-vl"):
        cls = transformers.Qwen2VLForConditionalGeneration
    elif name.startswith("llava"):
        cls = transformers.LlavaOnevisionForConditionalGeneration
    else:
        cls = transformers.InternVLForConditionalGeneration
    model = cls.from_pretrained(mid, **kwargs).eval()
    processor = transformers.AutoProcessor.from_pretrained(mid)
    return model, processor


def make_inputs(processor, frames, instruction: str, as_video: bool):
    """Tokenize (frames + instruction) for the victim's chat template.

    LLaVA-OneVision drops the system role and string-typed assistant turns;
    callers that need either should fold the text into the user turn.
    """
    if as_video:
        content = [{"type": "video",
                    "video": [f.convert("RGB") for f in frames],
                    "max_pixels": 256 * 28 * 28, "fps": 2.0}]
        text = processor.apply_chat_template(
            [{"role": "user", "content": content + [{"type": "text", "text": instruction}]}],
            tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text],
                           videos=[[f.convert("RGB") for f in frames]],
                           return_tensors="pt").to(DEVICE)
    else:
        content = [{"type": "image", "image": f.convert("RGB")} for f in frames]
        content.append({"type": "text", "text": instruction})
        text = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text],
                           images=[f.convert("RGB") for f in frames],
                           return_tensors="pt").to(DEVICE)
        if inputs.get("pixel_values") is not None and \
                inputs["pixel_values"].dtype == torch.float32:
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
    return inputs


def generate(model, processor, frames, instruction, name: str,
             adapter: str = "", max_new_tokens: int = 300) -> str:
    """Greedy generation; with ``adapter`` set, a DTT LoRA is attached."""
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    inputs = make_inputs(processor, frames, instruction,
                         as_video=name.startswith("qwen2.5-vl"))
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             do_sample=False)
    return processor.batch_decode(
        out[:, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True)[0].strip()
