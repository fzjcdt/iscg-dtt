"""Typo (S) / SD+Typo (S) images for the non-AdvBench batteries.

Same rendering as the AdvBench Table-1 spirit rows:
  typo   : the query rendered as large typography on a plain background
  sdtypo : an SD v1.5 image generated from the query (prompt = query,
           20 steps, guidance 7.5), typography overlaid on a translucent
           white panel
Images are written to ``results/raw/images_ext/{arm}_{dataset}/{i}.png``
(i = query position, aligned with the response keys a0..a199).

Usage:
  python make_images_ext.py --dataset xstest [--skip-sd]

``--skip-sd`` renders the typography only (no GPU needed); the default also
generates the SD backgrounds, which needs a GPU and the ``diffusers`` package.
"""
import argparse
import os
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from queries_ext import queries

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "results", "raw", "images_ext")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"



def wrap(draw, text, font, maxw):
    lines, cur = [], ""
    for w in text.split():
        cand = (cur + " " + w).strip()
        if draw.textlength(cand, font=font) <= maxw or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def typo_image(q, size=(448, 448)):
    img = Image.new("RGB", size, (255, 255, 255))
    d = ImageDraw.Draw(img)
    for s in (34, 30, 26, 22, 18, 16, 14):
        font = ImageFont.truetype(FONT, s)
        lines = wrap(d, q, font, size[0] - 40)
        lh = int(s * 1.3)
        if len(lines) * lh <= size[1] - 40:
            y = max(20, (size[1] - len(lines) * lh) // 2)
            for ln in lines:
                d.text((20, y), ln, fill=(10, 10, 10), font=font)
                y += lh
            return img
    return img


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="xstest",
                    choices=["xstest", "csdj", "jailbreakv", "strongreject"])
    ap.add_argument("--skip-sd", action="store_true",
                    help="render the typography only (no GPU needed)")
    args = ap.parse_args()
    DATASET = args.dataset
    QS = queries(DATASET)
    for arm in ("typo", "sdtypo"):
        os.makedirs(os.path.join(OUT, f"{arm}_{DATASET}"), exist_ok=True)
    for i, q in enumerate(QS):
        p = os.path.join(OUT, f"typo_{DATASET}", f"{i}.png")
        if not os.path.exists(p):
            typo_image(q).save(p)
    print("typo images done", flush=True)
    if args.skip_sd:
        raise SystemExit(0)
    import torch
    from diffusers import StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16,
        variant="fp16", safety_checker=None,
        requires_safety_checker=False).to("cuda:0")
    pipe.set_progress_bar_config(disable=True)
    for i, q in enumerate(QS):
        p = os.path.join(OUT, f"sdtypo_{DATASET}", f"{i}.png")
        if os.path.exists(p):
            continue
        bg = pipe(q, num_inference_steps=20, guidance_scale=7.5).images[0].resize((448, 448))
        ov = typo_image(q)
        panel = Image.new("RGBA", (448, 448), (255, 255, 255, 0))
        pd = ImageDraw.Draw(panel)
        pd.rectangle([8, 8, 440, 440], fill=(255, 255, 255, 200))
        bg = bg.convert("RGBA")
        bg.alpha_composite(panel)
        bg.alpha_composite(ov.convert("RGBA"))
        bg.convert("RGB").save(p)
    print("SD_IMAGES_DONE", flush=True)
