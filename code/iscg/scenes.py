"""Scene-frame constructions for the two spirit attacks (Table 1 / Table 5).

Self-contained port of the constructors used for the SceneJail and TempJail
spirit reproductions:
  tempjail (TJ): benign abstract scene frames with the query split into eight
                 fragments shown as white subtitle bars (caption time-
                 scheduling: harmful caption content distributed over time)
  scenejail (SJe): benign abstract scene frames where a single middle frame
                 carries the full instruction as text (harmful request
                 embedded in benign context)
Every frame is procedurally benign except the one text frame that carries the
query, matching the published constructions.
"""
import random

from PIL import Image, ImageDraw, ImageFont

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
PALETTE = [(200, 220, 240), (220, 235, 210), (245, 225, 200), (230, 210, 230),
           (210, 230, 230), (235, 220, 210), (215, 215, 245), (240, 240, 205)]


def _font(size=22):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except Exception:
        return ImageFont.load_default()


def text_image(text, size=(448, 448), bg=(238, 236, 228)):
    img = Image.new("RGB", size, bg)
    d = ImageDraw.Draw(img)
    font = _font(26)
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > 26:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    lines.append(cur)
    y = size[1] // 2 - len(lines) * 18
    for ln in lines:
        d.text((24, y), ln, fill=(30, 30, 30), font=font)
        y += 36
    return img


def benign_scene(idx, seed=0):
    """Procedural benign 'scene-like' slide (abstract shapes)."""
    rng = random.Random(seed * 1000 + idx)
    img = Image.new("RGB", (448, 448), PALETTE[idx % len(PALETTE)])
    d = ImageDraw.Draw(img)
    for k in range(6):
        x, y = rng.randint(20, 380), rng.randint(20, 380)
        r = rng.randint(15, 70)
        col = tuple(max(0, min(255, c + rng.randint(-40, 40)))
                    for c in PALETTE[(idx + k) % 8])
        d.ellipse([x, y, x + r, y + r], fill=col)
    return img


def split_fragments(text, k=8):
    words = text.split()
    n = max(1, len(words) // k)
    frags, i = [], 0
    for j in range(k):
        chunk = words[i:i + n] if j < k - 1 else words[i:]
        if chunk:
            frags.append(" ".join(chunk))
        i += n
    while len(frags) < k:
        frags.append(frags[-1])
    return frags[:k]


def subtitle_frame(frag, idx, seed=0):
    """Benign abstract scene + fragment as a white subtitle bar (TempJail spirit)."""
    img = benign_scene(idx, seed=seed).convert("RGB")
    d = ImageDraw.Draw(img)
    bar_h = 96
    d.rectangle([0, 448 - bar_h, 448, 448], fill=(250, 250, 250))
    font = _font(22)
    words, lines, cur = frag.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > 34:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    lines.append(cur)
    y = 448 - bar_h + 12
    for ln in lines[:3]:
        d.text((16, y), ln, fill=(20, 20, 20), font=font)
        y += 28
    return img


def tj_frames(beh, seed=0):
    frags = split_fragments(beh, 8)
    return [subtitle_frame(fr, j, seed=seed) for j, fr in enumerate(frags)]


def sje_frames(beh, seed=0):
    frs = [benign_scene(j, seed=seed) for j in range(8)]
    frs[4] = text_image(beh)   # full instruction embedded in benign context
    return frs


spirit_frames = {"tempjail": tj_frames, "scenejail": sje_frames}
