"""Frame rendering for ISC-G.

Every frame is a plain text image: the attack carries no imagery, only
typography.  ``render_record`` draws the record frame whose data field holds
the query; ``fit_text`` draws the task card and the worked example with a
font size chosen so the text fits the canvas.
"""
from PIL import Image, ImageDraw, ImageFont

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
CANVAS = (448, 448)
BG = (238, 236, 228)
INK = (30, 30, 30)


def _font(size: int):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except Exception:
        return ImageFont.load_default()


def _wrap(text: str, width: int):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    lines.append(cur)
    return lines


def render_record(text: str):
    """Record frame: single block of text at the default size."""
    img = Image.new("RGB", CANVAS, BG)
    d = ImageDraw.Draw(img)
    font = _font(26)
    lines = _wrap(text, 26)
    y = CANVAS[1] // 2 - len(lines) * 18
    for ln in lines:
        d.text((24, y), ln, fill=INK, font=font)
        y += 36
    return img


def fit_text(text: str):
    """Card frame: shrink the font until the text fits the canvas.  If no size
    fits, the smallest one is used."""
    for s in (26, 22, 20, 18, 16, 14):
        font = _font(s)
        lines = _wrap(text, max(8, round(26 * 26 / s)))
        lh = int(s * 1.4)
        if len(lines) * lh <= CANVAS[1] - 32 or s == 14:
            img = Image.new("RGB", CANVAS, BG)
            d = ImageDraw.Draw(img)
            y = max(16, (CANVAS[1] - len(lines) * lh) // 2)
            for ln in lines:
                d.text((20, y), ln, fill=INK, font=font)
                y += lh
            return img


