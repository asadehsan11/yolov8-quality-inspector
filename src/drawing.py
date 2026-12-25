"""Draw the detected defects on the inspected image."""
from PIL import Image, ImageDraw, ImageFont

# One colour per class, chosen to stay readable on grey steel.
COLOURS = {
    "crazing": "#FFD23F",
    "inclusion": "#FF6B4A",
    "patches": "#4CC9F0",
    "pitted_surface": "#C792EA",
    "rolled-in_scale": "#7AE582",
    "scratches": "#FF8FC7",
}
MIN_SIDE = 640  # NEU-DET images are 200 x 200, too small to label without enlarging


def draw_defects(image, defects):
    """Return a copy with boxes and labels. Small images are enlarged first."""
    scale = max(1, MIN_SIDE / min(image.size))
    size = (round(image.width * scale), round(image.height * scale))
    canvas = image.resize(size, Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(canvas)
    unit = min(size) / MIN_SIDE
    font = ImageFont.load_default(size=17 * unit)
    line, pad = max(2, round(3 * unit)), 4 * unit
    for defect in reversed(defects):  # strongest last, so its label stays on top
        colour, box = COLOURS[defect.type], defect.box
        x1, y1, x2, y2 = (v * scale for v in (box.x1, box.y1, box.x2, box.y2))
        draw.rectangle((x1, y1, max(x1, x2), max(y1, y2)), outline=colour, width=line)
        text = f"{defect.type} {defect.confidence:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        width, height = right - left + 2 * pad, bottom - top + 2 * pad
        x = min(max(0, x1), max(0, size[0] - width))
        y = y1 - height if y1 >= height else y1
        draw.rectangle((x, y, x + width, y + height), fill=colour)
        draw.text((x + pad - left, y + pad - top), text, fill="#16181D", font=font)
    return canvas
