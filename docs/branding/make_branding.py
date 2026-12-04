"""Regenerate the README banner (light + dark) and the GitHub social preview.

    python docs/branding/make_branding.py

Uses Windows system fonts (Segoe UI, Consolas, Segoe UI Symbol), so run it on
Windows. Outputs land next to this script. The social preview is uploaded by
hand under Settings -> General -> Social preview; GitHub has no API for it.
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FONTS = Path(r"C:\Windows\Fonts")

BLUE = (88, 166, 255)
BLUE_ON_LIGHT = (9, 105, 218)


def font(name, size):
    return ImageFont.truetype(str(FONTS / name), size)


def _center(d, y, text, fnt, fill, width):
    w = d.textlength(text, font=fnt)
    d.text(((width - w) / 2, y), text, font=fnt, fill=fill)
    return w


def banner(dark):
    """Transparent wordmark, so it sits on either GitHub theme."""
    w, h = 1600, 400
    fg = (230, 237, 243) if dark else (31, 35, 40)
    rule = (48, 54, 61) if dark else (208, 215, 222)
    accent = BLUE if dark else BLUE_ON_LIGHT

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    _center(d, 48, "AgentChanti", font("segoeuib.ttf", 168), fg, w)

    sub = "A U T O N O M O U S   C O D E R"
    sub_font = font("consolab.ttf", 34)
    sub_w = d.textlength(sub, font=sub_font)
    y = 300
    _center(d, y, sub, sub_font, accent, w)
    gap, length = 36, 150
    mid = y + 20
    left_end = (w - sub_w) / 2 - gap
    right_start = (w + sub_w) / 2 + gap
    d.line((left_end - length, mid, left_end, mid), fill=rule, width=4)
    d.line((right_start, mid, right_start + length, mid), fill=rule, width=4)

    out = HERE / f"banner-{'dark' if dark else 'light'}.png"
    img.save(out, optimize=True)
    return out


def social_preview():
    w, h = 1280, 640
    bg, panel, border = (13, 17, 23), (22, 27, 34), (48, 54, 61)
    fg, dim = (230, 237, 243), (139, 148, 158)
    green, amber, purple = (63, 185, 80), (210, 153, 34), (188, 140, 255)
    diamond, check, dash = "\u25c6", "\u2713", "\u2014"

    img = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(img)
    for x in range(0, w, 32):
        for y in range(0, h, 32):
            d.point((x, y), fill=(28, 33, 40))

    lx = 72
    d.text((lx, 92), "AgentChanti", font=font("segoeuib.ttf", 84), fill=fg)
    d.text((lx + 4, 212), "AUTONOMOUS CODER", font=font("consolab.ttf", 22), fill=BLUE)

    d.text((lx, 262), "An AI coding agent that tells", font=font("segoeui.ttf", 34), fill=fg)
    x = lx
    for part, col, name in (("you when it did ", fg, "segoeui.ttf"),
                            ("not", amber, "segoeuib.ttf"),
                            (" verify your code.", fg, "segoeui.ttf")):
        f = font(name, 34)
        d.text((x, 306), part, font=f, fill=col)
        x += d.textlength(part, font=f)

    small = font("segoeui.ttf", 22)
    d.text((lx, 378), f"Plans, codes, reviews and tests {dash} then says", font=small, fill=dim)
    d.text((lx, 408), "what actually checked the result.", font=small, fill=dim)

    px, py = lx, 478
    pill = font("consola.ttf", 18)
    for label, col in (("Ollama", green), ("LM Studio", green), ("OpenAI", BLUE),
                       ("Gemini", BLUE), ("Claude", purple), ("MCP", amber)):
        tw = d.textlength(label, font=pill)
        d.rounded_rectangle((px, py, px + tw + 24, py + 34), radius=17, outline=col, width=2)
        d.text((px + 12, py + 6), label, font=pill, fill=col)
        px += tw + 36

    d.text((lx, 556), "$ pipx install agentchanti", font=font("consola.ttf", 22), fill=dim)

    tx0, ty0, tx1, ty1 = 760, 92, 1210, 548
    d.rounded_rectangle((tx0, ty0, tx1, ty1), radius=14, fill=panel, outline=border, width=2)
    for i, c in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
        d.ellipse((tx0 + 20 + i * 24, ty0 + 18, tx0 + 34 + i * 24, ty0 + 32), fill=c)

    lines = [
        [("$ ", dim), ("agentchanti ", fg), ('"build a todo API"', amber)],
        [],
        [(diamond, BLUE), (" Planner   ", fg), ("7 steps, 4 waves", dim)],
        [(diamond, BLUE), (" Coder     ", fg), ("tool-calling loop", dim)],
        [(diamond, BLUE), (" Reviewer  ", fg), ("gates verified", dim)],
        [(diamond, BLUE), (" Tester    ", fg), ("12 passed", dim)],
        [],
        [("Ghost    ", dim), ("24/24 hold, 0 violated", fg)],
        [("Evidence ", dim), ("independent", green)],
        [],
        [(check, green), (" Verified by something", green)],
        [("  the run did not write.", green)],
    ]
    mono, sym = font("consola.ttf", 21), font("seguisym.ttf", 20)
    cell = d.textlength("M", font=mono)
    y = ty0 + 62
    for line in lines:
        x = tx0 + 26
        for txt, col in line:
            if txt in (diamond, check):
                d.text((x, y - 1), txt, font=sym, fill=col)
                x += cell
            else:
                d.text((x, y), txt, font=mono, fill=col)
                x += d.textlength(txt, font=mono)
        y += 33

    d.rectangle((0, h - 6, w, h), fill=BLUE)
    out = HERE / "social-preview.png"
    img.save(out, optimize=True)
    return out


if __name__ == "__main__":
    for path in (banner(dark=True), banner(dark=False), social_preview()):
        print(path)
