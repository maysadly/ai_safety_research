"""Cover (preview) image for the Astana Hub blog post: a short title and one visual, nothing else.

The visual: grey random directions in activation space, one highlighted "desperate" direction (pink)
and the opposite push (dashed) used in the steering experiment.

Usage: python blog/make_cover.py
Outputs: blog/figures/cover_1600x1200.png (4:3, main) and blog/figures/cover_1920x1080.png (16:9, alternative)
"""
import math
import random
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent


def hedgehog_svg():
    rnd = random.Random(20261127)
    lines = []
    for i in range(60):
        a = 2 * math.pi * i / 60 + rnd.uniform(-0.05, 0.05)
        r = rnd.uniform(150, 250)
        lines.append(f'<line x1="0" y1="0" x2="{r * math.cos(a):.1f}" y2="{r * math.sin(a):.1f}"/>')
    ang = math.radians(-36)
    L = 262
    x, y = L * math.cos(ang), L * math.sin(ang)
    return f"""
<svg viewBox="-330 -300 660 600" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <defs><marker id="hp" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="3.6" markerHeight="3.6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#b4235a"/></marker></defs>
  <g stroke="#bfc6d0" stroke-width="3" stroke-linecap="round">{''.join(lines)}</g>
  <line x1="0" y1="0" x2="{-x * 0.92:.1f}" y2="{-y * 0.92:.1f}" stroke="#b4235a" stroke-width="7" stroke-dasharray="18 13" stroke-linecap="round" marker-end="url(#hp)"/>
  <line x1="0" y1="0" x2="{x:.1f}" y2="{y:.1f}" stroke="#b4235a" stroke-width="13" stroke-linecap="round" marker-end="url(#hp)"/>
  <circle r="12" fill="#16202c"/>
  <text x="{x + 6:.1f}" y="{y - 52:.1f}" font-size="40" font-weight="700" fill="#b4235a" text-anchor="middle">отчаяние</text>
</svg>"""


PAGE = """<!doctype html><html lang="ru"><head><meta charset="utf-8"><style>
html, body {{ margin: 0; height: 100%; }}
body {{ background: #f4f6fa; color: #16202c; font-family: 'Avenir Next', 'PT Sans', sans-serif; position: relative; overflow: hidden; }}
h1 {{ position: absolute; left: 104px; top: 96px; margin: 0; font-size: 150px; line-height: 1.02; font-weight: 700; letter-spacing: -0.015em; }}
.art {{ position: absolute; right: 40px; bottom: 20px; }}
.art svg {{ display: block; width: 880px; height: 800px; font-family: 'Avenir Next', 'PT Sans', sans-serif; }}
@media (min-aspect-ratio: 16/10) {{
  h1 {{ top: 50%; transform: translateY(-50%); font-size: 156px; }}
  .art {{ right: 60px; bottom: auto; top: 50%; transform: translateY(-50%); }}
  .art svg {{ width: 900px; height: 818px; }}
}}
</style></head><body>
<h1>«Эмоции»<br>нейросети</h1>
<div class="art">{art}</div>
</body></html>"""


def main():
    html = HERE / "figures/_cover.html"
    html.write_text(PAGE.format(art=hedgehog_svg()))
    with sync_playwright() as p:
        b = p.chromium.launch()
        for w, h in ((1600, 1200), (1920, 1080)):
            pg = b.new_page(viewport={"width": w, "height": h})
            pg.goto(html.as_uri())
            out = HERE / f"figures/cover_{w}x{h}.png"
            pg.screenshot(path=str(out))
            print(out, f"{out.stat().st_size / 1e6:.2f} MB")
        b.close()
    html.unlink()


if __name__ == "__main__":
    main()
