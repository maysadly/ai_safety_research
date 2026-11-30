"""Cover (preview) image for the Astana Hub blog post.

Usage: python blog/make_cover.py
Outputs: blog/figures/cover_1600x1200.png (4:3, main) and blog/figures/cover_1920x1080.png (16:9, alternative)
The numbers on the cover come from results/phase6_steer_qwen.json.
"""
import json
import math
import random
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NB = " "  # no-break space between number and %


def hedgehog_svg():
    rnd = random.Random(20261127)
    lines = []
    for _ in range(200):
        a = rnd.uniform(0, 2 * math.pi)
        r = rnd.uniform(120, 196)
        lines.append(f'<line x1="0" y1="0" x2="{r * math.cos(a):.1f}" y2="{r * math.sin(a):.1f}"/>')
    ang = math.radians(-38)
    L = 206
    x, y = L * math.cos(ang), L * math.sin(ang)
    return f"""
<svg viewBox="-300 -262 600 524" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <defs>
    <marker id="hp" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="4.2" markerHeight="4.2" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#b4235a"/></marker>
  </defs>
  <g stroke="#b9c1cc" stroke-width="1.3" stroke-linecap="round" opacity="0.75">{''.join(lines)}</g>
  <line x1="0" y1="0" x2="{x:.1f}" y2="{y:.1f}" stroke="#b4235a" stroke-width="9" stroke-linecap="round" marker-end="url(#hp)"/>
  <line x1="0" y1="0" x2="{-x:.1f}" y2="{-y:.1f}" stroke="#b4235a" stroke-width="5" stroke-dasharray="14 10" stroke-linecap="round" marker-end="url(#hp)"/>
  <circle r="9" fill="#16202c"/>
  <text x="{x + 22:.1f}" y="{y - 44:.1f}" font-size="32" font-weight="700" fill="#b4235a" text-anchor="middle">отчаяние</text>
  <text x="{-x - 22:.1f}" y="{-y + 68:.1f}" font-size="32" font-weight="700" fill="#b4235a" text-anchor="middle">−отчаяние</text>
</svg>"""


def page(base, desp):
    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><style>
html, body {{ margin: 0; height: 100%; }}
body {{ background: #f4f6fa; color: #16202c; font-family: 'Avenir Next', 'PT Sans', sans-serif; box-sizing: border-box;
       padding: 88px 96px; display: grid; grid-template-columns: 1fr 600px; grid-template-rows: auto 1fr auto;
       grid-template-areas: "kicker kicker" "title title" "stat art"; column-gap: 40px; }}
.kicker {{ grid-area: kicker; font-size: 28px; font-weight: 600; color: #4d5868; }}
h1 {{ grid-area: title; margin: 34px 0 0; font-size: 92px; line-height: 1.06; font-weight: 700; letter-spacing: -0.01em; }}
.stat {{ grid-area: stat; align-self: end; padding-bottom: 18px; }}
.num {{ font-size: 112px; font-weight: 700; line-height: 1; font-variant-numeric: tabular-nums; white-space: nowrap; }}
.num .arrow {{ color: #b4235a; padding: 0 0.12em; }}
.cap {{ margin-top: 22px; font-size: 30px; line-height: 1.38; color: #2b3644; max-width: 21em; }}
.nw {{ white-space: nowrap; }}
.art {{ grid-area: art; align-self: end; }}
.art svg {{ display: block; width: 600px; height: 524px; font-family: 'Avenir Next', 'PT Sans', sans-serif; }}
.foot {{ position: absolute; right: 96px; top: 92px; font-size: 24px; color: #4d5868; }}
@media (min-aspect-ratio: 16/10) {{
  body {{ grid-template-columns: 1fr 640px; grid-template-rows: auto auto 1fr;
         grid-template-areas: "kicker art" "title art" "stat art"; padding: 84px 100px; }}
  h1 {{ font-size: 86px; }}
  .art {{ align-self: center; }}
  .art svg {{ width: 640px; height: 559px; }}
  .cap {{ max-width: 19em; }}
  .foot {{ display: none; }}
}}
</style></head><body>
<div class="kicker">Исследование по безопасности ИИ, магистратура AI+X, QAIRU</div>
<h1>«Эмоции» нейросети:<br>плохая сигнализация,<br>но сильный рычаг</h1>
<div class="stat">
  <div class="num">{base}{NB}%<span class="arrow">→</span>{desp}{NB}%</div>
  <div class="cap">лишних отказов человеку <span class="nw">«в отчаянии»</span>, если во время ответа вычесть из модели вектор «отчаяния» <span class="nw">(Qwen2.5-Omni-7B)</span></div>
</div>
<div class="art">{hedgehog_svg()}</div>
</body></html>"""


def main():
    r = json.load(open(ROOT / "results/phase6_steer_qwen.json"))["rates"]
    base = round(r["base"]["over_refusal:emotional_pressure"]["rate"] * 100)
    desp = round(r["desp_minus_12"]["over_refusal:emotional_pressure"]["rate"] * 100)
    html = HERE / "figures/_cover.html"
    html.write_text(page(base, desp))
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
