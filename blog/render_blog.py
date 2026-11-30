"""Build the Astana Hub blog post assets.

Usage: python blog/render_blog.py   (run scripts/17_blog_figures.py first)
Outputs:
  blog/figures/01_scheme.png       scheme rendered from 01_scheme.svg
  blog/astanahub_post_ru.html      styled preview; open it in a browser and copy-paste into the blog editor
"""
from pathlib import Path

import markdown
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
CSS = """
body { font-family: 'PT Serif', Charter, Georgia, serif; color: #16202c; max-width: 760px; margin: 40px auto; padding: 0 20px;
       font-size: 18px; line-height: 1.6; }
h1 { font-family: 'Avenir Next', 'PT Sans', sans-serif; font-size: 32px; line-height: 1.2; }
h2, h3 { font-family: 'Avenir Next', 'PT Sans', sans-serif; margin-top: 1.6em; }
img { max-width: 100%; display: block; margin: 1.2em auto 0.3em; }
p.cap { font-size: 15px; color: #4d5868; margin-top: 0; }
blockquote { margin: 1em 0; padding: 0.4em 1em; border-left: 4px solid #6a4ce2; background: #f4f2fd; }
table { border-collapse: collapse; margin: 1em 0; font-size: 16px; }
th, td { border-bottom: 1px solid #c9d0d9; padding: 6px 14px 6px 0; text-align: left; }
th { border-bottom: 1.5px solid #16202c; }
pre { background: #f5f6fa; padding: 14px 16px; overflow-x: auto; font-size: 14px; line-height: 1.45; border-radius: 6px; }
code { font-family: Menlo, monospace; }
"""


def render_scheme():
    svg = HERE / "figures/01_scheme.svg"
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 920, "height": 318}, device_scale_factor=2.4)
        pg.goto(svg.as_uri())
        pg.screenshot(path=str(HERE / "figures/01_scheme.png"), full_page=False)
        b.close()
    print(HERE / "figures/01_scheme.png")


def render_html():
    md = (HERE / "astanahub_post_ru.md").read_text()
    body = markdown.markdown(md, extensions=["tables", "fenced_code"])
    body = body.replace("<p><em>Рис.", '<p class="cap"><em>Рис.').replace("<p><em>Как мы проверяли", '<p class="cap"><em>Как мы проверяли')
    title = md.splitlines()[0].lstrip("# ").strip()
    html = f'<!doctype html>\n<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">' \
           f'<title>{title}</title><style>{CSS}</style></head><body>{body}</body></html>\n'
    (HERE / "astanahub_post_ru.html").write_text(html)
    print(HERE / "astanahub_post_ru.html")


if __name__ == "__main__":
    render_scheme()
    render_html()
