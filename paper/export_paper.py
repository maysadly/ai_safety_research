"""Export paper/paper.html to an A4 PDF with page numbers.

Usage: python paper/export_paper.py
Output: paper/paper.pdf, paper/preview/page-*.png (first pages, for a quick visual check)
"""
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
FOOTER = ('<div style="width:100%;font-family:Charter,Georgia,serif;font-size:8pt;color:#4d5868;text-align:center;">'
          '<span class="pageNumber"></span></div>')


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto((HERE / "paper.html").as_uri())
        page.wait_for_load_state("networkidle")
        page.pdf(path=str(HERE / "paper.pdf"), format="A4", print_background=True,
                 margin={"top": "20mm", "bottom": "20mm", "left": "20mm", "right": "20mm"},
                 display_header_footer=True, header_template="<div></div>", footer_template=FOOTER)
        browser.close()
    print("wrote", HERE / "paper.pdf")


if __name__ == "__main__":
    main()
