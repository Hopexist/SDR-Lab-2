"""The website's pages: links that work, a shared menu, and no signal processing outside Python."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SITE = ROOT / "site"
PAGES = sorted(SITE.glob("*.html"))
REPO = "https://github.com/Hopexist/Software-defined-radio-in-simulation"


def text(path):
    return path.read_text(encoding="utf-8")


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_links_and_images_exist(page):
    for link in re.findall(r'(?:href|src)="([^"]+)"', text(page)):
        if link.startswith(f"{REPO}/blob/main/"):
            assert (ROOT / link.removeprefix(f"{REPO}/blob/main/")).is_file(), link
        elif link.startswith("img/"):
            assert (ROOT / "docs" / link).is_file(), link
        elif not link.startswith(("https://", "data:", "#")):
            name, _, anchor = link.partition("#")
            assert (SITE / name).is_file(), link
            assert not anchor or f'id="{anchor}"' in text(SITE / name), link


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_only_links_leave_the_site(page):
    loaded = re.findall(r'<(?:script|link|img|iframe)[^>]+(?:href|src)="([^"]+)"', text(page))
    assert not [u for u in loaded if u.startswith(("http:", "https:", "//"))]


def test_every_page_has_the_same_menu_and_footer():
    parts = set()
    for page in PAGES:
        header, footer = (
            re.search(f"<{tag}.*?</{tag}>", text(page), re.S)[0] for tag in ("header", "footer")
        )
        assert header.count(' aria-current="page"') == 1, page.name
        parts.add(header.replace(' aria-current="page"', "") + footer)
    assert len(PAGES) == 5
    assert len(parts) == 1


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_every_image_has_alt_text_and_a_size(page):
    for image in re.findall(r"<img[^>]+>", text(page)):
        assert re.search(r'alt="[^"]{20,}"', image), image
        assert "width=" in image and "height=" in image, image


def test_every_committed_figure_is_explained():
    shown = set(re.findall(r'src="img/([^"]+)"', text(SITE / "results.html")))
    assert shown == {p.name for p in (ROOT / "docs" / "img").glob("*.png")}


def test_the_bridge_is_the_only_python_in_the_site():
    assert [p.name for p in SITE.rglob("*.py")] == ["bridge.py"]
