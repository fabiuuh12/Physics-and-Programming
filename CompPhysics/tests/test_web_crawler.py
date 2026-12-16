"""Offline checks for the Web Crawler's HTML parsing."""
import importlib.util
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "src/cybertools/web/Web Crawler.py"
spec = importlib.util.spec_from_file_location("web_crawler_under_test", PATH)
crawler = importlib.util.module_from_spec(spec)
spec.loader.exec_module(crawler)


def test_svg_icon_titles_do_not_join_the_page_title():
    page = crawler.Page()
    page.feed('<html><head><title>Aeronautics</title></head><body>'
              '<a href="/x"><svg><title>Facebook logo</title><path/></svg></a>'
              '<script>var hidden = 1;</script><p>Aircraft research</p></body></html>')
    page.close()
    assert " ".join(page.title).strip() == "Aeronautics"
    assert page.links == ["/x"]
    assert "hidden" not in " ".join(page.words)
    assert "Aircraft research" in " ".join(page.words)
