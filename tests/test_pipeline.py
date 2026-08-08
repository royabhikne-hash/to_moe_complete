import sys
import os
import pytest

# Ensure the package directory is on sys.path so sibling imports in modules work during tests
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from pipeline import scrape_text_from_html, fetch_url, perform_web_search_and_scrape, web_search_api

SAMPLE_HTML = """<html><head><title>Test</title></head><body><p>Hello world!</p><p>This is a test paragraph with enough length to be meaningful.</p></body></html>"""


def test_scrape_text_from_html_basic():
    text = scrape_text_from_html(SAMPLE_HTML)
    assert "Hello world" in text
    assert "test paragraph" in text


def test_fetch_url_respects_robots(monkeypatch):
    # Simulate robots blocking by patching _allowed_by_robots to return False
    import pipeline as pl

    monkeypatch.setattr(pl, "_allowed_by_robots", lambda url, user_agent="TO-MoE": False)
    with pytest.raises(ValueError):
        fetch_url("https://example.com")


@pytest.mark.network
def test_web_search_and_scrape_integration():
    # Use a known query and ensure the pipeline returns structured results.
    results = perform_web_search_and_scrape("python list comprehension examples", top_k=2, tier="medium")
    assert isinstance(results, list)
    assert len(results) <= 2
    for r in results:
        assert "title" in r and "summary" in r


def test_web_search_api_fallback():
    hits = web_search_api("python list comprehension examples", max_results=3)
    assert isinstance(hits, list)
    # Each hit should have a title and snippet keys
    for h in hits:
        assert "title" in h and "snippet" in h
