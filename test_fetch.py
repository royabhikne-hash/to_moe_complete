from pipeline import fetch_url, scrape_text_from_html

url = "https://example.com"
try:
    html = fetch_url(url, timeout=10)
    text = scrape_text_from_html(html)
    print("FETCH_OK:\n", text[:1000])
except Exception as e:
    print("FETCH_FAILED:", e)
