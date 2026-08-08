from pipeline import perform_web_search_and_scrape

if __name__ == '__main__':
    q = "python list comprehension examples"
    res = perform_web_search_and_scrape(q, top_k=1)
    for r in res:
        print("TITLE:", r.get('title'))
        print("URL:", r.get('url'))
        print("SNIPPET:", (r.get('snippet') or '')[:400])
        print("SUMMARY:\n", (r.get('summary') or '')[:1000])
        print("---\n")
