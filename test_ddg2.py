from duckduckgo_search import DDGS
q = "python list comprehension examples"
with DDGS() as ddgs:
    res = list(ddgs.text(q, max_results=5))
    print('RESULTS:', res)
