import duckduckgo_search
print(dir(duckduckgo_search))
try:
    print('ddg attr:', hasattr(duckduckgo_search, 'ddg'))
    from duckduckgo_search import DDGS
    print('DDGS available')
except Exception as e:
    print('import error:', e)
