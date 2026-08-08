from pipeline import web_search_api
res = web_search_api('python list comprehension examples', max_results=5)
print('WEB_API:', res)
