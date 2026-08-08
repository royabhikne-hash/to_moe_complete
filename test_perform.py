from pipeline import perform_web_search_and_scrape

res = perform_web_search_and_scrape('python list comprehension examples', top_k=3, tier='medium')
for i, r in enumerate(res,1):
    print('---', i)
    for k,v in r.items():
        print(k, ':', (v or '')[:200])
