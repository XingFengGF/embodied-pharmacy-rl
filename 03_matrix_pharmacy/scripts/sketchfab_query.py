# -*- coding: utf-8 -*-
"""Query Sketchfab public API for candidate pharmacy models (no token needed for search)."""
import json, sys, urllib.request, urllib.parse

def get(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    return json.load(urllib.request.urlopen(req, timeout=30))

def main():
    queries = sys.argv[1:] or [
        'Farmacia Visual Merchandising', 'Farmacia Linden PRODUCTO', 'Farmacia mobiliario',
        'Farmacia Frenadol', 'Expositor Farmacia guia Vicks', 'MIRIA FARMA SHOPPING',
        'Metaretail Farmacia',
    ]
    for q in queries:
        u = 'https://api.sketchfab.com/v3/search?type=models&q=' + urllib.parse.quote(q)
        try:
            d = get(u)
        except Exception as e:
            print('ERR', q, e)
            continue
        print('==', q)
        for r in d.get('results', [])[:6]:
            lic = r.get('license')
            lic = lic.get('slug') if isinstance(lic, dict) else lic
            print('  ', r['uid'], '|', r['name'], '| faces=', r.get('faceCount'),
                  '| lic=', lic, '| user=', (r.get('user') or {}).get('username'),
                  '| url=', r.get('viewerUrl'))

if __name__ == '__main__':
    main()
