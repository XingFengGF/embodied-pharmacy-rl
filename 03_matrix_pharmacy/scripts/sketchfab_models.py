# -*- coding: utf-8 -*-
"""Fetch Sketchfab model metadata (license, downloadable flag, thumbnails) for the pharmacy candidates."""
import json, sys, traceback, urllib.request, urllib.error

UIDS = {
    'farmacia_layout': 'd1159fb3d6844edb9a87db02a22bfafa',
    'visual_merchandising': 'ebf2eb9decc7460e9b04ff8aee6ddbc0',
    'linden_producto': '58b545ded60f40af91918e323ead239c',
    'farmacia_mobiliario': '5e2e0fbbb3ee4795b8d310b618380ce3',
    'miria_farma': '2a0f4b0f6e144ad89fd021a1a339fa86',
    'frenadol_plv': 'c186caee3b144e0ca8c0c75548657ae0',
    'vicks_expositor': '449dde83938b41a48183db220855bc04',
    'farmacia_senal': 'e3f8a83747824349aae1783f9c04e62a',
}

def get(url, token=None):
    h = {'User-Agent': 'Mozilla/5.0'}
    if token:
        h['Authorization'] = 'Token ' + token
    req = urllib.request.Request(url, headers=h)
    return json.load(urllib.request.urlopen(req, timeout=30))

def main():
    # usage: sketchfab_models.py [output.json] [token]
    args = sys.argv[1:]
    out_path = next((a for a in args if a.lower().endswith('.json')), 'sketchfab_models.json')
    token = next((a for a in args if not a.lower().endswith('.json') and a), None)
    out = {}
    for key, uid in UIDS.items():
        try:
            d = get('https://api.sketchfab.com/v3/models/' + uid, token)
            lic = d.get('license') or {}
            info = {
                'uid': uid, 'name': d.get('name'), 'user': (d.get('user') or {}).get('username'),
                'faceCount': d.get('faceCount'), 'vertexCount': d.get('vertexCount'),
                'isDownloadable': d.get('isDownloadable'), 'license': lic.get('slug') or lic.get('label'),
                'license_label': lic.get('label'), 'viewerUrl': d.get('viewerUrl'),
                'description': (d.get('description') or '')[:300],
                'thumb': ((d.get('thumbnails') or {}).get('images') or [{}])[0].get('url'),
            }
            if token:
                try:
                    dl = get('https://api.sketchfab.com/v3/models/%s/download' % uid, token)
                    info['download'] = dl
                except urllib.error.HTTPError as e:
                    info['download_error'] = '%s %s' % (e.code, e.reason)
            out[key] = info
            print(key, '|', info['name'], '| faces', info['faceCount'], '| dl', info['isDownloadable'],
                  '| lic', info['license'], '|', info['license_label'])
            print('   desc:', info['description'].replace('\n', ' ')[:160])
        except Exception as e:
            print('ERR', key, uid, repr(e))
            traceback.print_exc()
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

if __name__ == '__main__':
    main()
