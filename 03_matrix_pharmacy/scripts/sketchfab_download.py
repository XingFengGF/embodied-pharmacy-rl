# -*- coding: utf-8 -*-
"""Download the Sketchfab pharmacy models into raw/sketchfab/<name>/ when a Sketchfab API token is available.

Usage:
    python scripts/sketchfab_download.py <SKETCHFAB_API_TOKEN>
    set SKETCHFAB_API_TOKEN=...  &&  python scripts/sketchfab_download.py

The Sketchfab download API needs an OAuth token (https://sketchfab.com/settings/password -> API token).
Without a token the models must be downloaded manually from the viewer pages (see NOTES.md / CREDITS.md).
"""
import json, os, sys, urllib.request, zipfile

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(PROJ, 'raw', 'sketchfab')

MODELS = {
    'farmacia_layout': 'd1159fb3d6844edb9a87db02a22bfafa',
    'visual_merchandising': 'ebf2eb9decc7460e9b04ff8aee6ddbc0',
    'linden_producto': '58b545ded60f40af91918e323ead239c',
    'farmacia_mobiliario': '5e2e0fbbb3ee4795b8d310b618380ce3',
    'miria_farma': '2a0f4b0f6e144ad89fd021a1a339fa86',
}


def api_get(url, token):
    req = urllib.request.Request(url, headers={'Authorization': 'Token ' + token, 'User-Agent': 'Mozilla/5.0'})
    return json.load(urllib.request.urlopen(req, timeout=60))


def download(url, dst):
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=300) as r, open(dst, 'wb') as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)


def main():
    token = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('SKETCHFAB_API_TOKEN', '')
    if not token:
        print('No Sketchfab API token given. Download manually (see NOTES.md section 4.2).')
        sys.exit(2)
    os.makedirs(RAW, exist_ok=True)
    only = sys.argv[2:] if len(sys.argv) > 2 else list(MODELS)
    for name in only:
        uid = MODELS[name]
        out_dir = os.path.join(RAW, name)
        os.makedirs(out_dir, exist_ok=True)
        print('==', name, uid)
        try:
            dl = api_get('https://api.sketchfab.com/v3/models/%s/download' % uid, token)
        except Exception as e:
            print('  download api failed:', e)
            continue
        # prefer gltf (zip with .gltf + .bin + textures), fall back to source
        for fmt in ('gltf', 'source', 'usdz'):
            if fmt in dl and isinstance(dl[fmt], dict) and dl[fmt].get('url'):
                zip_path = os.path.join(RAW, name + '.zip')
                download(dl[fmt]['url'], zip_path)
                with zipfile.ZipFile(zip_path) as z:
                    z.extractall(out_dir)
                print('  saved', zip_path, '->', out_dir)
                break
        else:
            print('  no usable format in response:', list(dl.keys()))


if __name__ == '__main__':
    main()
