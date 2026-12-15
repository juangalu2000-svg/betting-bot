"""Une params_<liga>.json en params.json conservando las ligas ya existentes."""
import glob, json, os
from datetime import datetime, timezone

DESTINO = 'params.json'
data = {'leagues': {}}
if os.path.exists(DESTINO):
    with open(DESTINO, encoding='utf-8') as f:
        data = json.load(f)
for fn in sorted(glob.glob('params_*.json')):
    with open(fn, encoding='utf-8') as f:
        data['leagues'].update(json.load(f)['leagues'])
    os.remove(fn)
data['generated_at'] = datetime.now(timezone.utc).isoformat()
with open(DESTINO, 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False, separators=(',', ':'))
print('Ligas en params.json:', ', '.join(sorted(data['leagues'])))
