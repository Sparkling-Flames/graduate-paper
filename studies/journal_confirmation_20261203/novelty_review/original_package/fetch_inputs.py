"""Fetch the fixed, public prediction archives needed by the two audit scripts."""
from pathlib import Path
import json
import urllib.request

BASE = Path(__file__).resolve().parent
manifest = json.loads((BASE / 'input_manifest.json').read_text())
for item in manifest['inputs']:
    target = BASE / item['local_path']
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(item['url'], headers={'User-Agent': 'journal-evidence-audit'})
    with urllib.request.urlopen(request, timeout=60) as response:
        content = response.read()
    target.write_bytes(content)
    print(f'{item["local_path"]}: {len(content)} bytes')
