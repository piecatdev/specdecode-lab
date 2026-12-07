"""Download a pinned original checkpoint; never convert or quantize weights."""
import hashlib
import json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

root = Path(__file__).resolve().parents[1]
manifest = root / 'model.lock.json'
repo = 'Qwen/Qwen2.5-1.5B-Instruct'
revision = json.loads(manifest.read_text())['revision'] if manifest.exists() else HfApi().model_info(repo).sha
path = Path(snapshot_download(repo, revision=revision, local_dir=root / 'models/target', allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja', 'LICENSE', 'README.md']))
files = {str(p.relative_to(path)): hashlib.file_digest(p.open('rb'), 'sha256').hexdigest() for p in sorted(path.rglob('*')) if p.is_file() and '.cache' not in p.parts}
record = {'repo': repo, 'revision': revision, 'files_sha256': files}
if manifest.exists() and record != json.loads(manifest.read_text()):
    raise RuntimeError('Downloaded files do not match model.lock.json')
manifest.write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps({'repo': repo, 'revision': revision, 'files': len(files)}))
