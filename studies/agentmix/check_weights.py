from pathlib import Path
import json,hashlib
base=Path(__import__('os').environ['QWEN4_BASE'])
manifest=json.loads(Path('official-bf16-metadata.json').read_bytes())
refs={r['path']:r for r in manifest['shards']}
index=json.loads((base/'model.safetensors.index.json').read_bytes())['weight_map']
files=sorted({file for name,file in index.items()if name=='lm_head.weight' or name.startswith('model.language_model.layers.39.') or name.startswith('model.language_model.hyper_connection_mixer.')})
report={}
for name in files:
 with open(base/name,'rb')as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
 assert actual==refs[name]['sha256'],name
 report[name]=actual
 print('WEIGHT_SHA_OK',name,flush=True)
Path('backbone/weight-verification.json').write_text(json.dumps(report,indent=2))
