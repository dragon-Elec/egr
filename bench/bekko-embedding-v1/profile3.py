import onnxruntime as ort, numpy as np, json, glob, os
so = ort.SessionOptions(); so.intra_op_num_threads=6; so.inter_op_num_threads=1; so.enable_profiling=True
sess = ort.InferenceSession('onnx/model.onnx', so, providers=['CPUExecutionProvider'])
rng = np.random.default_rng(0)
ids = rng.integers(3, 250000, size=(32, 128), dtype=np.int64); mask=np.ones((32,128), dtype=np.int64)
sess.run(None, {'input_ids': ids, 'attention_mask': mask})
# ORT appends to the same profile file per session; find newest and diff
files = lambda: sorted(glob.glob('onnxruntime_profile*.json'), key=os.path.getmtime)
pre = files()
sess.run(None, {'input_ids': ids, 'attention_mask': mask})
import time; time.sleep(0.5)
post = files()
cand = [f for f in post if f not in pre] or post[-1:]
ev = [e for e in json.load(open(cand[-1])) if e.get('cat')=='Node' and e['name'].endswith('_kernel_time')]
# if file reused, take only the LAST session worth: simple heuristic - just use total, we only run this session
attn = sum(e['dur'] for e in ev if '/attn/' in e['name'])
mlp  = sum(e['dur'] for e in ev if '/mlp/' in e['name'])
emb  = sum(e['dur'] for e in ev if 'embedding' in e['name'].lower() or 'tok_emb' in e['name'].lower())
tot  = sum(e['dur'] for e in ev)
print(f"total {tot/1000:.0f} ms | attn {attn/1000:.0f} ({attn/tot*100:.0f}%) | mlp {mlp/1000:.0f} | emb {emb/1000:.0f}")
print(f"attn us/token @32x128: {attn/4096:.1f} | @8x700 was: {1821/5600:.1f}")
