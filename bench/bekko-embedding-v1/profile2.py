import onnxruntime as ort, numpy as np, json, glob, time
so = ort.SessionOptions(); so.intra_op_num_threads=6; so.inter_op_num_threads=1; so.enable_profiling=True
sess = ort.InferenceSession('onnx/model.onnx', so, providers=['CPUExecutionProvider'])
rng = np.random.default_rng(0)
ids = rng.integers(3, 250000, size=(32, 128), dtype=np.int64); mask=np.ones((32,128), dtype=np.int64)
sess.run(None, {'input_ids': ids, 'attention_mask': mask})  # warm
before = set(glob.glob('onnxruntime_profile*.json'))
sess.run(None, {'input_ids': ids, 'attention_mask': mask})
new = list(set(glob.glob('onnxruntime_profile*.json')) - before)
ev = [e for e in json.load(open(new[0])) if e.get('cat')=='Node' and e['name'].endswith('_kernel_time')]
attn = sum(e['dur'] for e in ev if '/attn/' in e['name'])
emb  = sum(e['dur'] for e in ev if 'embedding' in e['name'].lower() or 'tok_emb' in e['name'].lower())
mlp  = sum(e['dur'] for e in ev if '/mlp/' in e['name'])
tot  = sum(e['dur'] for e in ev)
print(f"32x128 (4096 tok): total {tot/1000:.0f} ms | attn {attn/1000:.0f} ({attn/tot*100:.0f}%) | mlp {mlp/1000:.0f} | emb {emb/1000:.0f}")
print(f"attn per token here: {attn/4096:.1f} us   (at 8x700 it was {1821/5600:.1f} us)")
