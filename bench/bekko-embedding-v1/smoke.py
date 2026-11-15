import onnxruntime as ort, numpy as np, json, time

so = ort.SessionOptions(); so.intra_op_num_threads=6; so.inter_op_num_threads=1
t0=time.time()
sess = ort.InferenceSession('/tmp/opencode/bekko-probe/onnx/model.onnx', so, providers=['CPUExecutionProvider'])
print(f"load: {time.time()-t0:.2f}s")
print("inputs:", [(i.name, i.shape, i.type) for i in sess.get_inputs()])
print("outputs:", [(o.name, o.shape, o.type) for o in sess.get_outputs()])

def rss():
    with open('/proc/self/status') as f:
        for l in f:
            if l.startswith('VmRSS'): return int(l.split()[1])//1024
base=rss()
print(f"RSS after load: {base} MB (delta over floor ~{base-39} MB)")

# tokenizer via tokenizers lib
from tokenizers import Tokenizer
tok = Tokenizer.from_file('/tmp/opencode/bekko-probe/tokenizer.json')

def embed(texts):
    encs = [tok.encode(t) for t in texts]
    L = max(len(e.ids) for e in encs)
    ids = np.zeros((len(encs), L), dtype=np.int64); mask = np.zeros((len(encs), L), dtype=np.int64)
    for i,e in enumerate(encs):
        ids[i,:len(e.ids)] = e.ids; mask[i,:len(e.ids)] = 1
    out = sess.run(None, {'input_ids': ids, 'attention_mask': mask})[0]  # [B, L, 384]
    # mean pool with mask
    m = mask[:,:,None].astype(np.float32)
    pooled = (out * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
    # L2 normalize
    pooled = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
    return pooled

pairs = [
    ("how to rotate aws credentials", "def rotate_keys(profile): refresh the access token via sts and update ~/.aws/credentials"),
    ("how to rotate aws credentials", "The chef seasoned the roux until it turned a golden brown color"),
    ("how to rotate aws credentials", "aws_credentials_rotate.py: lambda handler that expires old keys after creating new ones"),
    ("what is a binary search", "binary search: repeatedly halve the sorted interval comparing the midpoint to the target"),
]
v = embed([p[0] for p in pairs[:1]] + [p[1] for p in pairs])
q, docs = v[0], v[1:]
sims = docs @ q
print("ceremony check — sims (want [2] > [0] >> [1]):", [f"{s:.4f}" for s in sims])

# deployment-shaped latency: 28 chunks x ~160 tok, one batch
rng = np.random.default_rng(0)
ids = rng.integers(3, 250000, size=(28, 160), dtype=np.int64); mask = np.ones((28,160), dtype=np.int64)
sess.run(None, {'input_ids': ids, 'attention_mask': mask})  # warm
t0=time.time()
for _ in range(5): sess.run(None, {'input_ids': ids, 'attention_mask': mask})
dt=(time.time()-t0)/5
print(f"28x160 batch: {dt*1000:.0f} ms/batch | RSS peak: {rss()} MB")
# index-shape: 32 rows x 700 tok (median egr chunk)
ids = rng.integers(3, 250000, size=(32, 700), dtype=np.int64); mask=np.ones((32,700), dtype=np.int64)
t0=time.time(); sess.run(None, {'input_ids': ids, 'attention_mask': mask}); print(f"32x700 (chunk embed shape): {(time.time()-t0)*1000:.0f} ms | RSS: {rss()} MB")
