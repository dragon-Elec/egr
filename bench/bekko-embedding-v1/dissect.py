import onnx, collections
m = onnx.load('onnx/model.onnx')
g = m.graph
print("== OP CENSUS ==")
ops = collections.Counter(n.op_type for n in g.node)
for op,ct in ops.most_common(15): print(f"  {op}: {ct}")
print("== INITIALIZERS (stored weights) by dtype ==")
bytype = collections.defaultdict(lambda: [0,0])
for init in g.initializer:
    import numpy as np
    n_elem = 1
    for d in init.dims: n_elem *= d
    bytype[init.data_type][0] += 1; bytype[init.data_type][1] += n_elem
DT={1:'float32',2:'uint8',3:'int8',7:'int64',9:'bool',10:'float16',12:'uint32',13:'uint64'}
for dt,(cnt,ele) in bytype.items():
    print(f"  {DT.get(dt,dt)}: {cnt} tensors, {ele/1e6:.1f}M elems ({ele*4/1e6:.0f} MB @4B)")
print("== biggest tensors ==")
inits = sorted(g.initializer, key=lambda i: -(__import__('math').prod(i.dims) if i.dims else 1))[:5]
for i in inits:
    n = 1
    for d in i.dims: n *= d
    print(f"  {i.name}: dims={list(i.dims)} dtype={DT.get(i.data_type)} = {n/1e6:.1f}M elems")
print("== input/output ==")
for i in g.input: print("  in:", i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim])
for o in g.output: print("  out:", o.name)
# how is sliding attention implemented? look for window/unfold/roll ops
suspects = [n.op_type for n in g.node if n.op_type in ('Unfold','Roll','Gather','Slice','Concat','Transpose','Reshape','Einsum','MatMul','Mul')]
print("== attention-implementation suspects ==", collections.Counter(suspects))
