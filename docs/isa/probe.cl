typedef float  f4 __attribute__((ext_vector_type(4)));
typedef half   h4 __attribute__((ext_vector_type(4)));
__kernel void fma32(__global const f4* a, __global const f4* b, __global f4* o) {
  size_t i = get_global_id(0); f4 acc = (f4)(0); for (int k=0;k<8;k++) acc = fma(a[i*8+k], b[i*8+k], acc); o[i]=acc; }
__kernel void fma16(__global const h4* a, __global const h4* b, __global h4* o) {
  size_t i = get_global_id(0); h4 acc = (h4)(0); for (int k=0;k<8;k++) acc += a[i*8+k]*b[i*8+k]; o[i]=acc; }
__kernel void rmsnorm(__global const f4* x, __global f4* o) {
  size_t i = get_global_id(0); f4 v = x[i]; float s = dot(v,v); o[i] = v * rsqrt(s/4.0f + 1e-6f); }
__kernel void gelu_tanh(__global const f4* x, __global f4* o) {
  size_t i = get_global_id(0); f4 v=x[i];
  o[i] = (f4)(0.5f)*v*((f4)(1.0f)+tanh((f4)(0.7978845608f)*(v+(f4)(0.044715f)*v*v*v))); }
__kernel void softmax4(__global const f4* x, __global f4* o) {
  size_t i = get_global_id(0); f4 v=x[i]; f4 e=exp(v-max(v.s0,max(v.s1,max(v.s2,v.s3)))); o[i]=e/(e.s0+e.s1+e.s2+e.s3); }
__kernel void dot8(__global const char4* a, __global const char4* b, __global int* o) {
  size_t i = get_global_id(0); char4 x=a[i], y=b[i]; o[i]=x.s0*y.s0+x.s1*y.s1+x.s2*y.s2+x.s3*y.s3; }
