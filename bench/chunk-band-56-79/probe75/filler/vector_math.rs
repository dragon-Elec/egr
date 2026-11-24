/// Cosine similarity for int8 vectors, dequantised by the per-dimension scale.
/// The dot product is accumulated in f32: int32 accumulation overflows on a
/// 1024-dim vector whose scales are near 1.0.
