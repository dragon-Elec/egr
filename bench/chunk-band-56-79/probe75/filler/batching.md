Requests are answered one at a time. Batching separate requests was measured at 0.58x
throughput: the padding needed to make one forward from unrelated lengths costs more than the
saved call overhead.
