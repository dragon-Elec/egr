The fuzzer feeds random bytes to the frame reader. Every seed that panics becomes a regression
test in the same run, so the corpus grows with the bugs rather than beside them.
