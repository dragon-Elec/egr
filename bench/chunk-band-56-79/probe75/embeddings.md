# Representing text as coordinates

A transformer turns a passage into a point in a high-dimensional space.
Passages that mean similar things land near each other, so finding
relevant material becomes a geometry problem instead of a word-matching
problem. Matryoshka training makes the leading coordinates of the point
remain useful on their own, letting a consumer keep only the first part
of the array and shrink the artifact dramatically.

Eight-bit storage compresses each coordinate to a single byte against a
per-coordinate ruler. With group-wise rulers the loss is negligible;
with one global ruler, a single outlier crushes everything else toward
the middle of the range.
