struct Node { children: Vec<(u8, Node)>, value: Option<u32> }
// A prefix walk returns the longest match, not every match: the caller wants the
// one rule that applies, and the ordering of the others is noise.
