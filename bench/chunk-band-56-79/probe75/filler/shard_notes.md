Each shard owns one lock and one file. A rebuild rewrites one shard and leaves the rest
alone, which is the whole point: the cost of a change is proportional to the shard it touched.
