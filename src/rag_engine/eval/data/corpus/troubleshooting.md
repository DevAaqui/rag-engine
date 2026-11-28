# Troubleshooting

## E1042: quorum unavailable

This error means a shard cannot reach a majority of its replicas, so it cannot elect a leader or acknowledge writes. With the default replication factor, losing two of the three replicas of a shard triggers it. Check network connectivity between nodes on the replication port and confirm that the nodes are running.

## E2001: write stall

Writes stall when compaction falls behind. When the number of level-0 SSTables reaches level0_stop_writes_trigger, which defaults to 36 files, the node pauses incoming writes until compaction reduces the count. Before that point, writes are slowed down gradually once level-0 reaches 20 files. Raising compaction_rate_limit_mb or adding disk bandwidth usually resolves persistent stalls.

## Disk full

A node switches itself to read-only mode when disk usage reaches 95 percent, rejecting writes with error E3005 while still serving reads. Free space or add capacity, then the node returns to read-write mode automatically once usage drops below 90 percent.

## Slow startup after a crash

Startup time after an unclean shutdown is dominated by replaying the write-ahead log into a fresh memtable. Very large memtable sizes make this replay longer.
