# Configuration Reference

BrindleDB reads a single TOML file, brindle.toml. Every setting can also be supplied as an environment variable by upper-casing the key and adding the BRINDLE_ prefix, for example BRINDLE_MEMTABLE_SIZE_MB.

## Storage settings

The memtable_size_mb setting controls how large the in-memory table may grow before it is flushed to an SSTable. The default memtable size is 64 MB. Larger memtables reduce write amplification but increase recovery time after a crash, because more of the write-ahead log must be replayed.

The wal_sync setting controls durability of the write-ahead log. In the default batch mode the WAL is fsynced every 10 milliseconds, grouping concurrent writes into a single disk flush. Setting wal_sync to always fsyncs before every acknowledgement, which is the safest but slowest option.

The compaction_style setting accepts leveled or tiered. Leveled compaction keeps read amplification low and is the default since version 2.3.

## Caching

The block_cache_mb setting sizes the shared block cache used for SSTable data blocks. The default block cache is 256 MB. The cache uses a CLOCK-Pro eviction policy, which resists scans better than plain LRU.

## File handles

The max_open_files setting limits how many SSTable files a node keeps open at once. The default limit is 512 open files; raise it if you see frequent table-cache misses in the metrics.
