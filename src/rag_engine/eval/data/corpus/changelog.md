# Changelog

## 2.3.0

- The default compaction style changed from tiered to leveled, reducing read amplification for mixed workloads.
- The deprecated cache_size setting was removed; use block_cache_mb instead.
- Added the FOLLOWER read hint to BQL.

## 2.2.0

- Added incremental backups based on SSTable manifests.
- Backup retention is now configurable with backup_retention_days.

## 2.1.0

- Added encryption at rest using AES-256-GCM with external key management.
- API tokens gained per-token expiry.

## 2.0.0

- Replaced the old primary-backup replication with Raft consensus groups per shard.
- Introduced bounded-staleness follower reads.
- Breaking change: the client protocol moved to port 7400.
