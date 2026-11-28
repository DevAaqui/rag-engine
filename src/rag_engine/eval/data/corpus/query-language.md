# Brindle Query Language (BQL)

BQL is the small command language used by the brindle shell and the client libraries.

## Basic commands

GET returns the value stored under a key. PUT writes a value, and DELETE removes a key by writing a tombstone that compaction eventually purges. SCAN iterates over keys in sorted order and accepts either a key prefix or an explicit start and end key.

## Time to live

A key can expire automatically. Writing PUT session:42 value TTL 3600 stores the value with a time to live of 3600 seconds. Expired keys stop being visible to reads immediately and are physically removed during the next compaction that touches them.

## Transactions

BQL supports multi-key transactions between BEGIN and COMMIT. Transactions use optimistic concurrency control with snapshot isolation: reads see a consistent snapshot taken when the transaction began, and a commit fails if another transaction modified any of the same keys in the meantime.

A single transaction may touch at most 10,000 keys, and a transaction that stays open longer than 30 seconds is aborted automatically. Long-running analytical scans should run outside transactions.

## Consistency hints

A read command may include the hint FOLLOWER to request a follower read, trading strict linearizability for lower latency.
