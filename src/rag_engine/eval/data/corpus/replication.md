# Replication and Consistency

## Raft groups

Each shard is replicated with the Raft consensus protocol. The default replication factor is 3, so every shard has one leader and two followers. A write is acknowledged once a majority of replicas, which is two out of three by default, have persisted it to their write-ahead logs.

## Leader election

Followers expect a heartbeat from the leader. If no heartbeat arrives within the randomized election timeout of 150 to 300 milliseconds, a follower becomes a candidate and starts an election. Randomizing the timeout makes split votes rare.

## Read modes

Clients choose a read mode per request. Leader reads are linearizable and always served by the shard leader. Follower reads may be served by any replica and offer bounded staleness: a follower refuses the read if it is more than 500 milliseconds behind the leader. Follower reads spread load across replicas and reduce cross-zone traffic.

## Snapshots and log truncation

To keep the replicated log from growing forever, each replica takes a snapshot of its state machine every 50,000 log entries and truncates the log before that point. A replica that falls too far behind is caught up by streaming the latest snapshot rather than replaying individual entries.

## Membership changes

Replicas are added and removed with joint consensus, so a shard never loses its majority during a reconfiguration. Rebalancing moves one replica at a time and waits for it to catch up before removing the old one.
