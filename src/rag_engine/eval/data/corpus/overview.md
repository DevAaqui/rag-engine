---
title: BrindleDB Overview
tags: [architecture, overview]
version: "2.3"
---

# BrindleDB Overview

BrindleDB is a fictional distributed key-value store used throughout this documentation set. It is designed for write-heavy workloads such as event ingestion, session storage and metrics buffering, where predictable write latency matters more than complex queries.

## Storage engine

BrindleDB uses a log-structured merge tree (LSM tree). Every write is first appended to the write-ahead log (WAL) and then inserted into an in-memory table called the memtable. When the memtable reaches its size limit it is frozen and flushed to disk as an immutable sorted file called an SSTable.

SSTables are organised into levels. Level 0 holds freshly flushed files whose key ranges may overlap; every deeper level holds files with non-overlapping key ranges. A background process called compaction merges files from one level into the next, discarding overwritten values and expired tombstones.

## Cluster model

A BrindleDB cluster is split into shards, and each shard is a Raft group. One replica of each shard acts as the leader and orders all writes for that shard. The cluster metadata, including the shard map, lives in a dedicated metadata shard that every node caches locally.

## Design goals

The project optimises for three properties: durable writes that survive a crash once acknowledged, horizontal scaling by adding shards, and simple operations with a single static binary and one configuration file. BrindleDB deliberately does not support secondary indexes or joins; applications that need them are expected to maintain their own index keys.
