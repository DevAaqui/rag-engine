# Installing BrindleDB

## Requirements

BrindleDB runs on 64-bit Linux and macOS. Production deployments require Linux with kernel 5.10 or newer, because the storage engine relies on io_uring for asynchronous disk I/O. A minimum of 4 GB of RAM is recommended per node, and data directories should live on SSD or NVMe storage.

## Install methods

The recommended method is the static binary published for each release. Download the archive, verify its SHA-256 checksum, and place the brindle binary on your PATH. Container images are also published, and a Helm chart is available for Kubernetes.

## Default ports and paths

Out of the box a node listens for client traffic on port 7400 and for internal replication traffic between nodes on port 7401. The HTTP admin and metrics endpoint listens on port 7480 and exposes Prometheus metrics at the /metrics path.

By default all data is stored under /var/lib/brindle, and the configuration file is read from /etc/brindle/brindle.toml. Both locations can be changed with the --data-dir and --config command-line flags.

## Starting a single node

To try BrindleDB locally, run brindle start --single-node. Single-node mode disables replication and is intended only for development and testing; it should never be used to store data you cannot afford to lose.
