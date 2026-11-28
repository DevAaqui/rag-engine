# Security

## Transport encryption

All client and inter-node connections use TLS. BrindleDB only accepts TLS 1.3; older protocol versions are rejected during the handshake. Connections between nodes use mutual TLS, so every node must present a certificate signed by the cluster certificate authority.

## Authentication and authorization

Clients authenticate with API tokens. Each token carries one or more scopes: read, write or admin. The admin scope is required for cluster operations such as adding nodes or creating backups. API tokens expire after 90 days by default, and the expiry can be shortened per token when it is issued.

## Encryption at rest

Encryption at rest protects SSTables and WAL segments on disk using AES-256-GCM. Data keys are wrapped by a master key held in an external key management service, and the master key can be rotated without rewriting data because only the wrapped data keys need to be re-encrypted. Encryption at rest was added in version 2.1.

## Audit logging

When audit logging is enabled, every administrative action and every authentication failure is written to a separate append-only audit log, including the token identifier and client address. Regular data reads and writes are not audited because of their volume.
