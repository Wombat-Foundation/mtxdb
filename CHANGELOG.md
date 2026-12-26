# Changelog

## Unreleased

### Deletion ledger

- Pools now require a `deleted.collections` ledger once they hold any history.
  A pristine writable pool creates an empty ledger at initialization, and a
  lazy shared pool creates it on first write. Opening an initialized pool whose
  ledger is missing is refused instead of treating it as having no deletions,
  which would make deleted collections visible again. The runtime reload and
  repack paths apply the same rule. The error text now says to restore the
  ledger from a matched backup; only an operator who has verified the pool
  never deleted a collection should create an empty file.
- Read-only handles no longer write the ledger. Refreshing a recreated
  collection could rewrite it from the reader's older view and erase deletions
  the writer had made since. This does not restore deletions already lost.
- A read-only handle now refuses `put`, `put_many`, `remove`, the established
  writes and repack. Before, a `put` to a deleted or new collection reported
  success and wrote files the writer owns, and a repack replaced pack files.
- `refresh_collection` on a read-only handle now drops a collection the writer
  has deleted, instead of going on serving what it had loaded.
- Deleting a collection now syncs the WAL before it writes the ledger, for both
  direct and transactional deletes. Before, a power cut in between could bring
  part of the deleted collection back. Each delete costs one WAL sync, unless
  the WAL is already synced that far.
- Opening a pool now rejects an index checkpoint from before a collection was
  deleted and recreated, and scans the packs instead. Before, a crash soon after
  the recreation could show the deleted records again: in read-only opens such
  as `mtxdb get` and `export`, and in the writer itself when it had no WAL.
- `mtxdb put`, `remove` and `drop` now work on a database a server has written.
  Before, they failed with "this store is configured for journaled writes". Each
  command is one transaction. Note that `drop` can now delete collections from a
  stopped server's database, where it used to be refused.
- The reload of the ledger notices a same-length rewrite within one second.
- `migrate-synapse` refuses a source pool with history and no ledger, and
  initializes every destination pool with a deletion ledger.

### Logging

- Library diagnostics now go through `tracing` when the `logging` feature is
  enabled. Events use targets starting with `mtxdb`, and the library installs
  no subscriber. Without the feature the same messages still print to stderr.
- The bundled stderr subscriber moved to the new `logging-stderr` feature,
  which also gates `logging::init()`. The CLI's `logging` feature enables it.
  Embedding hosts should install their own subscriber and leave
  `logging-stderr` off.
- `logging::init()` now writes to stderr, as documented, instead of stdout.
- Failures and repairs that were previously silent now log a message. Errors
  report the WAL being disabled until a reopen, a failed background committer, a
  committed transaction that cannot be applied, and a disabled shard or run
  index. Warnings report an incomplete WAL or pack tail being cut off, a full
  scan at open, an index or run index being rebuilt from the packs, and a pack
  that cannot be sealed (including at startup) or retired. At info level, the
  library reports how many changes were recovered from the WAL at open.
- Every pool that holds data now requires its `deleted.collections` ledger. A new
  pool gets an empty one with its first write. Opening fails when the ledger is
  missing, unreadable or has an invalid length, instead of treating it as empty
  and risking resurrection of deleted collections. Restore it from a matched
  backup; create an empty file only for a pool known never to have deleted a
  collection. This includes stores written before this change.

### Added: content-addressed HAMTs

mtxdb bundles `rezzy`'s persistent HAMT (CHAMP) for content-addressed trees:

- `mtxdb::hamt` re-exports the trie. It is generic over any key and value
  types with a `HamtCodec` encoding, and routes keys by their encoded bytes, so
  equal entries give byte-identical nodes everywhere.
- `mtxdb::hamt_store` persists those trees in a collection: each node is a
  record under the first 16 bytes of its structural hash, verified against the
  full hash on every read, and `put_nodes` stages a tree into a
  `DatabaseTransaction` so it commits with the roots that name it.
- `mtxdb::state_hamt` is the Matrix room-state layer on top: `MTHR` root
  records and `MTHN` nodes in a room's `STAT` collection, shared by the
  importer and server integrations.

### Platform support

- The HAMT modules build on every target, including 32-bit x86: `rezzy` and
  `rezzy-recon` are regular dependencies with their default features there too.
