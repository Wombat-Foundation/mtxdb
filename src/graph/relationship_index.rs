//! Local reverse relationship index for outgoing MSC4511 edges.
//!
//! This is a disposable local lookup table, not part of any event commitment.
//! One collection is derived per source scope and target event root, so a
//! reverse lookup reads only the target's dependents. Each record is keyed by
//! the source root plus predicate name and stores an opaque qualifier (for
//! example a reaction key or replacement room). Entries can be rebuilt from
//! selectively proven events and deleted without changing event IDs or proofs.

#![allow(clippy::arithmetic_side_effects)]

use bytes::Bytes;

use rezzy::unstable::msc4511::merkle::causal::CausalQueryKind;

use crate::causal_trie_store::{CausalTrieStore, Root};
use crate::database::{Database, DatabaseTransaction};
use crate::layout::ShardType;
use crate::storage::{NodeData, NodeId, StorageEngine, StorageError};
use crate::template::{derive_collection_id, MEMBER_NAMESPACE_INTL};

const MAGIC: [u8; 4] = *b"CRI1";
const MAX_PREDICATE_BYTES: usize = 128;
const MAX_QUALIFIER_BYTES: usize = 65_536;

/// One reverse-index edge under a target event root.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ReverseEdge {
    /// Relationship predicate name, for example `replies_to` or `reacts_to`.
    pub predicate: String,
    /// Source event root that emitted the edge.
    pub source: [u8; 32],
    /// Optional opaque predicate qualifier encoded by the producer.
    pub qualifier: Vec<u8>,
}

/// One reverse edge paired with its source event's proof against a causal root.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReverseEdgeProof {
    /// The local reverse-index edge.
    pub edge: ReverseEdge,
    /// Whether the source event is a member of the queried causal root.
    pub present: bool,
    /// Canonical v1 causal query kind (inclusion or non-inclusion).
    pub kind: CausalQueryKind,
    /// Canonical v1 single-key causal proof bytes.
    pub proof: Vec<u8>,
}

/// Persistent local reverse relationship index scoped to one room/context.
#[derive(Debug, Clone, Copy)]
pub struct ReverseRelationshipIndex {
    pool: ShardType,
    scope: [u8; 16],
}

impl ReverseRelationshipIndex {
    /// Address the reverse index of `scope`.
    #[must_use]
    pub fn new(pool: ShardType, scope: [u8; 16]) -> Self {
        Self { pool, scope }
    }

    fn collection_for(&self, target: &[u8; 32]) -> [u8; 16] {
        let mut canonical = b"causal-reverse:".to_vec();
        canonical.extend_from_slice(&self.scope);
        canonical.extend_from_slice(target);
        derive_collection_id(Some(MEMBER_NAMESPACE_INTL), &canonical)
    }

    fn record_id(predicate: &str, source: &[u8; 32]) -> NodeId {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"causal-reverse-edge-id:");
        hasher.update(
            &u32::try_from(predicate.len())
                .unwrap_or(u32::MAX)
                .to_be_bytes(),
        );
        hasher.update(predicate.as_bytes());
        hasher.update(source);
        let digest = hasher.finalize();
        let mut id = [0_u8; 16];
        id.copy_from_slice(&digest.as_bytes()[..16]);
        id
    }

    fn encode(edge: &ReverseEdge) -> Result<Vec<u8>, StorageError> {
        let predicate_len = u16::try_from(edge.predicate.len())
            .map_err(|_| StorageError::Corrupt("reverse predicate too long".to_owned()))?;
        if edge.predicate.is_empty() || edge.predicate.len() > MAX_PREDICATE_BYTES {
            return Err(StorageError::Corrupt("reverse predicate length".to_owned()));
        }
        if edge.qualifier.len() > MAX_QUALIFIER_BYTES {
            return Err(StorageError::Corrupt(
                "reverse qualifier too long".to_owned(),
            ));
        }
        let qualifier_len = u32::try_from(edge.qualifier.len())
            .map_err(|_| StorageError::Corrupt("reverse qualifier length".to_owned()))?;
        let mut out =
            Vec::with_capacity(4 + 2 + edge.predicate.len() + 32 + 4 + edge.qualifier.len());
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&predicate_len.to_be_bytes());
        out.extend_from_slice(edge.predicate.as_bytes());
        out.extend_from_slice(&edge.source);
        out.extend_from_slice(&qualifier_len.to_be_bytes());
        out.extend_from_slice(&edge.qualifier);
        Ok(out)
    }

    fn decode(bytes: &[u8]) -> Result<ReverseEdge, StorageError> {
        if bytes.get(..4) != Some(MAGIC.as_slice()) {
            return Err(StorageError::Corrupt("reverse edge magic".to_owned()));
        }
        let predicate_len = u16::from_be_bytes(
            bytes
                .get(4..6)
                .ok_or_else(|| StorageError::Corrupt("reverse edge predicate length".to_owned()))?
                .try_into()
                .map_err(|_| StorageError::Corrupt("reverse edge predicate length".to_owned()))?,
        ) as usize;
        if predicate_len == 0 || predicate_len > MAX_PREDICATE_BYTES {
            return Err(StorageError::Corrupt(
                "reverse edge predicate length".to_owned(),
            ));
        }
        let predicate_end = 6 + predicate_len;
        let predicate = String::from_utf8(
            bytes
                .get(6..predicate_end)
                .ok_or_else(|| StorageError::Corrupt("reverse edge predicate".to_owned()))?
                .to_vec(),
        )
        .map_err(|_| StorageError::Corrupt("reverse edge predicate UTF-8".to_owned()))?;
        let source_slice = bytes
            .get(predicate_end..predicate_end + 32)
            .ok_or_else(|| StorageError::Corrupt("reverse edge source".to_owned()))?;
        let mut source = [0_u8; 32];
        source.copy_from_slice(source_slice);
        let qualifier_len = u32::from_be_bytes(
            bytes
                .get(predicate_end + 32..predicate_end + 36)
                .ok_or_else(|| StorageError::Corrupt("reverse edge qualifier length".to_owned()))?
                .try_into()
                .map_err(|_| StorageError::Corrupt("reverse edge qualifier length".to_owned()))?,
        ) as usize;
        if qualifier_len > MAX_QUALIFIER_BYTES {
            return Err(StorageError::Corrupt(
                "reverse edge qualifier length".to_owned(),
            ));
        }
        let qualifier_start = predicate_end + 36;
        let qualifier = bytes
            .get(qualifier_start..qualifier_start + qualifier_len)
            .ok_or_else(|| StorageError::Corrupt("reverse edge qualifier".to_owned()))?
            .to_vec();
        if qualifier_start + qualifier_len != bytes.len() {
            return Err(StorageError::Corrupt(
                "reverse edge trailing bytes".to_owned(),
            ));
        }
        Ok(ReverseEdge {
            predicate,
            source,
            qualifier,
        })
    }

    /// Insert or replace a batch of edges under one target root atomically.
    ///
    /// # Errors
    /// Returns an error for an invalid predicate/qualifier or transaction
    /// failure.
    pub fn put_many(
        &self,
        db: &Database,
        target: &[u8; 32],
        edges: &[ReverseEdge],
    ) -> Result<(), StorageError> {
        if edges.is_empty() {
            return Ok(());
        }
        let collection = self.collection_for(target);
        let txn = db.begin_transaction();
        for edge in edges {
            let encoded = Self::encode(edge)?;
            txn.put(
                self.pool,
                collection,
                Self::record_id(&edge.predicate, &edge.source),
                &NodeData::new(Bytes::from(encoded)),
            )?;
        }
        txn.commit()
    }

    /// Remove one edge from the target's reverse list.
    ///
    /// # Errors
    /// Returns an error for a corrupt record or transaction failure.
    pub fn remove(
        &self,
        db: &Database,
        target: &[u8; 32],
        predicate: &str,
        source: &[u8; 32],
    ) -> Result<bool, StorageError> {
        let collection = self.collection_for(target);
        let id = Self::record_id(predicate, source);
        let txn = db.begin_transaction();
        let records = txn.get(self.pool, &collection, &[id])?;
        let Some(record) = records.into_iter().next().flatten() else {
            return Ok(false);
        };
        let decoded = Self::decode(&record.bytes)?;
        if decoded.predicate != predicate || decoded.source != *source {
            return Err(StorageError::Corrupt(
                "reverse edge id collision".to_owned(),
            ));
        }
        txn.remove(self.pool, collection, id)?;
        txn.commit()?;
        Ok(true)
    }

    /// Read all reverse edges under `target`, optionally filtered by predicate.
    ///
    /// # Errors
    /// Returns an error for corrupt records or enumeration/storage failure.
    pub fn lookup(
        &self,
        db: &Database,
        target: &[u8; 32],
        predicate: Option<&str>,
    ) -> Result<Vec<ReverseEdge>, StorageError> {
        let collection = self.collection_for(target);
        let ids = match db.pool(self.pool).collection_record_ids(&collection) {
            Ok(ids) => ids,
            Err(StorageError::NotFound(_)) => return Ok(Vec::new()),
            Err(error) => return Err(error),
        };
        let txn: DatabaseTransaction<'_> = db.begin_transaction();
        let records = txn.get(self.pool, &collection, &ids)?;
        let mut out = Vec::new();
        for record in records.into_iter().flatten() {
            let decoded = Self::decode(&record.bytes)?;
            if predicate.is_none_or(|wanted| decoded.predicate == wanted) {
                out.push(decoded);
            }
        }
        out.sort();
        Ok(out)
    }

    /// Execute a reverse lookup and prove each source against a persistent causal root.
    ///
    /// The returned proof is a canonical v1 single-key proof read directly
    /// from `store`; inclusion means the source event is in that root and
    /// non-inclusion means it is not. The local index remains a disposable
    /// lookup cache and this proofs only the listed edges, not completeness.
    ///
    /// # Errors
    /// Returns an error for corrupt index records, absent/corrupt trie nodes,
    /// or storage failure.
    pub fn lookup_with_root_proofs(
        &self,
        db: &Database,
        target: &[u8; 32],
        predicate: Option<&str>,
        store: &CausalTrieStore,
        root: Root,
    ) -> Result<Vec<ReverseEdgeProof>, StorageError> {
        let edges = self.lookup(db, target, predicate)?;
        let mut out = Vec::with_capacity(edges.len());
        for edge in edges {
            let (kind, proof) = store.prove_v1(db, root, &edge.source)?;
            out.push(ReverseEdgeProof {
                present: kind == CausalQueryKind::Inclusion,
                kind,
                proof,
                edge,
            });
        }
        Ok(out)
    }
}
