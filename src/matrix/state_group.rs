//! Matrix state-group instance identity (`STGP` namespace).
//!
//! A state group is identified at two independent layers:
//! - its **content** (the shared HAMT) is keyed by the state `LtHash` and
//!   deduplicates equal state sets;
//! - a **derivation** (one instance per predecessor set + resulting state) is
//!   keyed by an `STGP` instance id and preserves the derivation DAG.
//!
//! Instance ids are deterministic, so replaying the same derivation is
//! idempotent and no counter or random allocator is needed. Equal `LtHash`
//! values with different parents stay distinct.
//!
//! An [`StateGroupInstance`] record carries its parent ids, the full state
//! `LtHash`, its [`StateRepresentation`] (a materialized HAMT root or a base
//! root plus an immutable delta overlay), and the [`StateGroupDerivation`] that
//! produced it; the instance id derives from the parents, the `LtHash`, and
//! that derivation (the representation is storage, not identity).
//!
//! The derivation is part of the identity on purpose: the same parents and the
//! same state reached through two different resolvers, or under two different
//! trust claims, are two different claims about the room and must never share
//! an id.

use crate::storage::DigestAlgorithm;
use crate::template::{
    derive_group_full_id, derive_group_member_collection_id, wrapping_add_le,
    MEMBER_NAMESPACE_STGP, NAMESPACE_BIAS_STGP,
};

/// Magic prefix of an encoded state-group instance record (`b"STGP"`).
pub const STATE_GROUP_RECORD_MAGIC: [u8; 4] = *b"STGP";
/// Version byte of a materialized state-group instance record format.
///
/// The version byte is followed by the [`StateGroupDerivation`] tags.
pub const STATE_GROUP_RECORD_VERSION: u8 = 0x01;
/// Version byte of an overlay (B+win) state-group instance record.
pub const STATE_GROUP_OVERLAY_RECORD_VERSION: u8 = 0x02;
/// Delta ids sealed into one immutable overlay window record.
pub const STATE_OVERLAY_WINDOW_SIZE: usize = 16;
/// Cumulative checkpoint interval for an overlay tail, in delta records.
pub const STATE_OVERLAY_TAIL_LIMIT: usize = 64;

/// Domain prefix for state-group instance identity hashing.
///
/// The resolver and trust mode are part of the derivation, so a group produced
/// by the first-parent fallback never collides with one produced by a real
/// resolver.
pub const STATE_GROUP_DOMAIN_PREFIX: &[u8] = b"mtxdb/state-group/v1";

/// Number of state groups between materialized state-lattice keyframes.
///
/// Intermediate groups store a small delta list against the last keyframe
/// instead of a full 2 KiB `LtHash`, so this is the upper bound on replay work
/// for a cold lattice read. 500 is the shared default across mtxdb and the
/// homeserver integration; Synapse's `MAX_STATE_DELTA_HOPS` of 100 applies to
/// full state rows and is not the right bound for compact lattice deltas.
pub const STATE_LATTICE_KEYFRAME_HOPS: u32 = 500;

/// A 128-bit state-group instance id (also a record/node id).
pub type StateGroupId = [u8; 16];

/// The state-resolution algorithm that produced a derivation.
///
/// The same parents and the same `LtHash` resolved by two algorithms are two
/// different derivations, so the resolver enters the instance id: a group
/// produced by the first-parent fallback never collides with one produced
/// by Matrix State Resolution, and resolver V1 never collides with V2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StateGroupResolver {
    /// The first-parent-wins fallback, used where no real resolution can run
    /// (incomplete auth closure, unrecognized room version).
    FirstParent,
    /// Matrix State Resolution v1 (room version 1).
    V1,
    /// Matrix State Resolution v2 (room versions 2-11).
    V2,
    /// Matrix State Resolution v2.1 (room version 12).
    V2_1,
    /// Matrix State Resolution v2.1.1 (room version 12.1): v2.1 plus the
    /// ban-evasion hardening rezzy gates behind this version.
    V2_1_1,
    /// Matrix State Resolution v2.2 (MSC4242 state DAGs).
    V2_2,
    /// Rezzy v3 certified causal governance (`tk.nutra.cdo.12`).
    V3,
}

impl StateGroupResolver {
    /// Stable wire tag stored in `STGP` records and hashed into instance ids.
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::FirstParent => 0,
            Self::V1 => 1,
            Self::V2 => 2,
            Self::V2_1 => 3,
            Self::V2_1_1 => 4,
            Self::V2_2 => 5,
            Self::V3 => 6,
        }
    }

    /// Parse a tag written by [`Self::tag`].
    ///
    /// # Errors
    /// Returns a static description for an unknown tag.
    pub const fn from_tag(tag: u8) -> Result<Self, &'static str> {
        match tag {
            0 => Ok(Self::FirstParent),
            1 => Ok(Self::V1),
            2 => Ok(Self::V2),
            3 => Ok(Self::V2_1),
            4 => Ok(Self::V2_1_1),
            5 => Ok(Self::V2_2),
            6 => Ok(Self::V3),
            _ => Err("unknown state-group resolver tag"),
        }
    }

    /// Short display name used in metadata and diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FirstParent => "first-parent",
            Self::V1 => "state-res-v1",
            Self::V2 => "state-res-v2",
            Self::V2_1 => "state-res-v2.1",
            Self::V2_1_1 => "state-res-v2.1.1",
            Self::V2_2 => "state-res-v2.2",
            Self::V3 => "state-res-v3",
        }
    }
}

/// The validation claim satisfied before a derivation was computed.
///
/// Recorded in the identity so a group computed from unverified input cannot
/// be mistaken for one computed from input whose signatures and auth rules
/// mtxdb checked itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StateGroupTrust {
    /// Inputs arrived with dispositions attached; no signature or auth-rule
    /// verification ran. The importer's default.
    TrustedImport,
    /// mtxdb verified event signatures, content hashes, and auth rules.
    ValidatedImport,
    /// Persisted validation results were replayed rather than recomputed.
    Replay,
}

impl StateGroupTrust {
    /// Stable wire tag stored in `STGP` records and hashed into instance ids.
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::TrustedImport => 0,
            Self::ValidatedImport => 1,
            Self::Replay => 2,
        }
    }

    /// Parse a tag written by [`Self::tag`].
    ///
    /// # Errors
    /// Returns a static description for an unknown tag.
    pub const fn from_tag(tag: u8) -> Result<Self, &'static str> {
        match tag {
            0 => Ok(Self::TrustedImport),
            1 => Ok(Self::ValidatedImport),
            2 => Ok(Self::Replay),
            _ => Err("unknown state-group trust tag"),
        }
    }

    /// Short display name used in metadata and diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TrustedImport => "trusted-import",
            Self::ValidatedImport => "validated-import",
            Self::Replay => "replay",
        }
    }
}

/// How a state-group derivation was produced: which resolver ran, and what the
/// importer had proven about its inputs beforehand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StateGroupDerivation {
    /// The state-resolution algorithm used.
    pub resolver: StateGroupResolver,
    /// The validation claim satisfied before resolving.
    pub trust: StateGroupTrust,
}

impl StateGroupDerivation {
    /// Bundles the two halves of a derivation.
    #[must_use]
    pub const fn new(resolver: StateGroupResolver, trust: StateGroupTrust) -> Self {
        Self { resolver, trust }
    }

    /// The two tags as hashed/serialized bytes, resolver first.
    #[must_use]
    pub const fn tag_bytes(self) -> [u8; 2] {
        [self.resolver.tag(), self.trust.tag()]
    }

    /// `"state-res-v2/trusted-import"` — for metadata and diagnostics.
    #[must_use]
    #[allow(clippy::string_slice, reason = "const str concat, not slicing")]
    pub fn as_str(&self) -> String {
        format!("{}/{}", self.resolver.as_str(), self.trust.as_str())
    }
}

/// A B+win overlay snapshot reference.
///
/// The immutable chain is a cumulative checkpoint followed by sealed 16-id
/// window records and the open tail delta ids. A reader fetches the checkpoint
/// and tail payloads directly, and resolves each window record to the delta ids
/// it seals.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateOverlayRef {
    /// The materialized base HAMT root record id (`MTHR`) this overlay sits on.
    pub base_root_id: StateGroupId,
    /// Optional cumulative checkpoint record id for the overlay since the base.
    pub checkpoint_id: Option<StateGroupId>,
    /// Sealed window records, oldest first; each names up to 16 delta ids.
    pub window_ids: Vec<StateGroupId>,
    /// Open tail delta ids, oldest first (fewer than the checkpoint limit).
    pub tail_delta_ids: Vec<StateGroupId>,
}

impl StateOverlayRef {
    /// An empty overlay over `base_root_id`.
    #[must_use]
    pub const fn new(base_root_id: StateGroupId) -> Self {
        Self {
            base_root_id,
            checkpoint_id: None,
            window_ids: Vec::new(),
            tail_delta_ids: Vec::new(),
        }
    }

    /// Number of delta records since the last checkpoint.
    #[must_use]
    pub fn tail_len(&self) -> usize {
        self.window_ids
            .len()
            .saturating_mul(STATE_OVERLAY_WINDOW_SIZE)
            .saturating_add(self.tail_delta_ids.len())
    }

    /// Every payload record id this snapshot references, for GC edges.
    #[must_use]
    pub fn payload_ids(&self) -> Vec<StateGroupId> {
        let mut ids = Vec::new();
        if let Some(checkpoint) = self.checkpoint_id {
            ids.push(checkpoint);
        }
        ids.extend(self.window_ids.iter().copied());
        ids.extend(self.tail_delta_ids.iter().copied());
        ids
    }
}

/// How a state group's state is stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StateRepresentation {
    /// A fully materialized `MTHR` root in the room's `STAT` collection.
    Materialized {
        /// The materialized HAMT root record id.
        root_id: StateGroupId,
    },
    /// A base `MTHR` root plus an immutable delta overlay (B+win).
    Overlay(StateOverlayRef),
}

impl StateRepresentation {
    /// The record id a reader fetches first for this representation.
    #[must_use]
    pub const fn primary_id(&self) -> StateGroupId {
        match self {
            Self::Materialized { root_id } => *root_id,
            Self::Overlay(overlay) => overlay.base_root_id,
        }
    }
}

/// One state-group derivation: its predecessors, state identity, storage
/// representation, and the rule that produced it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateGroupInstance {
    /// Predecessor instance ids; order is not significant.
    pub parents: Vec<StateGroupId>,
    /// The 256-bit state `LtHash` identifying the resulting state set.
    pub lthash: [u8; 32],
    /// Whether the state is a materialized HAMT or an overlay on a base root.
    pub representation: StateRepresentation,
    /// The resolver and trust claim this instance was derived under.
    pub derivation: StateGroupDerivation,
}

impl StateGroupInstance {
    /// This instance's id for `room_id`.
    #[must_use]
    pub fn id(&self, room_id: &str) -> StateGroupId {
        state_group_instance_id(room_id, &self.parents, &self.lthash, self.derivation)
    }

    /// The materialized root id when this instance is materialized.
    #[must_use]
    pub const fn materialized_root_id(&self) -> Option<StateGroupId> {
        match &self.representation {
            StateRepresentation::Materialized { root_id } => Some(*root_id),
            StateRepresentation::Overlay(_) => None,
        }
    }

    /// The overlay reference when this instance uses the overlay layout.
    #[must_use]
    pub const fn overlay(&self) -> Option<&StateOverlayRef> {
        match &self.representation {
            StateRepresentation::Overlay(overlay) => Some(overlay),
            StateRepresentation::Materialized { .. } => None,
        }
    }
}

/// Derive the 256-bit full instance id for a state-group derivation.
///
/// ```text
/// group_full_id    = BLAKE3-256("mtxdb/group/v1" || room_id)
/// stgp_full_id     = wrapping_add_le(group_full_id, NAMESPACE_BIAS_STGP)
/// instance_full_id = BLAKE3-256(domain || stgp_full_id || resolver || trust
///                               || canonical(parents) || lthash)
/// ```
///
/// The `STGP` namespace bias enters through the member derivation
/// (`wrapping_add_le`), matching the engine's other member collections. Parents
/// are sorted and deduplicated first, so the id depends only on the *set* of
/// predecessors. The derivation tags follow the namespace bias, so the same
/// state reached under a different resolver or trust claim is a different id.
#[must_use]
pub fn state_group_instance_full_id(
    room_id: &str,
    parents: &[StateGroupId],
    lthash: &[u8; 32],
    derivation: StateGroupDerivation,
) -> [u8; 32] {
    let stgp_full_id = wrapping_add_le(
        derive_group_full_id(room_id.as_bytes()),
        NAMESPACE_BIAS_STGP,
    );

    let mut sorted = parents.to_vec();
    sorted.sort_unstable();
    sorted.dedup();

    let parent_count = u32::try_from(sorted.len()).unwrap_or(u32::MAX);
    let mut hasher = DigestAlgorithm::Blake3.hasher();
    hasher.update(STATE_GROUP_DOMAIN_PREFIX);
    hasher.update(&stgp_full_id);
    hasher.update(&derivation.tag_bytes());
    hasher.update(&parent_count.to_le_bytes());
    for parent in &sorted {
        hasher.update(parent);
    }
    hasher.update(lthash);
    hasher.finalize()
}

/// Derive the 128-bit truncated instance id for a state-group derivation.
#[must_use]
pub fn state_group_instance_id(
    room_id: &str,
    parents: &[StateGroupId],
    lthash: &[u8; 32],
    derivation: StateGroupDerivation,
) -> StateGroupId {
    let full = state_group_instance_full_id(room_id, parents, lthash, derivation);
    let mut id = [0u8; 16];
    id.copy_from_slice(&full[..16]);
    id
}

/// The room's `STGP` member collection id, where its state-group instance
/// records live.
#[must_use]
pub fn state_group_collection_id(room_id: &str) -> Option<[u8; 16]> {
    derive_group_member_collection_id(MEMBER_NAMESPACE_STGP, room_id.as_bytes())
}

/// Encode an `STGP` instance record.
///
/// Materialized instances keep the `STGP\x01` layout:
///
/// ```text
/// "STGP" (4)
/// version 0x01 (1)
/// resolver tag (1)
/// trust tag (1)
/// parent count (u16 BE)
/// parent instance ids (16 bytes each, sorted, deduplicated)
/// state LtHash digest (32)
/// STAT/HAMT root node id (16)
/// ```
///
/// Overlay instances use `STGP\x02`, replacing the final root id with a
/// representation tag and the B+win chain reference:
///
/// ```text
/// ...
/// state LtHash digest (32)
/// representation tag 0x01 (overlay) (1)
/// base HAMT root id (16)
/// checkpoint present (u8) + optional checkpoint id (16)
/// window count (u16 BE) + window ids (16 each)
/// tail count (u16 BE) + tail delta ids (16 each)
/// ```
///
/// Parents are canonicalized so identical derivations encode identical bytes.
///
/// # Panics
/// Panics if the instance has more than `u16::MAX` parent or chain ids, which
/// cannot be reached by a bounded state-group derivation.
#[must_use]
#[allow(
    clippy::arithmetic_side_effects,
    reason = "fixed-width record layout arithmetic cannot overflow"
)]
pub fn encode_state_group_record(instance: &StateGroupInstance) -> Vec<u8> {
    let mut parents = instance.parents.clone();
    parents.sort_unstable();
    parents.dedup();
    let count = u16::try_from(parents.len()).expect("parent count fits u16");

    let mut out = Vec::new();
    out.extend_from_slice(&STATE_GROUP_RECORD_MAGIC);
    let (version, rep_bytes): (u8, Vec<u8>) = match &instance.representation {
        StateRepresentation::Materialized { root_id } => {
            (STATE_GROUP_RECORD_VERSION, root_id.to_vec())
        }
        StateRepresentation::Overlay(overlay) => {
            let mut bytes = Vec::with_capacity(17 + 1 + 17 + overlay.window_ids.len() * 16);
            bytes.push(0x01);
            bytes.extend_from_slice(&overlay.base_root_id);
            match overlay.checkpoint_id {
                Some(id) => {
                    bytes.push(1);
                    bytes.extend_from_slice(&id);
                }
                None => bytes.push(0),
            }
            for list in [&overlay.window_ids, &overlay.tail_delta_ids] {
                let len = u16::try_from(list.len()).expect("overlay chain id count fits u16");
                bytes.extend_from_slice(&len.to_be_bytes());
                for id in list {
                    bytes.extend_from_slice(id);
                }
            }
            (STATE_GROUP_OVERLAY_RECORD_VERSION, bytes)
        }
    };
    out.reserve(9 + parents.len() * 16 + 32 + rep_bytes.len());
    out.push(version);
    out.push(instance.derivation.resolver.tag());
    out.push(instance.derivation.trust.tag());
    out.extend_from_slice(&count.to_be_bytes());
    for parent in &parents {
        out.extend_from_slice(parent);
    }
    out.extend_from_slice(&instance.lthash);
    out.extend_from_slice(&rep_bytes);
    out
}

/// Decode an `STGP` instance record produced by [`encode_state_group_record`].
///
/// # Errors
/// Returns a static description if the magic, version, derivation tags,
/// representation tag, chain counts, or length are wrong.
#[allow(
    clippy::arithmetic_side_effects,
    clippy::too_many_lines,
    reason = "fixed-width record layout arithmetic cannot overflow"
)]
pub fn decode_state_group_record(bytes: &[u8]) -> Result<StateGroupInstance, &'static str> {
    if bytes.get(..4) != Some(STATE_GROUP_RECORD_MAGIC.as_slice()) {
        return Err("bad state-group record magic");
    }
    let version = *bytes.get(4).ok_or("truncated state-group record")?;
    if version != STATE_GROUP_RECORD_VERSION && version != STATE_GROUP_OVERLAY_RECORD_VERSION {
        return Err("unsupported state-group record version");
    }
    let resolver =
        StateGroupResolver::from_tag(*bytes.get(5).ok_or("truncated state-group record")?)?;
    let trust = StateGroupTrust::from_tag(*bytes.get(6).ok_or("truncated state-group record")?)?;
    let count = usize::from(u16::from_be_bytes([
        *bytes.get(7).ok_or("truncated state-group record")?,
        *bytes.get(8).ok_or("truncated state-group record")?,
    ]));
    let fixed_end = 9 + count * 16 + 32;
    if bytes.len() < fixed_end {
        return Err("state-group record length mismatch");
    }

    let mut offset = 9;
    let mut parents = Vec::with_capacity(count);
    for _ in 0..count {
        let mut id = [0u8; 16];
        id.copy_from_slice(&bytes[offset..offset + 16]);
        parents.push(id);
        offset += 16;
    }
    let mut lthash = [0u8; 32];
    lthash.copy_from_slice(&bytes[offset..offset + 32]);
    offset += 32;

    let representation = if version == STATE_GROUP_RECORD_VERSION {
        if bytes.len() != fixed_end + 16 {
            return Err("state-group record length mismatch");
        }
        let mut root_id = [0u8; 16];
        root_id.copy_from_slice(&bytes[offset..offset + 16]);
        StateRepresentation::Materialized { root_id }
    } else {
        let tag = *bytes.get(offset).ok_or("truncated state-group record")?;
        offset += 1;
        match tag {
            0x00 => {
                if bytes.len() != fixed_end + 1 + 16 {
                    return Err("state-group record length mismatch");
                }
                let mut root_id = [0u8; 16];
                root_id.copy_from_slice(&bytes[offset..offset + 16]);
                StateRepresentation::Materialized { root_id }
            }
            0x01 => {
                if bytes.len() < offset + 16 + 1 {
                    return Err("truncated state-group overlay record");
                }
                let mut base_root_id = [0u8; 16];
                base_root_id.copy_from_slice(&bytes[offset..offset + 16]);
                offset += 16;
                let checkpoint_id = match bytes[offset] {
                    0 => {
                        offset += 1;
                        None
                    }
                    1 => {
                        if bytes.len() < offset + 17 {
                            return Err("truncated state-group overlay checkpoint");
                        }
                        let mut id = [0u8; 16];
                        id.copy_from_slice(&bytes[offset + 1..offset + 17]);
                        offset += 17;
                        Some(id)
                    }
                    _ => return Err("bad state-group overlay checkpoint tag"),
                };
                let mut lists = [Vec::new(), Vec::new()];
                for list in &mut lists {
                    if bytes.len() < offset + 2 {
                        return Err("truncated state-group overlay chain count");
                    }
                    let len = usize::from(u16::from_be_bytes([bytes[offset], bytes[offset + 1]]));
                    offset += 2;
                    if bytes.len() < offset + len * 16 {
                        return Err("truncated state-group overlay chain ids");
                    }
                    list.reserve_exact(len);
                    for _ in 0..len {
                        let mut id = [0u8; 16];
                        id.copy_from_slice(&bytes[offset..offset + 16]);
                        list.push(id);
                        offset += 16;
                    }
                }
                if bytes.len() != offset {
                    return Err("state-group record length mismatch");
                }
                let [window_ids, tail_delta_ids] = lists;
                let overlay = StateOverlayRef {
                    base_root_id,
                    checkpoint_id,
                    window_ids,
                    tail_delta_ids,
                };
                if overlay.tail_len() >= STATE_OVERLAY_TAIL_LIMIT {
                    return Err("state-group overlay chain exceeds the tail limit");
                }
                StateRepresentation::Overlay(overlay)
            }
            _ => return Err("bad state-group representation tag"),
        }
    };

    Ok(StateGroupInstance {
        parents,
        lthash,
        representation,
        derivation: StateGroupDerivation::new(resolver, trust),
    })
}

/// The access relations the state-group layer exposes.
///
/// The two views are the same records read differently: the primary relation
/// returns every derivation (`SELECT *`), while grouping on `lthash` collapses
/// identical state content (`SELECT DISTINCT`). Only [`Self::InstanceByEvent`]
/// must be stored; the rest derive from the STGP records themselves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateGroupRelation {
    /// `instance_id -> STGP instance` (primary record id).
    Instance,
    /// `lthash -> many instance ids` (group STGP by `lthash`).
    InstancesByLtHash,
    /// `parent instance id -> many child instances` (invert `parents`).
    ChildrenByParent,
    /// `event_id -> instance id` (the state-group auxiliary mapping).
    InstanceByEvent,
}

impl StateGroupRelation {
    /// Every relation, primary first.
    pub const ALL: [Self; 4] = [
        Self::Instance,
        Self::InstancesByLtHash,
        Self::ChildrenByParent,
        Self::InstanceByEvent,
    ];

    /// Whether one key resolves to many values.
    #[must_use]
    pub const fn is_many(self) -> bool {
        matches!(self, Self::InstancesByLtHash | Self::ChildrenByParent)
    }

    /// Whether the relation is derived from STGP records rather than stored.
    #[must_use]
    pub const fn is_derived(self) -> bool {
        matches!(self, Self::InstancesByLtHash | Self::ChildrenByParent)
    }
}

#[cfg(test)]
#[path = "test_state_group.rs"]
mod tests;
