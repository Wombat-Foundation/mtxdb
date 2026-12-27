//! Shared wire primitives for fixed-width ordered keys and compact integers.
//!
//! This module deliberately contains data-layout code only. Tree traversal,
//! probing, and I/O stay in their owning modules so a macro expansion never
//! hides a state machine from the debugger or the borrow checker.

#![allow(clippy::arithmetic_side_effects, clippy::cast_possible_truncation)]

use crate::storage::StorageError;

/// One fixed-width field whose big-endian encoding sorts like its value.
pub trait OrderedField: Copy + Eq + Ord {
    /// Encoded width in bytes.
    const LEN: usize;

    /// Append this field to `out` in memcomparable order.
    fn encode_into(&self, out: &mut Vec<u8>);

    /// Decode exactly one field from `bytes`.
    ///
    /// # Errors
    /// Returns [`StorageError::Corrupt`] when the slice is not [`Self::LEN`]
    /// bytes.
    fn decode_from(bytes: &[u8]) -> Result<Self, StorageError>;
}

impl OrderedField for i64 {
    const LEN: usize = 8;

    fn encode_into(&self, out: &mut Vec<u8>) {
        let mut bytes = self.to_be_bytes();
        bytes[0] ^= 0x80;
        out.extend_from_slice(&bytes);
    }

    fn decode_from(bytes: &[u8]) -> Result<Self, StorageError> {
        let mut bytes = <[u8; 8]>::try_from(bytes)
            .map_err(|_| StorageError::Corrupt("ordered i64 field length".to_owned()))?;
        bytes[0] ^= 0x80;
        Ok(Self::from_be_bytes(bytes))
    }
}

macro_rules! impl_unsigned_field {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl OrderedField for $ty {
                const LEN: usize = core::mem::size_of::<$ty>();

                fn encode_into(&self, out: &mut Vec<u8>) {
                    out.extend_from_slice(&self.to_be_bytes());
                }

                fn decode_from(bytes: &[u8]) -> Result<Self, StorageError> {
                    <[u8; core::mem::size_of::<$ty>()]>::try_from(bytes)
                        .map(Self::from_be_bytes)
                        .map_err(|_| {
                            StorageError::Corrupt(concat!(
                                "ordered ",
                                stringify!($ty),
                                " field length"
                            )
                            .to_owned())
                        })
                }
            }
        )+
    };
}

impl_unsigned_field!(u64, u32, u16, u8);

impl<const N: usize> OrderedField for [u8; N] {
    const LEN: usize = N;

    fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(self);
    }

    fn decode_from(bytes: &[u8]) -> Result<Self, StorageError> {
        <[u8; N]>::try_from(bytes)
            .map_err(|_| StorageError::Corrupt("ordered byte-array field length".to_owned()))
    }
}

/// Define a fixed-width ordered key and its [`crate::ordered_index::OrderedKey`]
/// implementation from a field list.
///
/// The leading field is the scan prefix; the remaining fields are compared in
/// declaration order. Every field must implement [`OrderedField`].
///
/// ```
/// use mtxdb::define_ordered_key;
/// use mtxdb::storage::NodeId;
///
/// define_ordered_key! {
///     pub struct ExampleKey(*b"EXK1") {
///         prefix scope: [u8; 16],
///         sequence: i64,
///         event: NodeId,
///     }
/// }
/// ```
#[macro_export]
macro_rules! define_ordered_key {
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident ( $schema:expr ) {
            prefix $prefix:ident : $prefix_ty:ty,
            $( $field:ident : $field_ty:ty ),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        $vis struct $name {
            /// Leading scan-prefix field.
            pub $prefix: $prefix_ty,
            $(
                /// Ordered field.
                pub $field: $field_ty,
            )+
        }

        impl $crate::ordered_index::OrderedKey for $name {
            type Prefix = $prefix_ty;

            const WIRE_LEN: usize = <$prefix_ty as $crate::wire::OrderedField>::LEN
                $( + <$field_ty as $crate::wire::OrderedField>::LEN )+;
            const SCHEMA_TAG: [u8; 4] = $schema;

            fn prefix(&self) -> Self::Prefix {
                self.$prefix
            }

            fn encode_into(&self, out: &mut Vec<u8>) {
                $crate::wire::OrderedField::encode_into(&self.$prefix, out);
                $(
                    $crate::wire::OrderedField::encode_into(&self.$field, out);
                )+
            }

            #[allow(clippy::arithmetic_side_effects)]
            fn decode(bytes: &[u8]) -> Result<Self, $crate::storage::StorageError> {
                if bytes.len() != Self::WIRE_LEN {
                    return Err($crate::storage::StorageError::Corrupt(
                        "ordered key length".to_owned(),
                    ));
                }
                let mut offset = 0;
                let $prefix = {
                    let end = offset
                        + <$prefix_ty as $crate::wire::OrderedField>::LEN;
                    let value = <$prefix_ty as $crate::wire::OrderedField>::decode_from(
                        &bytes[offset..end],
                    )?;
                    offset = end;
                    value
                };
                $(
                    let $field = {
                        let end = offset
                            + <$field_ty as $crate::wire::OrderedField>::LEN;
                        let value = <$field_ty as $crate::wire::OrderedField>::decode_from(
                            &bytes[offset..end],
                        )?;
                        offset = end;
                        value
                    };
                )+
                let _ = offset;
                Ok(Self {
                    $prefix,
                    $( $field ),+
                })
            }
        }
    };
}
