#![cfg_attr(all(not(feature = "std"), not(test)), no_std)]
#![allow(clippy::manual_map)]
#![cfg_attr(feature = "nightly", allow(internal_features))]
#![cfg_attr(feature = "nightly", feature(core_intrinsics))]

//! A small inline SIMD-accelerated hashmap designed for small amounts of data.
//!
//! Map types live in [`map`] and set types in [`set`].
//!
//! # Examples
//!
//! ```
//! # #[cfg(feature = "std")] {
//! use small_map::SmallMap;
//!
//! let mut map: SmallMap<8, &str, i32> = SmallMap::new();
//! map.insert("a", 1);
//! map.insert("b", 2);
//!
//! assert_eq!(map.get(&"a"), Some(&1));
//! assert!(map.contains_key(&"b"));
//! assert!(map.is_inline()); // Still stored inline
//! # }
//! ```
//!
//! # `no_std`
//!
//! With `std`, heap hashing defaults to `std::collections::hash_map::RandomState`.
//! Without `std`, neither hasher has an implicit default: specify both `SH` and `SI`, or use a
//! supported external hasher's type alias. Supply custom hashers with
//! [`map::SmallMap::with_hashers`]. Inline storage does not allocate; spilling beyond the inline
//! capacity requires `alloc`.
//!
//! ```
//! #[cfg(feature = "fxhash")]
//! {
//!     let mut map = small_map::FxSmallMap::<8, u32, u32>::new();
//!     map.insert(1, 2);
//!     assert_eq!(map.get(&1), Some(&2));
//! }
//! ```

#[macro_use]
mod macros;
mod inline;
pub mod map;
mod raw;
pub mod set;

/// Re-exported from [`hashbrown`] for custom key equivalence lookups.
///
/// Allows using a different type for lookups than the key type stored in the map.
pub use hashbrown::Equivalent;

// Plain `SmallMap`, `SmallSet` should be available from crate root.
pub use map::SmallMap;
pub use set::SmallSet;

#[cfg(feature = "serde")]
mod serde;

#[cfg(feature = "std")]
pub(crate) type DefaultHeapHasher = std::collections::hash_map::RandomState;

#[cfg(feature = "rapidhash")]
pub(crate) type DefaultInlineHasher = rapidhash::fast::RandomState;
#[cfg(all(not(feature = "rapidhash"), feature = "fxhash"))]
pub(crate) type DefaultInlineHasher = rustc_hash::FxBuildHasher;
#[cfg(all(not(feature = "rapidhash"), not(feature = "fxhash"), feature = "ahash"))]
pub(crate) type DefaultInlineHasher = core::hash::BuildHasherDefault<ahash::AHasher>;
#[cfg(all(
    feature = "std",
    not(feature = "rapidhash"),
    not(feature = "fxhash"),
    not(feature = "ahash")
))]
pub(crate) type DefaultInlineHasher = DefaultHeapHasher;

/// Default threshold for switching from linear search to SIMD hash search.
/// When `N` or `len` is less than this value, linear search is used.
/// Equal to the SIMD group width (16 on SSE2, 8 on NEON; the generic backend
/// uses u64 (width 8) for 64-bit pointers or aarch64/x86_64/wasm32, and u32
/// (width 4) otherwise).
pub const DEFAULT_LINEAR_THRESHOLD: usize = raw::Group::WIDTH;

/// Type alias for [`map::SmallMap`] using [`rapidhash`](https://docs.rs/rapidhash) as the heap hasher.
///
/// Since rapidhash is a fast hasher, `LINEAR_THRESHOLD` is set to 8 to prefer SIMD search earlier.
///
/// Requires the `rapidhash` feature.
#[cfg(feature = "rapidhash")]
pub type RapidSmallMap<const N: usize, K, V> =
    map::SmallMap<N, K, V, rapidhash::fast::RandomState, DefaultInlineHasher, 8>;

/// Type alias for [`map::SmallMap`] using [`rustc_hash::FxBuildHasher`] as the heap hasher.
///
/// Requires the `fxhash` feature.
#[cfg(feature = "fxhash")]
pub type FxSmallMap<const N: usize, K, V> =
    map::SmallMap<N, K, V, rustc_hash::FxBuildHasher, DefaultInlineHasher>;

/// Type alias for [`map::SmallMap`] using [`ahash::AHasher`] as the heap hasher.
///
/// Requires the `ahash` feature.
#[cfg(feature = "ahash")]
pub type ASmallMap<const N: usize, K, V> =
    map::SmallMap<N, K, V, core::hash::BuildHasherDefault<ahash::AHasher>, DefaultInlineHasher>;

/// Type alias for [`set::SmallSet`] using [`rapidhash`](https://docs.rs/rapidhash) as the heap hasher.
///
/// Since rapidhash is a fast hasher, `LINEAR_THRESHOLD` is set to 8 to prefer SIMD search earlier.
///
/// Requires the `rapidhash` feature.
#[cfg(feature = "rapidhash")]
pub type RapidSmallSet<const N: usize, T> =
    set::SmallSet<N, T, rapidhash::fast::RandomState, DefaultInlineHasher, 8>;

/// Type alias for [`set::SmallSet`] using [`rustc_hash::FxBuildHasher`] as the heap hasher.
///
/// Requires the `fxhash` feature.
#[cfg(feature = "fxhash")]
pub type FxSmallSet<const N: usize, T> =
    set::SmallSet<N, T, rustc_hash::FxBuildHasher, DefaultInlineHasher>;

/// Type alias for [`set::SmallSet`] using [`ahash::AHasher`] as the heap hasher.
///
/// Requires the `ahash` feature.
#[cfg(feature = "ahash")]
pub type ASmallSet<const N: usize, T> =
    set::SmallSet<N, T, core::hash::BuildHasherDefault<ahash::AHasher>, DefaultInlineHasher>;
