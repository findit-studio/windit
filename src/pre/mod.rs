//! Pre-processing: turn a span into a fixed-width, padded window and its mask.
//!
//! A [`Span`] from a [`WindowPlan`](crate::plan::WindowPlan) selects a run of
//! real input elements. [`slice_pad_mask_into`] copies them into caller-supplied
//! `window`-length buffers, right-pads the remainder, and writes the matching
//! attention mask (`1` for real elements, `0` for padding) with zero heap
//! allocations — available even without `alloc`.
//!
//! With the `alloc` feature (the default), `slice_pad_mask` and
//! `try_slice_pad_mask` return owned `Vec` buffers. With the `packvec` feature,
//! `try_slice_pad_mask_packed` returns compact inline-or-shared `packvec::Vec`
//! and `packvec::Bytes` handles that avoid heap allocation for small windows
//! and clone in O(1) when heap-backed.

#[cfg(any(feature = "std", feature = "alloc"))]
use std::vec::Vec;

use crate::{error::WinditError, plan::Span};

#[cfg(test)]
mod tests;

/// Validate that `span` fits within a slice of length `elements_len`, returning
/// `span.start() + span.len()`.
fn check_span_bounds(elements_len: usize, span: &Span) -> Result<usize, WinditError> {
  let Some(required) = span.start().checked_add(span.len()) else {
    return Err(WinditError::InvalidSpan {
      start: span.start(),
      len: span.len(),
      window: span.window(),
    });
  };
  if required > elements_len {
    return Err(WinditError::DimMismatch {
      got: elements_len,
      expected: required,
    });
  }
  Ok(required)
}

/// Validate that `window` elements of `T` and `window` mask bytes each have a
/// representable array layout and can coexist in the address space alongside
/// the live `elements` input slice.
#[cfg(any(feature = "std", feature = "alloc"))]
fn check_alloc_layouts<T>(window: usize, elements: &[T]) -> Result<(), WinditError> {
  let too_large = || WinditError::AllocFailed { elements: window };
  let Ok(values_layout) = core::alloc::Layout::array::<T>(window) else {
    return Err(too_large());
  };
  if core::alloc::Layout::array::<u8>(window).is_err()
    || values_layout
      .size()
      .checked_add(core::mem::size_of_val(elements))
      .and_then(|bytes| bytes.checked_add(window))
      .is_none()
  {
    return Err(too_large());
  }
  Ok(())
}

/// Slice `elements` to `span`, right-pad to `span.window()` with `pad`, and
/// write the matching mask into caller-supplied buffers without allocating.
///
/// Copies the `span.len()` real elements `elements[span.start()..span.end()]`
/// into `out_values[..span.len()]`, fills `out_values[span.len()..]` with
/// `pad`, fills `out_mask[..span.len()]` with `1u8`, and fills
/// `out_mask[span.len()..]` with `0u8`.
///
/// All bounds and output-slice lengths are checked before any write, so an
/// error leaves `out_values` and `out_mask` untouched.
///
/// # Errors
///
/// - [`WinditError::InvalidSpan`] if `span.start() + span.len()` is not
///   representable as a `usize`.
/// - [`WinditError::DimMismatch`] if `span.end() > elements.len()` (reporting
///   `got = elements.len()` and `expected = span.end()`), or if either
///   `out_values.len()` or `out_mask.len()` differs from `span.window()`
///   (reporting `got = buf.len()` and `expected = span.window()`).
pub fn slice_pad_mask_into<T: Copy>(
  elements: &[T],
  span: &Span,
  pad: T,
  out_values: &mut [T],
  out_mask: &mut [u8],
) -> Result<(), WinditError> {
  let required = check_span_bounds(elements.len(), span)?;
  let window = span.window();
  if out_values.len() != window {
    return Err(WinditError::DimMismatch {
      got: out_values.len(),
      expected: window,
    });
  }
  if out_mask.len() != window {
    return Err(WinditError::DimMismatch {
      got: out_mask.len(),
      expected: window,
    });
  }

  let len = span.len();
  out_values[..len].copy_from_slice(&elements[span.start()..required]);
  out_values[len..].fill(pad);
  out_mask[..len].fill(1u8);
  out_mask[len..].fill(0u8);
  Ok(())
}

/// Slice `elements` to `span`, right-pad to the span's window size with `pad`,
/// and build the matching mask.
///
/// Both returned vectors have length `span.window`. The first `span.len`
/// positions are the real elements `elements[span.start..span.start + span.len]`
/// (mask `1`); the remaining `span.window - span.len` positions are `pad`
/// (mask `0`).
///
/// The span must be valid for `elements`, i.e. produced by a
/// [`WindowPlan`](crate::plan::WindowPlan) over the same sequence. A span that
/// runs past `elements` trips a debug assertion; use [`try_slice_pad_mask`] for
/// a checked variant, or [`slice_pad_mask_into`] to write into reusable buffers
/// without allocating.
///
/// Whether the span is well formed in itself is not this function's concern:
/// [`Span`] enforces `0 < len <= window` and a representable
/// [`end`](Span::end) at construction, in every build.
///
/// # Panics
///
/// Panics via a debug assertion (debug builds only) if `span.end() >
/// elements.len()`. Release builds panic on the slice index instead, which is
/// bounds-checked regardless.
///
/// Panics, in every build, if two `span.window()`-element buffers cannot be
/// allocated. A window is a caller-supplied count that need not correspond to
/// memory that exists — `WindowOptions::new(usize::MAX)` plans a perfectly valid
/// span over a one-element input — so this is reachable from a well-formed
/// geometry rather than only from a bug. [`try_slice_pad_mask`] reports it as
/// [`WinditError::AllocFailed`] instead.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
pub fn slice_pad_mask<T: Copy>(elements: &[T], span: &Span, pad: T) -> (Vec<T>, Vec<u8>) {
  debug_assert!(
    span.end() <= elements.len(),
    "span (start {}, len {}) runs past element length {}",
    span.start(),
    span.len(),
    elements.len()
  );
  let real = &elements[span.start()..span.end()];
  let window = span.window();

  let mut values = Vec::with_capacity(window);
  let mut mask = Vec::with_capacity(window);

  values.extend_from_slice(real);
  values.resize(window, pad);
  mask.resize(span.len(), 1u8);
  mask.resize(window, 0u8);

  (values, mask)
}

/// The checked counterpart of [`slice_pad_mask`]: validate the span against
/// `elements` before slicing.
///
/// # Errors
///
/// Returns [`WinditError::DimMismatch`] when the span runs past `elements`
/// (`span.end() > elements.len()`), reporting `got = elements.len()` and
/// `expected = span.end()`. Returns [`WinditError::InvalidSpan`] if the span's
/// end is not representable — which [`Span`]'s constructors already rule out,
/// so this arm exists only to keep the checked entry point total on its own
/// terms rather than by appeal to a distant invariant. Returns
/// [`WinditError::AllocFailed`] if the two `span.window()`-element buffers
/// cannot be allocated.
///
/// The allocation arm is the one that makes this variant worth calling. A span
/// is bounded by the elements it is applied to, but its *window* is not: a plan
/// built from `WindowOptions::new(usize::MAX)` over a one-element input yields
/// `(start 0, len 1, window usize::MAX)`, which satisfies every span invariant
/// and passes every check above. [`slice_pad_mask`] would then panic on a
/// capacity overflow; here the window is asked for rather than assumed.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
pub fn try_slice_pad_mask<T: Copy>(
  elements: &[T],
  span: &Span,
  pad: T,
) -> Result<(Vec<T>, Vec<u8>), WinditError> {
  let required = check_span_bounds(elements.len(), span)?;
  let window = span.window();
  check_alloc_layouts(window, elements)?;
  let real = &elements[span.start()..required];
  let too_large = || WinditError::AllocFailed { elements: window };

  // Reserve both vectors before extending or resizing either: the infallible
  // variant reaches the window through `Vec::with_capacity`, which panics on a
  // capacity overflow instead of returning. Reserving `values` first rejects
  // an impossible `T` layout without allocating `mask`, and reserving `mask`
  // before `values.resize` rejects an impossible window for zero-sized `T`
  // before any padding loop runs. `span.len() <= window` holds by the span
  // invariant, so neither `extend_from_slice` nor `resize` can reallocate.
  let mut values = Vec::new();
  values.try_reserve_exact(window).map_err(|_| too_large())?;
  let mut mask = Vec::new();
  mask.try_reserve_exact(window).map_err(|_| too_large())?;

  values.extend_from_slice(real);
  values.resize(window, pad);
  mask.resize(span.len(), 1u8);
  mask.resize(window, 0u8);

  Ok((values, mask))
}

/// The compact-buffer counterpart of `try_slice_pad_mask`: slice `elements` to
/// `span`, right-pad with `pad`, and return frozen [`packvec::Vec`] and
/// [`packvec::Bytes`] handles.
///
/// Small windows that fit within [`packvec::Vec::INLINE_CAPACITY`] (and
/// `packvec::Bytes::INLINE_CAPACITY` for the mask) stay inline with zero heap
/// allocations — even when built without `alloc`. Larger windows spill to
/// shared heap storage when `alloc` or `std` is enabled on targets with
/// pointer-width atomics, allowing O(1) reference-counted cloning across
/// threads. For caller-owned scratch buffers with no allocation at any window
/// size, use [`slice_pad_mask_into`].
///
/// # Errors
///
/// - [`WinditError::InvalidSpan`] if `span.start() + span.len()` is not
///   representable as a `usize`.
/// - [`WinditError::DimMismatch`] if `span.end() > elements.len()`, reporting
///   `got = elements.len()` and `expected = span.end()`.
/// - [`WinditError::AllocFailed`] if the buffers cannot be allocated or frozen
///   (including when the window exceeds inline capacity in a build without
///   `alloc` or without shared-storage support).
#[cfg(feature = "packvec")]
#[cfg_attr(docsrs, doc(cfg(feature = "packvec")))]
pub fn try_slice_pad_mask_packed<T: Copy + Send + Sync>(
  elements: &[T],
  span: &Span,
  pad: T,
) -> Result<(packvec::Vec<T>, packvec::Bytes), WinditError> {
  use packvec::BufMut as _;

  let required = check_span_bounds(elements.len(), span)?;
  let window = span.window();
  let len = span.len();
  let real = &elements[span.start()..required];
  let too_large = || WinditError::AllocFailed { elements: window };

  // Without heap shared-storage support under this crate's own declared
  // features (`alloc`/`std`) and target pointer-width atomics, only inline
  // windows can freeze — and an unrelated dependency unifying `packvec`'s
  // heap features must not turn this crate's allocation-free tier into a
  // heap allocation.
  #[cfg(not(all(any(feature = "std", feature = "alloc"), target_has_atomic = "ptr")))]
  if window > packvec::Vec::<T>::INLINE_CAPACITY || window > packvec::Bytes::INLINE_CAPACITY {
    return Err(too_large());
  }

  // Validate both array layouts and combined address-space fit up front so an
  // impossible `values` or `mask` layout fails in O(1) without allocating.
  #[cfg(all(any(feature = "std", feature = "alloc"), target_has_atomic = "ptr"))]
  check_alloc_layouts(window, elements)?;

  let (values, mask) = if len == window {
    // Full window: reserve the uninitialized mask before copying `values` so a
    // refused mask never pays to copy `real`, copy directly into a shared or
    // inline `packvec::Vec` (one allocation when spilled, with refcount header
    // room included), then fill the mask in one pass and freeze it.
    let mut mask = packvec::BytesMut::try_with_capacity(window).map_err(|_| too_large())?;
    let values = packvec::Vec::<T>::try_copy_from_slice_in(real, packvec::DEFAULT_ALLOC)
      .map_err(|_| too_large())?;
    mask.try_put_bytes(1u8, window).map_err(|_| too_large())?;
    let mask = mask.try_freeze().map_err(|_| too_large())?;
    (values, mask)
  } else {
    // Padded tail: reserve both uninitialized buffers before copying or
    // resizing either so an unservable allocation fails before proportional
    // work runs (including a zero-sized `T` with an unservable mask), and write
    // each mask byte once.
    let mut values = packvec::VecMut::<T>::try_with_capacity(window).map_err(|_| too_large())?;
    let mut mask = packvec::BytesMut::try_with_capacity(window).map_err(|_| too_large())?;
    values
      .try_extend_from_slice(real)
      .map_err(|_| too_large())?;
    values.try_resize(window, pad).map_err(|_| too_large())?;
    mask.try_put_bytes(1u8, len).map_err(|_| too_large())?;
    mask
      .try_put_bytes(0u8, window - len)
      .map_err(|_| too_large())?;

    let values = values.try_freeze().map_err(|_| too_large())?;
    let mask = mask.try_freeze().map_err(|_| too_large())?;
    (values, mask)
  };

  Ok((values, mask))
}
