use super::*;
#[cfg(any(feature = "std", feature = "alloc"))]
use std::vec;

use crate::plan::{WindowOptions, WindowPlan};

#[test]
fn into_full_window_all_real() {
  let s = Span::new(0, 4, 4);
  let mut values = [99; 4];
  let mut mask = [99u8; 4];
  slice_pad_mask_into(&[1, 2, 3, 4, 5], &s, 0, &mut values, &mut mask).unwrap();
  assert_eq!(values, [1, 2, 3, 4]);
  assert_eq!(mask, [1, 1, 1, 1]);
}

#[test]
fn into_partial_window_right_padded_masked() {
  let s = Span::new(8, 2, 4);
  let input = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19];
  let mut values = [99; 4];
  let mut mask = [99u8; 4];
  slice_pad_mask_into(&input, &s, 7, &mut values, &mut mask).unwrap();
  assert_eq!(values, [18, 19, 7, 7]);
  assert_eq!(mask, [1, 1, 0, 0]);
}

#[test]
fn into_validates_bounds_and_output_lengths_without_mutating() {
  let oob = Span::new(9, 4, 4);
  let mut values = [99; 4];
  let mut mask = [99u8; 4];
  assert_eq!(
    slice_pad_mask_into(&[0; 10], &oob, 0i32, &mut values, &mut mask),
    Err(WinditError::DimMismatch {
      got: 10,
      expected: 13
    })
  );
  assert_eq!(values, [99; 4]);
  assert_eq!(mask, [99; 4]);

  let s = Span::new(0, 2, 4);
  let mut short_values = [99; 3];
  assert_eq!(
    slice_pad_mask_into(&[1, 2], &s, 0, &mut short_values, &mut mask),
    Err(WinditError::DimMismatch {
      got: 3,
      expected: 4
    })
  );
  assert_eq!(short_values, [99; 3]);
  assert_eq!(mask, [99; 4]);

  let mut long_values = [99; 5];
  assert_eq!(
    slice_pad_mask_into(&[1, 2], &s, 0, &mut long_values, &mut mask),
    Err(WinditError::DimMismatch {
      got: 5,
      expected: 4
    })
  );
  assert_eq!(long_values, [99; 5]);
  assert_eq!(mask, [99; 4]);

  let mut short_mask = [99u8; 2];
  assert_eq!(
    slice_pad_mask_into(&[1, 2], &s, 0, &mut values, &mut short_mask),
    Err(WinditError::DimMismatch {
      got: 2,
      expected: 4
    })
  );
  assert_eq!(values, [99; 4]);
  assert_eq!(short_mask, [99; 2]);

  let mut long_mask = [99u8; 6];
  assert_eq!(
    slice_pad_mask_into(&[1, 2], &s, 0, &mut values, &mut long_mask),
    Err(WinditError::DimMismatch {
      got: 6,
      expected: 4
    })
  );
  assert_eq!(values, [99; 4]);
  assert_eq!(long_mask, [99; 6]);
}

#[test]
fn into_featureless_plan_and_slice_pipeline_uses_stack_only() {
  // Runs under `--no-default-features` (no `alloc` linked at all), proving the
  // plan -> slice/pad/mask pipeline works without heap allocation.
  let opts = WindowOptions::new(4).with_overlap(1);
  let input = [10u16, 20, 30, 40, 50, 60, 70, 80];
  let count = WindowPlan::span_count(&opts, input.len()).unwrap();
  assert_eq!(count, 3);

  let mut spans = [Span::new(0, 1, 1); 4];
  let written = WindowPlan::spans_into(&opts, input.len(), &mut spans).unwrap();
  assert_eq!(written, 3);

  let mut values = [0u16; 4];
  let mut mask = [0u8; 4];

  slice_pad_mask_into(&input, &spans[0], 0, &mut values, &mut mask).unwrap();
  assert_eq!(values, [10, 20, 30, 40]);
  assert_eq!(mask, [1, 1, 1, 1]);

  slice_pad_mask_into(&input, &spans[1], 0, &mut values, &mut mask).unwrap();
  assert_eq!(values, [40, 50, 60, 70]);
  assert_eq!(mask, [1, 1, 1, 1]);

  slice_pad_mask_into(&input, &spans[2], 999, &mut values, &mut mask).unwrap();
  assert_eq!(values, [70, 80, 999, 999]);
  assert_eq!(mask, [1, 1, 0, 0]);
}

#[test]
fn into_unrepresentable_span_end_reports_dim_mismatch() {
  let s = Span::try_new(usize::MAX - 1, 1, 1).unwrap();
  let mut values = [99u8; 1];
  let mut mask = [99u8; 1];
  assert_eq!(
    slice_pad_mask_into(&[0u8; 4], &s, 0, &mut values, &mut mask),
    Err(WinditError::DimMismatch {
      got: 4,
      expected: usize::MAX
    })
  );
  assert_eq!(values, [99]);
  assert_eq!(mask, [99]);
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn planner_window_beyond_the_allocator_is_a_typed_error() {
  // `WindowPlan::spans` with window `usize::MAX` over a one-element input is a
  // legal plan: the sole span is (start 0, len 1, window usize::MAX), which
  // satisfies every `Span` invariant and is in bounds for the slice it is then
  // applied to. So the checked entry point is reached with nothing left to
  // reject -- and buffering `usize::MAX` elements is what it must not do by
  // panicking, since returning `Result` instead of panicking is the whole point
  // of the `try_` variant.
  //
  // Debug and release both run this: the failure was `Vec::with_capacity`'s
  // capacity overflow, which is not a debug assertion.
  let spans = WindowPlan::spans(&WindowOptions::new(usize::MAX), 1).unwrap();
  assert_eq!(spans, vec![Span::new(0, 1, usize::MAX)]);

  assert_eq!(
    try_slice_pad_mask(&[42u8], &spans[0], 0),
    Err(WinditError::AllocFailed {
      elements: usize::MAX
    })
  );

  #[derive(Clone, Copy, Debug, PartialEq)]
  struct ZeroSized;
  assert_eq!(
    try_slice_pad_mask(&[ZeroSized], &spans[0], ZeroSized),
    Err(WinditError::AllocFailed {
      elements: usize::MAX
    })
  );

  let overflow_u32 = (isize::MAX as usize / core::mem::size_of::<u32>()) + 1;
  let overflow_span = Span::new(0, 1, overflow_u32);
  assert_eq!(
    try_slice_pad_mask(&[1u32], &overflow_span, 0),
    Err(WinditError::AllocFailed {
      elements: overflow_u32
    })
  );
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn plan_longer_than_the_allocator_is_a_typed_error() {
  // The same class one step earlier: `input_len` is a caller-supplied count, not
  // a slice length, so an untrusted one drives the plan's own `Vec`. Uncapped,
  // this walked toward `usize::MAX` spans one `push` at a time; the plan length
  // is now computed and reserved up front, so an unservable one is reported
  // rather than approached.
  assert_eq!(
    WindowPlan::spans(&WindowOptions::new(1), usize::MAX),
    Err(WinditError::AllocFailed {
      elements: usize::MAX
    })
  );

  // A cap keeps its own error: planning aborts at the cap, so it never asks the
  // allocator for the full (unservable) plan in the first place.
  assert_eq!(
    WindowPlan::spans(&WindowOptions::new(1).with_max_windows(10), usize::MAX),
    Err(WinditError::TooManyWindows { got: 11, max: 10 })
  );
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn full_window_all_real() {
  let s = Span::new(0, 4, 4);
  let (w, m) = slice_pad_mask(&[1, 2, 3, 4, 5], &s, 0);
  assert_eq!(w, vec![1, 2, 3, 4]);
  assert_eq!(m, vec![1, 1, 1, 1]);
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn partial_window_right_padded_masked() {
  let s = Span::new(8, 2, 4);
  let (w, m) = slice_pad_mask(&[0; 10], &s, 7);
  assert_eq!(w.len(), 4);
  assert_eq!(m, vec![1, 1, 0, 0]);
  assert_eq!(&w[2..], &[7, 7]);
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
#[should_panic]
fn slice_pad_mask_oob_panics_before_allocating() {
  let _ = slice_pad_mask::<()>(&[], &Span::new(0, 1, isize::MAX as usize), ());
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn try_variant_errors_on_oob() {
  let s = Span::new(9, 4, 4);
  assert!(try_slice_pad_mask(&[0; 10], &s, 0i32).is_err());
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn unrepresentable_span_end_never_reaches_the_slice() {
  // Before the span invariant was enforced in release, this geometry reached
  // `try_slice_pad_mask`, wrapped `start + len` to `0`, passed the length check
  // and panicked on the slice index. It is now rejected where it is built.
  assert!(matches!(
    Span::try_new(usize::MAX, 1, 1),
    Err(WinditError::InvalidSpan { .. })
  ));

  // The largest span that does exist runs past any real slice, so the checked
  // entry point reports the mismatch with the exact required length rather than
  // wrapping into a length that would appear to fit.
  let s = Span::try_new(usize::MAX - 1, 1, 1).unwrap();
  assert_eq!(
    try_slice_pad_mask(&[0u8; 4], &s, 0),
    Err(WinditError::DimMismatch {
      got: 4,
      expected: usize::MAX
    })
  );
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn try_variant_ok_matches_unchecked() {
  let s = Span::new(8, 2, 4);
  let checked = try_slice_pad_mask(&[0; 10], &s, 7).unwrap();
  let unchecked = slice_pad_mask(&[0; 10], &s, 7);
  assert_eq!(checked, unchecked);

  let mut values = [0; 4];
  let mut mask = [0u8; 4];
  slice_pad_mask_into(&[0; 10], &s, 7, &mut values, &mut mask).unwrap();
  assert_eq!(values.as_slice(), checked.0.as_slice());
  assert_eq!(mask.as_slice(), checked.1.as_slice());
}

#[cfg(feature = "packvec")]
#[test]
fn packed_inline_windows_require_no_heap_block() {
  // A 4-byte window fits inline in `packvec::Vec<u8>` and `packvec::Bytes` on
  // both 32-bit and 64-bit targets, so this passes even without `alloc`.
  let full = Span::new(0, 4, 4);
  let (values, mask) = try_slice_pad_mask_packed(&[10u8, 20, 30, 40, 50], &full, 0).unwrap();
  assert_eq!(values.as_slice(), &[10u8, 20, 30, 40]);
  assert_eq!(mask.as_slice(), &[1u8, 1, 1, 1]);
  assert!(values.allocator().is_none());
  assert!(mask.allocator().is_none());

  let partial = Span::new(3, 2, 4);
  let (values, mask) = try_slice_pad_mask_packed(&[10u8, 20, 30, 40, 50], &partial, 7).unwrap();
  assert_eq!(values.as_slice(), &[40u8, 50, 7, 7]);
  assert_eq!(mask.as_slice(), &[1u8, 1, 0, 0]);
  assert!(values.allocator().is_none());
  assert!(mask.allocator().is_none());

  let oob = Span::new(4, 3, 4);
  assert_eq!(
    try_slice_pad_mask_packed(&[0u8; 5], &oob, 0),
    Err(WinditError::DimMismatch {
      got: 5,
      expected: 7
    })
  );
}

#[cfg(feature = "packvec")]
#[test]
fn packed_unrepresentable_window_is_alloc_failed() {
  let huge = Span::new(0, 1, usize::MAX);
  assert_eq!(
    try_slice_pad_mask_packed(&[42u8], &huge, 0),
    Err(WinditError::AllocFailed {
      elements: usize::MAX
    })
  );
  // Zero-sized elements must also fail in O(1) via the byte mask limit rather
  // than spinning on `resize`.
  #[derive(Clone, Copy, Debug, PartialEq)]
  struct ZeroSized;
  assert_eq!(
    try_slice_pad_mask_packed(&[ZeroSized], &huge, ZeroSized),
    Err(WinditError::AllocFailed {
      elements: usize::MAX
    })
  );

  // An unrepresentable `values` layout whose byte mask would fit in `isize::MAX`
  // must fail without allocating or zeroing the mask.
  let overflow_u32 = (isize::MAX as usize / core::mem::size_of::<u32>()) + 1;
  let overflow_span = Span::new(0, 1, overflow_u32);
  assert_eq!(
    try_slice_pad_mask_packed(&[1u32], &overflow_span, 0),
    Err(WinditError::AllocFailed {
      elements: overflow_u32
    })
  );
}

#[cfg(all(
  feature = "packvec",
  not(all(any(feature = "std", feature = "alloc"), target_has_atomic = "ptr"))
))]
#[test]
fn packed_inline_only_rejects_window_past_inline_capacity() {
  let window = packvec::Bytes::INLINE_CAPACITY + 1;
  let span = Span::new(0, 1, window);
  assert_eq!(
    try_slice_pad_mask_packed(&[1u8], &span, 0),
    Err(WinditError::AllocFailed { elements: window })
  );

  let u32_window = packvec::Vec::<u32>::INLINE_CAPACITY + 1;
  let u32_span = Span::new(0, 1, u32_window);
  assert_eq!(
    try_slice_pad_mask_packed(&[1u32], &u32_span, 0),
    Err(WinditError::AllocFailed {
      elements: u32_window
    })
  );
}

#[cfg(all(
  feature = "packvec",
  any(feature = "std", feature = "alloc"),
  target_has_atomic = "ptr"
))]
#[test]
fn packed_heap_windows_match_try_slice_pad_mask_and_share_on_clone() {
  let input: std::vec::Vec<u32> = (0..600).collect();
  for span in [Span::new(0, 512, 512), Span::new(300, 300, 512)] {
    let (expected_values, expected_mask) = try_slice_pad_mask(&input, &span, 9999).unwrap();
    let (values, mask) = try_slice_pad_mask_packed(&input, &span, 9999).unwrap();
    assert_eq!(values.as_slice(), expected_values.as_slice());
    assert_eq!(mask.as_slice(), expected_mask.as_slice());
    assert!(values.allocator().is_some());
    assert!(mask.allocator().is_some());

    let values_clone = values.clone();
    let mask_clone = mask.clone();
    assert!(core::ptr::eq(values.as_ptr(), values_clone.as_ptr()));
    assert!(core::ptr::eq(mask.as_ptr(), mask_clone.as_ptr()));
  }

  // Spilled `values` (8 * 4 = 32 bytes) with inline `mask` (8 bytes) on both
  // 32-bit and 64-bit targets, across both full and padded windows.
  for span in [Span::new(0, 8, 8), Span::new(0, 5, 8)] {
    let (expected_values, expected_mask) = try_slice_pad_mask(&input, &span, 9999).unwrap();
    let (values, mask) = try_slice_pad_mask_packed(&input, &span, 9999).unwrap();
    assert_eq!(values.as_slice(), expected_values.as_slice());
    assert_eq!(mask.as_slice(), expected_mask.as_slice());
    assert!(values.allocator().is_some());
    assert!(mask.allocator().is_none());

    let values_clone = values.clone();
    assert!(core::ptr::eq(values.as_ptr(), values_clone.as_ptr()));
  }
}
