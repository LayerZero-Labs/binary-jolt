//! I1-20's measurement hooks (`binary_jolt::runtime::measure`): a scope's peak resident memory shows the memory allocated
//! inside it, and a later scope's does not. In a process of its own (one test in this binary): in the lib's parallel
//! suite, other tests' allocations and frees and the allocator's retained pages make the process's resident size an
//! unreliable witness of one buffer (`scopes_record_bytes_peaks_and_order`).

use binary_jolt::runtime::measure::{scope, set_enabled, take};

#[test]
fn a_scope_peak_shows_its_own_allocation_and_a_later_scope_does_not() {
    set_enabled(true);
    let _ = take();
    const MIB: u64 = 1 << 20;
    let outer = scope("outer", None);
    let inner = scope("inner", None);
    // 64 MiB above glibc's mmap threshold, every page written: fresh resident pages in a fresh process.
    let big = vec![1u8; (64 * MIB) as usize];
    std::hint::black_box(&big);
    inner.end(None);
    drop(big);
    let after = scope("after", None);
    after.end(None);
    outer.end(None);
    set_enabled(false);
    let r = take();
    let find = |p: &str| r.iter().find(|x| x.phase == p).unwrap_or_else(|| panic!("no {p} record"));
    let (outer, inner, after) = (find("outer"), find("inner"), find("after"));
    assert!(outer.rss_peak >= inner.rss_peak, "the outer scope's peak covers the inner one's");
    assert_eq!((outer.depth, inner.depth, after.depth), (0, 1, 1));
    if cfg!(target_os = "linux") {
        assert!(inner.rss_peak >= inner.rss_start + 48 * MIB, "the inner scope saw the 64 MiB buffer: {inner:?}");
        // The buffer was unmapped before `after` opened, and the high-water mark was reset at its start.
        assert!(after.rss_peak + 32 * MIB <= inner.rss_peak, "the later scope's peak excludes the freed buffer: {after:?} {inner:?}");
    }
}
