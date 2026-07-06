//! Memory profiler — a tracking global allocator, in pure Rust.
//!
//! Attributes live memory to its allocation sites: it answers "what is holding
//! memory right now, and where did it come from". Leaks are just a special
//! case; it also shows which container or code path holds the bulk of memory.
//!
//! [`MemProfiler`] wraps the system allocator, captures a backtrace on every
//! allocation and stores `address -> {size, order, stack}`. Freed blocks are
//! removed from the map, so at any moment it holds exactly the live
//! allocations; the report groups them by stack and shows where the bytes went.
//!
//! Usage: install as `#[global_allocator]`, call [`MemProfiler::init`], then
//! inspect via [`std::fmt::Display`] or walk live blocks with
//! [`MemProfiler::for_each_live`].
//!
//! Tracking itself allocates (the map, the backtrace), which without a guard
//! would recurse infinitely through `GlobalAlloc`. The guard is thread-local
//! ([`Pause`]), not a lock, so reentrancy never turns into a deadlock.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    collections::{BTreeMap, HashMap},
    fmt,
    sync::{
        Mutex, MutexGuard,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

/// Stack depth stored inline in each record (no per-record heap allocation).
/// The storage is global and cannot be parameterized by type, so the cap is
/// fixed here; the allocator fills `min(STACK_SIZE, MAX_STACK)` frames.
const MAX_STACK: usize = 32;

/// A single live allocation. `Copy`: the stack is stored inline, no `Vec`.
#[derive(Clone, Copy)]
struct Record {
    size: usize,
    order: usize,
    len: usize,
    stack: [usize; MAX_STACK],
}

impl Record {
    #[inline]
    fn stack(&self) -> &[usize] {
        &self.stack[..self.len]
    }
}

/// Owned snapshot of a record together with its address — for use outside the
/// shard locks.
#[derive(Clone, Copy)]
struct Snap {
    addr: usize,
    size: usize,
    order: usize,
    rec: Record,
}

impl Snap {
    #[inline]
    fn stack(&self) -> &[usize] {
        self.rec.stack()
    }
}

/// Number of map shards (power of two). Each shard is an independent `Mutex`:
/// threads whose addresses fall into different shards don't contend on one lock.
const SHARD_COUNT: usize = 64;

/// The live-allocation map, sharded by address. `BTreeMap` and `Mutex` both
/// have const constructors, which lets the array be initialized statically,
/// with no lazy-init.
static SHARDS: [Mutex<BTreeMap<usize, Record>>; SHARD_COUNT] =
    [const { Mutex::new(BTreeMap::new()) }; SHARD_COUNT];

/// Shard for an address. Hashes the high bits: aligned allocations have zero
/// low bits, so a naive `addr % N` would funnel everything into a couple of
/// shards.
#[inline]
fn shard_of(addr: usize) -> &'static Mutex<BTreeMap<usize, Record>> {
    let idx = (addr.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize & (SHARD_COUNT - 1);
    &SHARDS[idx]
}

/// Lock a shard, recovering from poisoning: the map data stays valid even if a
/// thread panicked while holding the lock, so the shard isn't dropped from
/// tracking forever.
#[inline]
fn lock_shard(m: &Mutex<BTreeMap<usize, Record>>) -> MutexGuard<'_, BTreeMap<usize, Record>> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Monotonic allocation-order counter. Doubles as the total count of recorded
/// allocations since start (or last [`MemProfiler::reset`]).
static ORDER: AtomicUsize = AtomicUsize::new(0);
/// Total recorded deallocations.
static DEALLOCS: AtomicUsize = AtomicUsize::new(0);
/// Running live totals, maintained incrementally so reads are O(1) and peaks
/// can be tracked without scanning the map.
static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE_BLOCKS: AtomicUsize = AtomicUsize::new(0);
/// High-water marks of the two counters above.
static PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);
static PEAK_BLOCKS: AtomicUsize = AtomicUsize::new(0);
/// Tracking is active only after [`MemProfiler::init`]; nothing is recorded
/// before start.
static ENABLED: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// Thread-local reentrancy guard. Each thread has its own value, so it
    /// needs no protection against races.
    static IN_TRACKER: Cell<bool> = const { Cell::new(false) };
}

/// RAII guard: while alive, marks the current thread as "inside the tracker" so
/// the tracker's own allocations bypass tracking and go straight to the system
/// (otherwise they recurse through `GlobalAlloc`). [`Pause::enter`] returns
/// `None` if the thread is already inside, so nested entries don't clear the
/// guard prematurely.
struct Pause;

impl Pause {
    #[inline]
    fn enter() -> Option<Pause> {
        IN_TRACKER.with(|g| {
            if g.get() {
                None
            } else {
                g.set(true);
                Some(Pause)
            }
        })
    }
}

impl Drop for Pause {
    #[inline]
    fn drop(&mut self) {
        IN_TRACKER.with(|g| g.set(false));
    }
}

/// Allocator that tracks live allocations and their stacks.
///
/// `STACK_SIZE` is the desired backtrace depth (capped at `MAX_STACK = 32`).
/// Install it as `#[global_allocator]`; tracking is enabled via [`Self::init`].
pub struct MemProfiler<const STACK_SIZE: usize>;

/// Profiler with a stack depth of 10 frames (the default).
pub type MemProfilerDefault = MemProfiler<10>;

impl<const STACK_SIZE: usize> MemProfiler<STACK_SIZE> {
    /// Create a profiler. `const`, suitable for initializing a static.
    pub const fn new() -> Self {
        assert!(STACK_SIZE > 0);
        MemProfiler
    }

    /// Enable tracking. Before this call all allocations pass through unrecorded.
    pub fn init(&self) {
        ENABLED.store(true, Ordering::SeqCst);
    }

    /// Stop tracking. The accumulated live-allocation map is kept.
    pub fn stop(&self) {
        ENABLED.store(false, Ordering::SeqCst);
    }

    fn record(&self, addr: usize, size: usize) {
        if !ENABLED.load(Ordering::Relaxed) {
            return;
        }
        let Some(_pause) = Pause::enter() else { return };

        let cap = if STACK_SIZE < MAX_STACK { STACK_SIZE } else { MAX_STACK };
        let mut stack = [0usize; MAX_STACK];
        let mut len = 0;
        backtrace::trace(|frame| {
            stack[len] = frame.ip() as usize;
            len += 1;
            len < cap
        });

        let order = ORDER.fetch_add(1, Ordering::Relaxed);
        let prev = lock_shard(shard_of(addr)).insert(addr, Record { size, order, len, stack });

        // Maintain running totals and peaks. A replaced key (rare) keeps the
        // block count and only adjusts bytes.
        if let Some(old) = prev {
            LIVE_BYTES.fetch_sub(old.size, Ordering::Relaxed);
        } else {
            let blocks = LIVE_BLOCKS.fetch_add(1, Ordering::Relaxed) + 1;
            PEAK_BLOCKS.fetch_max(blocks, Ordering::Relaxed);
        }
        let bytes = LIVE_BYTES.fetch_add(size, Ordering::Relaxed) + size;
        PEAK_BYTES.fetch_max(bytes, Ordering::Relaxed);
    }

    fn forget(&self, addr: usize) {
        if !ENABLED.load(Ordering::Relaxed) {
            return;
        }
        let Some(_pause) = Pause::enter() else { return };
        if let Some(old) = lock_shard(shard_of(addr)).remove(&addr) {
            LIVE_BYTES.fetch_sub(old.size, Ordering::Relaxed);
            LIVE_BLOCKS.fetch_sub(1, Ordering::Relaxed);
            DEALLOCS.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Snapshot of all live allocations. Each shard lock is held only for the
    /// duration of the copy, so the subsequent aggregation/symbolization holds
    /// no locks and doesn't block tracking on other threads.
    fn snapshot() -> Vec<Snap> {
        let _pause = Pause::enter();
        let mut out = Vec::new();
        // Shards are locked one at a time — the snapshot is not atomic across
        // shards, which is irrelevant for profiling.
        for shard in SHARDS.iter() {
            let map = lock_shard(shard);
            out.extend(map.iter().map(|(&addr, r)| Snap {
                addr,
                size: r.size,
                order: r.order,
                rec: *r,
            }));
        }
        out
    }

    /// Walk live allocations in creation order. The callback receives
    /// `(address, size, stack)` and returns `false` to stop the walk. It runs
    /// over a snapshot, so the callback may freely allocate and take locks.
    pub fn for_each_live<F>(&self, mut callback: F)
    where
        F: FnMut(usize, usize, &[usize]) -> bool,
    {
        let mut snap = Self::snapshot();
        snap.sort_by_key(|s| s.order);
        for s in &snap {
            if !callback(s.addr, s.size, s.stack()) {
                break;
            }
        }
    }

    /// Total size of live allocations, in bytes. O(1) — read from a counter.
    pub fn live_bytes(&self) -> usize {
        LIVE_BYTES.load(Ordering::Relaxed)
    }

    /// Number of live blocks. O(1) — read from a counter.
    pub fn live_blocks(&self) -> usize {
        LIVE_BLOCKS.load(Ordering::Relaxed)
    }

    /// Peak live bytes seen since start (or last [`Self::reset`]).
    pub fn peak_bytes(&self) -> usize {
        PEAK_BYTES.load(Ordering::Relaxed)
    }

    /// Peak number of live blocks seen since start (or last [`Self::reset`]).
    pub fn peak_blocks(&self) -> usize {
        PEAK_BLOCKS.load(Ordering::Relaxed)
    }

    /// Total allocations recorded since start (or last [`Self::reset`]).
    pub fn total_allocations(&self) -> usize {
        ORDER.load(Ordering::Relaxed)
    }

    /// Total deallocations recorded since start (or last [`Self::reset`]).
    pub fn total_deallocations(&self) -> usize {
        DEALLOCS.load(Ordering::Relaxed)
    }

    /// Clear the live-allocation map and reset all statistics (live, peak,
    /// totals). Useful to profile a specific phase after warm-up.
    pub fn reset(&self) {
        let _pause = Pause::enter();
        for shard in SHARDS.iter() {
            lock_shard(shard).clear();
        }
        for c in [
            &ORDER,
            &DEALLOCS,
            &LIVE_BYTES,
            &LIVE_BLOCKS,
            &PEAK_BYTES,
            &PEAK_BLOCKS,
        ] {
            c.store(0, Ordering::Relaxed);
        }
    }

    /// Resolve the symbol name for an instruction address (stack frame).
    /// Returns the first (innermost) symbol, cleaned of crate disambiguators
    /// and the monomorphization hash; `None` if no symbol was found.
    /// Symbolization is excluded from tracking, so this is safe to call even on
    /// a hot path.
    pub fn get_symbol_name(&self, addr: usize) -> Option<String> {
        self.frame_names(addr).into_iter().next()
    }

    /// All symbol names for one frame (a single address may expand into several
    /// inlined functions), ordered innermost to outermost. Each name is cleaned
    /// by [`clean_name`].
    fn frame_names(&self, addr: usize) -> Vec<String> {
        let _pause = Pause::enter();
        let mut names = Vec::new();
        backtrace::resolve(addr as *mut _, |sym| {
            if let Some(n) = sym.name() {
                names.push(clean_name(&n.to_string()));
            }
        });
        names
    }
}

impl<const STACK_SIZE: usize> Default for MemProfiler<STACK_SIZE> {
    fn default() -> Self {
        Self::new()
    }
}

/// Whether a frame belongs to allocator/runtime machinery rather than
/// application code. Such frames are hidden in the report so the first line of
/// a group is the function that actually holds the memory. The decision is made
/// by the name's root crate (accounting for wrappers like `<&dyn core::..>` and
/// `<impl ..>`).
fn is_runtime_frame(name: &str) -> bool {
    // Strip leading type wrappers to reach the root identifier.
    let mut s = name.trim_start_matches(['<', '&', '*', '(', ' ']);
    for kw in ["dyn ", "mut ", "const ", "impl "] {
        s = s.strip_prefix(kw).unwrap_or(s);
    }
    let root: String = s
        .chars()
        .take_while(|c| c.is_alphanumeric() || *c == '_')
        .collect();
    matches!(
        root.as_str(),
        "ram_profiler" | "backtrace" | "alloc" | "core" | "std"
            // C entry points at the very bottom of the stack
            | "main" | "_start" | "__libc_start_main"
    ) || root.starts_with("__rust")
}

/// Strips the trailing `::h<hex>` (monomorphization hash) from a demangled name.
fn strip_hash(name: &str) -> &str {
    if let Some(idx) = name.rfind("::h") {
        let tail = &name[idx + 3..];
        if !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_hexdigit()) {
            return &name[..idx];
        }
    }
    name
}

/// Cleans a demangled name: removes crate disambiguators (`[0-9a-f]+` in square
/// brackets, e.g. `core[18c8..]::`) and the trailing `::h<hex>` hash.
fn clean_name(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(open) = rest.find('[') {
        let after = &rest[open + 1..];
        if let Some(close) = after.find(']') {
            let inner = &after[..close];
            if !inner.is_empty() && inner.bytes().all(|b| b.is_ascii_hexdigit()) {
                out.push_str(&rest[..open]); // keep text before '[', drop the brackets
                rest = &after[close + 1..];
                continue;
            }
        }
        // '[' is not a disambiguator (e.g. a type like `[u8; 4]`) — keep it.
        out.push_str(&rest[..open + 1]);
        rest = &rest[open + 1..];
    }
    out.push_str(rest);
    strip_hash(&out).to_string()
}

/// Report: total size, block count, and the top-10 allocation groups by total
/// size, aggregated by stack. Each group shows the application stack —
/// allocator and runtime frames are filtered out.
impl<const STACK_SIZE: usize> fmt::Display for MemProfiler<STACK_SIZE> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Guard for the whole report so its own allocations (the snapshot,
        // HashMap, strings) aren't recorded. Shard locks live only inside
        // snapshot() and are already released here.
        let _pause = Pause::enter();

        let snap = Self::snapshot();

        // Aggregate by stack: (total size, block count).
        let mut by_stack: HashMap<&[usize], (usize, usize)> = HashMap::new();
        for s in &snap {
            let e = by_stack.entry(s.stack()).or_insert((0, 0));
            e.0 += s.size;
            e.1 += 1;
        }

        let mut groups: Vec<_> = by_stack.into_iter().collect();
        groups.sort_by_key(|(_, (size, _))| *size);

        let total: usize = snap.iter().map(|s| s.size).sum();
        writeln!(f, "=== live: {} bytes in {} blocks ===", total, snap.len())?;
        writeln!(
            f,
            "peak: {} bytes / {} blocks | allocs: {}, deallocs: {}",
            PEAK_BYTES.load(Ordering::Relaxed),
            PEAK_BLOCKS.load(Ordering::Relaxed),
            ORDER.load(Ordering::Relaxed),
            DEALLOCS.load(Ordering::Relaxed),
        )?;
        for (stack, (size, count)) in groups.iter().rev().take(10) {
            writeln!(f, "{size} bytes in {count} allocs:")?;

            let mut shown = 0;
            for &ip in stack.iter() {
                // One frame = several inlined names; take the first application
                // one. If every name is runtime, skip the frame.
                let names = self.frame_names(ip);
                if let Some(app) = names.iter().find(|n| !is_runtime_frame(n)) {
                    writeln!(f, "    {app}")?;
                    shown += 1;
                    if shown == 10 {
                        break;
                    }
                }
            }
            // Whole stack is runtime (no application frame found) — show the
            // innermost frame as-is so the line isn't left empty.
            if shown == 0 {
                if let Some(&ip) = stack.first() {
                    let name = self.get_symbol_name(ip).unwrap_or_else(|| format!("{ip:#x}"));
                    writeln!(f, "    {name}")?;
                }
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

unsafe impl<const STACK_SIZE: usize> GlobalAlloc for MemProfiler<STACK_SIZE> {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            self.record(ptr as usize, layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        self.forget(ptr as usize);
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new = unsafe { System.realloc(ptr, layout, new_size) };
        if !new.is_null() {
            self.forget(ptr as usize);
            self.record(new as usize, new_size);
        }
        new
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Tracking state (the map and all counters) is global, so tests that mutate
    // it must not run concurrently. Serialize them through this guard.
    static TEST_GUARD: Mutex<()> = Mutex::new(());
    fn guard() -> MutexGuard<'static, ()> {
        TEST_GUARD.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn record_then_forget() {
        let _g = guard();
        let t = MemProfiler::<8>::new();
        t.init();
        t.reset();

        t.record(0xdead_beef, 128);
        assert!(shard_of(0xdead_beef).lock().unwrap().contains_key(&0xdead_beef));
        assert!(t.live_bytes() >= 128);

        t.forget(0xdead_beef);
        assert!(!shard_of(0xdead_beef).lock().unwrap().contains_key(&0xdead_beef));
    }

    #[test]
    fn counters_peak_and_reset() {
        let _g = guard();
        let t = MemProfiler::<8>::new();
        t.init();
        t.reset();

        t.record(0x1000, 100);
        t.record(0x2000, 200); // пик: 300 байт / 2 блока
        t.forget(0x1000); // живо: 200 байт / 1 блок

        assert_eq!(t.live_bytes(), 200);
        assert_eq!(t.live_blocks(), 1);
        assert_eq!(t.peak_bytes(), 300);
        assert_eq!(t.peak_blocks(), 2);
        assert_eq!(t.total_allocations(), 2);
        assert_eq!(t.total_deallocations(), 1);

        t.reset();
        assert_eq!(t.live_bytes(), 0);
        assert_eq!(t.peak_bytes(), 0);
        assert_eq!(t.total_allocations(), 0);
    }

    #[test]
    fn shards_spread_aligned_addrs() {
        // Typical 16-aligned addresses must not all land in one shard.
        let used: std::collections::HashSet<usize> = (0..4096)
            .map(|i| {
                let addr: usize = 0x5500_0000 + i * 16;
                (addr.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize & (SHARD_COUNT - 1)
            })
            .collect();
        assert_eq!(used.len(), SHARD_COUNT, "hash should use every shard");
    }
}
