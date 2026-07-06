# ram_profiler

A memory profiler in **pure Rust**: a global allocator that captures a
backtrace on every allocation and keeps a map of `address -> {size, order,
stack}`. Freed blocks are removed, so at any moment the map holds exactly the
live allocations, and the report groups them by stack — showing **which
container or code path holds the bulk of the memory**. Leak hunting is just a
special case of the same view.

Conceptually based on
[`leak-detect-allocator`](https://github.com/lynnux/leak-detect-allocator), but
rewritten without C++: there is no native code, no `build.rs`, and no `cc`
dependency.

## How it works

Tracking itself allocates (the growing map, backtrace buffers), which without a
guard would recurse into `GlobalAlloc` forever. The original solved this by
moving storage into C++ (`std::map` goes to `malloc`, bypassing the Rust
allocator).

Here, instead, a **thread-local reentrancy guard** is used: on entering the
tracking code the thread sets a flag, and any nested allocation on the same
thread passes straight to the system without being recorded. The guard is
per-thread, so it is reentrancy protection rather than a lock, and it never
turns into a deadlock. The shared map is protected by sharded `Mutex`es —
those guard against races between threads.

## Usage

```rust
use ram_profiler::MemProfilerDefault;

#[global_allocator]
static ALLOC: MemProfilerDefault = MemProfilerDefault::new();

fn main() {
    ALLOC.init(); // allocations before init are not tracked

    // ... program work ...

    // Quick summary:
    println!("live: {} bytes in {} blocks", ALLOC.live_bytes(), ALLOC.live_blocks());

    // Full report: top-10 groups by size, aggregated by stack, with resolved
    // symbol names (allocator/runtime frames filtered out):
    print!("{ALLOC}");
}
```

A custom stack depth instead of the default 10 frames:

```rust
#[global_allocator]
static ALLOC: ram_profiler::MemProfiler<20> = ram_profiler::MemProfiler::new();
```

Manually walk live allocations (in creation order):

```rust
ALLOC.for_each_live(|address, size, stack| {
    eprintln!("{size} bytes @ {address:#x}");
    for &ip in stack {
        if let Some(name) = ALLOC.get_symbol_name(ip) {
            eprintln!("    {name}");
        }
    }
    true // return false to stop the walk
});
```

Run the demo example:

```sh
cargo run --example profile
```

It prints a report like this — note how `serialize_to_json` (the cache) clearly
dominates, while the transient strings never appear:

```
=== live: 42424 bytes in 503 blocks ===
peak: 42424 bytes / 507 blocks | allocs: 2703, deallocs: 2200
25600 bytes in 100 allocs:
    profile::serialize_to_json
    profile::main

4800 bytes in 100 allocs:
    profile::make_users::{{closure}}
    profile::make_users
    profile::main
...
```

## API

| Method | Purpose |
|---|---|
| `MemProfiler::<N>::new()` / `Default` | create the profiler (`const`, for a static) |
| `init()` | enable tracking |
| `stop()` | disable tracking (the map is kept) |
| `reset()` | clear the map and all stats (e.g. to profile a later phase) |
| `for_each_live(cb)` | walk live allocations: `cb(address, size, stack) -> bool` |
| `get_symbol_name(ip) -> Option<String>` | resolve a symbol name for an address |
| `live_bytes()` / `live_blocks()` | total size / number of live blocks (O(1)) |
| `peak_bytes()` / `peak_blocks()` | high-water marks since start/last `reset` |
| `total_allocations()` / `total_deallocations()` | recorded alloc/dealloc counts |
| `Display` (`{}`) | text report: stats line + top-10 groups by size |

## Implementation notes

- **Pure Rust** — no C++, `build.rs`, or `cc`; cross-platform out of the box.
- **Sharded map** (`64` independent `Mutex`es) instead of a single lock — less
  contention under multithreading.
- **Inline stack storage** (`[usize; 32]` per record) — one fewer heap
  allocation per tracked allocation than a `Vec` would need.
- **Poison recovery** — a thread panicking under a lock doesn't drop that shard
  from tracking forever.
- **Snapshot under lock** — the report and `for_each_live` copy the map while
  holding the lock, then symbolize without it.
- **Incremental counters** — live/peak bytes and blocks are maintained on each
  alloc/dealloc (atomic `fetch_max` for peaks), so `live_bytes()` and friends
  are O(1) reads rather than map scans.
- **Readable stacks** — reports filter out allocator/runtime frames and strip
  crate disambiguators and monomorphization hashes, so the application function
  is the first line of each group.

## Not included (by design)

- **Sampling / size threshold.** A backtrace is captured on *every* allocation,
  which is noticeable overhead. For hot workloads it would make sense to track
  only blocks `>= N` bytes, or 1 in K allocations.
- **Symbol cache.** The same address is resolved anew on every report; reports
  are a rare operation, so this isn't optimized.

## License

Derived from `leak-detect-allocator` (MIT).
