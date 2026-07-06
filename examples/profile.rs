//! Showcase: profile which parts of the code hold memory.
//!
//! Several functions "serialize" fields of a `User` struct into different
//! string representations. Some results are stored in a long-lived cache (and
//! stay in memory), others are temporary and freed right away. The profiler
//! report groups live allocations by stack and shows which function holds the
//! bulk of the memory, while the freed ones don't appear.
//!
//! Run: `cargo run --example profile`

use ram_profiler::MemProfiler;

// Deeper than the default 10 frames — so our own functions clearly show up in
// the stack, not just the internals of `format!`/`String`.
#[global_allocator]
static ALLOC: MemProfiler<20> = MemProfiler::new();

struct User {
    id: u64,
    name: String,
    roles: Vec<String>,
}

/// Serialize the name — a single short string.
fn serialize_name(u: &User) -> String {
    format!("name={}", u.name)
}

/// Serialize the roles — one intermediate string per role, then a join.
fn serialize_roles(u: &User) -> String {
    let parts: Vec<String> = u.roles.iter().map(|r| format!("role:{r}")).collect();
    parts.join(",")
}

/// The "heaviest" path: build a larger JSON-like buffer.
fn serialize_to_json(u: &User) -> String {
    let mut buf = String::with_capacity(256);
    buf.push('{');
    buf.push_str(&format!("\"id\":{},", u.id));
    buf.push_str(&format!("\"{}\",", serialize_name(u)));
    buf.push_str(&format!("\"roles\":[{}]", serialize_roles(u)));
    buf.push('}');
    buf
}

/// Build users — their fields (`name`, `roles`) live as long as the `Vec` does.
fn make_users(n: usize) -> Vec<User> {
    (0..n)
        .map(|i| User {
            id: i as u64,
            name: format!("user_{i}"),
            roles: vec![String::from("reader"), format!("writer_{i}")],
        })
        .collect()
}

fn main() {
    ALLOC.init();

    let users = make_users(100);

    // Long-lived cache: each user's JSON stays in memory → allocations with the
    // `serialize_to_json` site will show up in the report.
    let mut cache: Vec<String> = Vec::with_capacity(users.len());
    for u in &users {
        cache.push(serialize_to_json(u));
    }

    // Temporary work: compute lengths and drop the strings right away → these
    // allocations are freed and must NOT appear in the report.
    let mut transient = 0usize;
    for u in &users {
        transient += serialize_name(u).len() + serialize_roles(u).len();
    }
    println!("transient string bytes: {transient} (already freed)");

    println!(
        "live: {} bytes in {} blocks; peak: {} bytes / {} blocks",
        ALLOC.live_bytes(),
        ALLOC.live_blocks(),
        ALLOC.peak_bytes(),
        ALLOC.peak_blocks(),
    );
    println!(
        "allocations: {}, deallocations: {}",
        ALLOC.total_allocations(),
        ALLOC.total_deallocations(),
    );
    println!();
    print!("{ALLOC}");

    // Keep the data alive until after the report.
    drop(cache);
    drop(users);

    // `reset` clears tracking state (not the memory itself) — handy to start a
    // fresh measurement for a later phase.
    ALLOC.reset();
    println!("after reset → live: {} bytes", ALLOC.live_bytes());
}
