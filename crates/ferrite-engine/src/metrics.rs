use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

use ferrite_kv::KvCacheStats;

const LATENCY_BUCKETS_SECS: &[f64] = &[
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
];

struct Histogram {
    buckets: Vec<AtomicU64>,
    count: AtomicU64,
    sum_micros: AtomicU64,
}

impl Histogram {
    fn new() -> Self {
        let buckets = (0..LATENCY_BUCKETS_SECS.len())
            .map(|_| AtomicU64::new(0))
            .collect();
        Self {
            buckets,
            count: AtomicU64::new(0),
            sum_micros: AtomicU64::new(0),
        }
    }

    fn observe_secs(&self, secs: f64) {
        let micros = (secs * 1_000_000.0).max(0.0) as u64;
        self.count.fetch_add(1, Ordering::Relaxed);
        self.sum_micros.fetch_add(micros, Ordering::Relaxed);
        for (i, &bound) in LATENCY_BUCKETS_SECS.iter().enumerate() {
            if secs <= bound {
                self.buckets[i].fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn render(&self, out: &mut String, name: &str, help: &str) {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} histogram");
        for (i, &bound) in LATENCY_BUCKETS_SECS.iter().enumerate() {
            let v = self.buckets[i].load(Ordering::Relaxed);
            let _ = writeln!(out, "{name}_bucket{{le=\"{bound}\"}} {v}");
        }
        let count = self.count.load(Ordering::Relaxed);
        let sum = self.sum_micros.load(Ordering::Relaxed) as f64 / 1_000_000.0;
        let _ = writeln!(out, "{name}_bucket{{le=\"+Inf\"}} {count}");
        let _ = writeln!(out, "{name}_sum {sum:.6}");
        let _ = writeln!(out, "{name}_count {count}");
    }
}

/// Lock-free Prometheus metrics registry for `ferrite-llm`.
pub struct MetricsRegistry {
    pub requests_total: AtomicU64,
    pub requests_running: AtomicU64,
    pub requests_waiting: AtomicU64,
    pub requests_preempted_total: AtomicU64,
    pub requests_cancelled_total: AtomicU64,
    pub kv_blocks_total: AtomicU64,
    pub kv_blocks_used: AtomicU64,
    pub kv_blocks_cached: AtomicU64,
    pub kv_utilization_bps: AtomicU64,
    pub prefix_cache_hits_total: AtomicU64,
    pub prefix_cache_misses_total: AtomicU64,
    pub tokens_prefilled_total: AtomicU64,
    pub tokens_generated_total: AtomicU64,
    pub speculative_proposed_tokens_total: AtomicU64,
    pub speculative_accepted_tokens_total: AtomicU64,
    ttft: Histogram,
    tpot: Histogram,
}

impl Default for MetricsRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl MetricsRegistry {
    pub fn new() -> Self {
        Self {
            requests_total: AtomicU64::new(0),
            requests_running: AtomicU64::new(0),
            requests_waiting: AtomicU64::new(0),
            requests_preempted_total: AtomicU64::new(0),
            requests_cancelled_total: AtomicU64::new(0),
            kv_blocks_total: AtomicU64::new(0),
            kv_blocks_used: AtomicU64::new(0),
            kv_blocks_cached: AtomicU64::new(0),
            kv_utilization_bps: AtomicU64::new(0),
            prefix_cache_hits_total: AtomicU64::new(0),
            prefix_cache_misses_total: AtomicU64::new(0),
            tokens_prefilled_total: AtomicU64::new(0),
            tokens_generated_total: AtomicU64::new(0),
            speculative_proposed_tokens_total: AtomicU64::new(0),
            speculative_accepted_tokens_total: AtomicU64::new(0),
            ttft: Histogram::new(),
            tpot: Histogram::new(),
        }
    }

    pub fn update_kv_stats(&self, stats: &KvCacheStats, running: usize, waiting: usize) {
        self.requests_running
            .store(running as u64, Ordering::Relaxed);
        self.requests_waiting
            .store(waiting as u64, Ordering::Relaxed);
        self.kv_blocks_total
            .store(stats.total_blocks as u64, Ordering::Relaxed);
        self.kv_blocks_used
            .store(stats.used_blocks as u64, Ordering::Relaxed);
        self.kv_blocks_cached
            .store(stats.cached_evictable_blocks as u64, Ordering::Relaxed);
        self.kv_utilization_bps.store(
            (stats.utilization_ratio * 10_000.0).round() as u64,
            Ordering::Relaxed,
        );
        self.prefix_cache_hits_total
            .store(stats.prefix_hits, Ordering::Relaxed);
        self.prefix_cache_misses_total
            .store(stats.prefix_misses, Ordering::Relaxed);
    }

    pub fn observe_ttft(&self, secs: f64) {
        self.ttft.observe_secs(secs);
    }

    pub fn observe_tpot(&self, secs: f64) {
        self.tpot.observe_secs(secs);
    }

    /// Render all metrics in Prometheus `0.0.4` text exposition format.
    pub fn render_prometheus(&self) -> String {
        let mut out = String::with_capacity(2048);
        counter(
            &mut out,
            "ferrite_requests_total",
            "Total inference requests submitted",
            self.requests_total.load(Ordering::Relaxed),
        );
        gauge(
            &mut out,
            "ferrite_requests_running",
            "Currently running requests",
            self.requests_running.load(Ordering::Relaxed) as f64,
        );
        gauge(
            &mut out,
            "ferrite_requests_waiting",
            "Requests waiting in queue",
            self.requests_waiting.load(Ordering::Relaxed) as f64,
        );
        counter(
            &mut out,
            "ferrite_requests_preempted_total",
            "Requests preempted due to KV-cache pressure",
            self.requests_preempted_total.load(Ordering::Relaxed),
        );
        counter(
            &mut out,
            "ferrite_requests_cancelled_total",
            "Requests cancelled before completion",
            self.requests_cancelled_total.load(Ordering::Relaxed),
        );
        gauge(
            &mut out,
            "ferrite_kv_cache_blocks_total",
            "Total physical KV-cache blocks",
            self.kv_blocks_total.load(Ordering::Relaxed) as f64,
        );
        gauge(
            &mut out,
            "ferrite_kv_cache_blocks_used",
            "Active physical KV-cache blocks",
            self.kv_blocks_used.load(Ordering::Relaxed) as f64,
        );
        gauge(
            &mut out,
            "ferrite_kv_cache_blocks_cached",
            "Evictable prefix-cached KV blocks",
            self.kv_blocks_cached.load(Ordering::Relaxed) as f64,
        );
        gauge(
            &mut out,
            "ferrite_kv_cache_utilization_ratio",
            "Active token slot utilization ratio of used KV blocks",
            self.kv_utilization_bps.load(Ordering::Relaxed) as f64 / 10_000.0,
        );
        counter(
            &mut out,
            "ferrite_prefix_cache_hits_total",
            "Automatic prefix cache block hits",
            self.prefix_cache_hits_total.load(Ordering::Relaxed),
        );
        counter(
            &mut out,
            "ferrite_prefix_cache_misses_total",
            "Automatic prefix cache block misses",
            self.prefix_cache_misses_total.load(Ordering::Relaxed),
        );
        counter(
            &mut out,
            "ferrite_tokens_prefilled_total",
            "Total prompt tokens processed (excluding prefix cache hits)",
            self.tokens_prefilled_total.load(Ordering::Relaxed),
        );
        counter(
            &mut out,
            "ferrite_tokens_generated_total",
            "Total output tokens generated",
            self.tokens_generated_total.load(Ordering::Relaxed),
        );
        counter(
            &mut out,
            "ferrite_speculative_proposed_tokens_total",
            "Draft tokens proposed by speculative decoding",
            self.speculative_proposed_tokens_total
                .load(Ordering::Relaxed),
        );
        counter(
            &mut out,
            "ferrite_speculative_accepted_tokens_total",
            "Draft tokens accepted by target verification",
            self.speculative_accepted_tokens_total
                .load(Ordering::Relaxed),
        );
        self.ttft.render(
            &mut out,
            "ferrite_ttft_seconds",
            "Time to first token in seconds",
        );
        self.tpot.render(
            &mut out,
            "ferrite_tpot_seconds",
            "Time per output token in seconds",
        );
        out
    }
}

fn counter(out: &mut String, name: &str, help: &str, val: u64) {
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} counter");
    let _ = writeln!(out, "{name} {val}");
}

fn gauge(out: &mut String, name: &str, help: &str, val: f64) {
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} gauge");
    let _ = writeln!(out, "{name} {val}");
}
