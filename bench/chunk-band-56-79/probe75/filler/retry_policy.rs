pub fn delay(attempt: u32) -> Duration {
    // Capped exponential: 100 ms, 200 ms, 400 ms ... up to 5 s. The cap exists so a
    // long outage does not turn every client into a sleeping process.
    Duration::from_millis(100u64.saturating_mul(1 << attempt.min(6)).min(5_000))
}
