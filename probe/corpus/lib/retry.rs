pub async fn with_backoff<F, T, E>(mut f: F) -> Result<T, E>
where F: FnMut() -> BoxFuture<'static, Result<T, E>> {
    let mut delay = Duration::from_millis(50);
    for attempt in 0..5 {
        match f().await { Ok(v) => return Ok(v), Err(e) if attempt == 4 => return Err(e), Err(_) => { tokio::time::sleep(delay).await; delay *= 2; } }
    }
    unreachable!()
}
