pub fn handle(req: Value) -> Value {
    match req["method"].as_str() {
        Some("ping") => json!({"result": "pong"}),
        Some("sum") => {
            let xs: Vec<f64> = serde_json::from_value(req["params"].clone()).unwrap_or_default();
            json!({"result": xs.iter().sum::<f64>()})
        }
        _ => json!({"error": "unknown"}),
    }
}
