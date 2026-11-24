# Endpoints

GET /v1/items?limit=50 returns a page of items with a cursor. The
cursor is opaque; do not construct one by hand. Rate limiting is 100
requests per minute per key, burst 20. Errors use problem+json.
