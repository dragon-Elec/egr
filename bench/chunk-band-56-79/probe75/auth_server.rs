// OAuth device flow: the client proves ownership of an account, then
// redeems a short-lived grant for long-lived credentials.
pub async fn exchange_grant(grant: &str) -> Result<Credentials> {
    let resp = http.post(TOKEN_ENDPOINT)
        .form(&[("grant_type", "authorization_code"), ("code", grant)])
        .send().await?;
    let body: TokenResponse = resp.json().await?;
    Ok(Credentials { access: body.access_token, refresh: body.refresh_token })
}

pub async fn refresh(c: &Credentials) -> Result<Credentials> {
    let resp = http.post(TOKEN_ENDPOINT)
        .form(&[("grant_type", "refresh_token"), ("refresh_token", &c.refresh)])
        .send().await?;
    Ok(resp.json().await?)
}
