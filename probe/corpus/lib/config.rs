#[derive(Deserialize)]
pub struct Settings {
    pub port: u16,
    pub workers: usize,
    #[serde(default)]
    pub debug: bool,
}
pub fn load(path: &Path) -> Result<Settings> {
    Ok(toml::from_str(&std::fs::read_to_string(path)?)?)
}
