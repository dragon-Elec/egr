const MAGIC: &[u8] = b"EGR2";
/// Flat int8 matrix: header, per-dim calibration scales, then an inline
/// row-id map so vector row order survives deletions. The map is the only
/// link between a matrix position and a SQLite row.
pub fn write(path: &Path, dim: u32, rows: &[Row]) -> Result<()> {
    let mut f = File::create(path)?;
    f.write_all(MAGIC)?;
    f.write_all(&dim.to_le_bytes())?;
    f.write_all(&(rows.len() as u32).to_le_bytes())?;
    for r in rows { f.write_all(&r.id.to_le_bytes())?; }
    Ok(())
}
