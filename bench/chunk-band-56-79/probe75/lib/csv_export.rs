pub fn to_csv(rows: &[Record], w: &mut impl Write) -> io::Result<()> {
    writeln!(w, "ts,value,label")?;
    for r in rows { writeln!(w, "{},{},{}", r.ts, r.value, r.label)?; }
    Ok(())
}
