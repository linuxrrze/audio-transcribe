//! NumPy's `.npz`, as far as `exemplars.npz` needs it: one table of 32-bit floats and one
//! string.

use std::io::{Cursor, Read, Write};

use anyhow::{bail, ensure, Context, Result};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

const MAGIC: &[u8] = b"\x93NUMPY";

fn npy(descr: &str, shape: &str, data: &[u8]) -> Vec<u8> {
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    // The data starts at a multiple of 64
    let used = MAGIC.len() + 4 + header.len() + 1;
    header.push_str(&" ".repeat(used.next_multiple_of(64) - used));
    header.push('\n');
    [MAGIC, &[1, 0], &(header.len() as u16).to_le_bytes(), header.as_bytes(), data].concat()
}

/// Type, shape and data of an array.
fn parse(npy: &[u8]) -> Result<(&str, Vec<usize>, &[u8])> {
    let read = || {
        let rest = npy.strip_prefix(MAGIC)?;
        let (len, rest) = match rest {
            [1, _, a, b, rest @ ..] => (u16::from_le_bytes([*a, *b]) as usize, rest),
            [_, _, a, b, c, d, rest @ ..] => (u32::from_le_bytes([*a, *b, *c, *d]) as usize, rest),
            _ => return None,
        };
        let (header, data) = rest.split_at_checked(len)?;
        let header = std::str::from_utf8(header).ok()?;
        let descr = header.split_once("'descr':")?.1.split('\'').nth(1)?;
        let shape = header.split_once("'shape':")?.1.split_once('(')?.1.split_once(')')?.0;
        let shape = shape.split(',').map(str::trim).filter(|s| !s.is_empty()).map(|s| s.parse().ok()).collect::<Option<_>>()?;
        header.contains("'fortran_order': False").then_some((descr, shape, data))
    };
    read().context("unexpected NumPy data")
}

/// The rows must have the same length.
pub fn write(vectors: &[&[f32]], meta: &str) -> Result<Vec<u8>> {
    let columns = vectors.first().map_or(0, |v| v.len());
    ensure!(vectors.iter().all(|v| v.len() == columns), "vectors of different lengths");
    let floats: Vec<u8> = vectors.iter().flat_map(|v| v.iter()).flat_map(|f| f.to_le_bytes()).collect();
    let text: Vec<u8> = meta.chars().flat_map(|c| u32::from(c).to_le_bytes()).collect();
    let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    zip.start_file("vectors.npy", options)?;
    zip.write_all(&npy("<f4", &format!("({}, {columns})", vectors.len()), &floats))?;
    zip.start_file("meta.npy", options)?;
    zip.write_all(&npy(&format!("<U{}", text.len() / 4), "()", &text))?;
    Ok(zip.finish()?.into_inner())
}

pub fn read(data: &[u8]) -> Result<(Vec<Vec<f32>>, String)> {
    let mut zip = ZipArchive::new(Cursor::new(data))?;
    let mut entry = |name: &str| -> Result<Vec<u8>> {
        let mut out = Vec::new();
        zip.by_name(name)?.read_to_end(&mut out)?;
        Ok(out)
    };
    let (vectors, meta) = (entry("vectors.npy")?, entry("meta.npy")?);
    let (descr, shape, floats) = parse(&vectors)?;
    let &[rows, columns] = shape.as_slice() else { bail!("unexpected shape {shape:?}") };
    ensure!(descr == "<f4" && Some(floats.len()) == rows.checked_mul(columns).and_then(|n| n.checked_mul(4)), "unexpected NumPy data");
    let floats: Vec<f32> = floats.as_chunks().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let (descr, _, text) = parse(&meta)?;
    ensure!(descr.starts_with("<U"), "unexpected NumPy data");
    let text: Option<String> = text.as_chunks().0.iter().map(|b| char::from_u32(u32::from_le_bytes(*b))).collect();
    let text = text.context("unexpected NumPy data")?;
    let rows = if columns == 0 { Vec::new() } else { floats.chunks_exact(columns).map(<[f32]>::to_vec).collect() };
    Ok((rows, text.trim_end_matches('\0').to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_written_is_read_back() {
        let (a, b) = ([1.0, -2.5, 3.0], [0.0, 1e-9, f32::MAX]);
        let data = write(&[&a, &b], "{\"ä\": \"😀\"}").unwrap();
        assert_eq!(read(&data).unwrap(), (vec![a.to_vec(), b.to_vec()], "{\"ä\": \"😀\"}".to_string()));
        assert_eq!(read(&write(&[], "x").unwrap()).unwrap(), (vec![], "x".to_string()));
        assert!(read(b"nonsense").is_err());
    }
}
