use std::collections::HashMap;

pub fn bytes_to_unicode() -> [char; 256] {
    let mut table = ['\u{FFFD}'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable =
            (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
        if printable {
            table[b as usize] = char::from_u32(b).unwrap_or('\u{FFFD}');
        } else {
            table[b as usize] = char::from_u32(256 + n).unwrap_or('\u{FFFD}');
            n += 1;
        }
    }
    table
}

pub(crate) fn bpe(symbols: Vec<String>, merges: &HashMap<(String, String), u32>) -> Vec<String> {
    let mut out = symbols;
    loop {
        let mut best: Option<(usize, u32)> = None;
        for i in 0..out.len().saturating_sub(1) {
            let key = (out[i].clone(), out[i + 1].clone());
            if let Some(&rank) = merges.get(&key) {
                if best.map_or(true, |(_, r)| rank < r) {
                    best = Some((i, rank));
                }
            }
        }
        let Some((i, _)) = best else { break };
        let merged = format!("{}{}", out[i], out[i + 1]);
        out.splice(i..i + 2, std::iter::once(merged));
    }
    out
}
