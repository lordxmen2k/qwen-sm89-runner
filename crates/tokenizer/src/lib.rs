mod bpe;
mod error;

pub use bpe::bytes_to_unicode as bytes_to_unicode_table;
pub use error::TokenizerError;

use std::collections::HashMap;

use fancy_regex::Regex;
use gguf::{Metadata, Value};

use crate::bpe::bpe;

const PRETOKENIZER: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

enum Piece<'a> {
    Text(&'a str),
    Special(u32),
}

pub struct Tokenizer {
    tokens: Vec<String>,
    token_to_id: HashMap<String, u32>,
    merges: HashMap<(String, String), u32>,
    special: Vec<(String, u32)>,
    bos: Option<u32>,
    eos: Option<u32>,
    pretokenizer: Regex,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
}

impl Tokenizer {
    pub fn new(
        tokens: Vec<String>,
        merges: Vec<String>,
        token_types: Vec<i32>,
        bos: Option<u32>,
        eos: Option<u32>,
    ) -> Result<Tokenizer, TokenizerError> {
        let byte_encoder = bytes_to_unicode_table();
        let mut byte_decoder = HashMap::new();
        for (b, c) in byte_encoder.iter().enumerate() {
            byte_decoder.insert(*c, b as u8);
        }

        let mut token_to_id = HashMap::new();
        for (i, t) in tokens.iter().enumerate() {
            token_to_id.insert(t.clone(), i as u32);
        }

        let mut merge_ranks = HashMap::new();
        for (rank, m) in merges.iter().enumerate() {
            let (a, b) = m.split_once(' ').ok_or_else(|| TokenizerError::BadMerge(m.clone()))?;
            merge_ranks.insert((a.to_owned(), b.to_owned()), rank as u32);
        }

        let mut special = Vec::new();
        for (i, t) in tokens.iter().enumerate() {
            let ty = token_types.get(i).copied().unwrap_or(1);
            if ty == 3 || ty == 4 {
                special.push((t.clone(), i as u32));
            }
        }
        special.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let pretokenizer =
            Regex::new(PRETOKENIZER).map_err(|e| TokenizerError::Regex(e.to_string()))?;

        Ok(Tokenizer {
            tokens,
            token_to_id,
            merges: merge_ranks,
            special,
            bos,
            eos,
            pretokenizer,
            byte_encoder,
            byte_decoder,
        })
    }

    pub fn from_metadata(md: &Metadata) -> Result<Tokenizer, TokenizerError> {
        let tokens = strings(md, "tokenizer.ggml.tokens")?;
        let merges = strings(md, "tokenizer.ggml.merges")?;
        let token_types = md
            .array("tokenizer.ggml.token_type")
            .map_err(|_| TokenizerError::Metadata("tokenizer.ggml.token_type".into()))?
            .iter()
            .map(|v| match v {
                Value::I32(x) => Ok(*x),
                _ => Err(TokenizerError::Metadata("tokenizer.ggml.token_type".into())),
            })
            .collect::<Result<Vec<i32>, TokenizerError>>()?;
        let bos = md.u32("tokenizer.ggml.bos_token_id").ok();
        let eos = md.u32("tokenizer.ggml.eos_token_id").ok();
        Tokenizer::new(tokens, merges, token_types, bos, eos)
    }

    pub fn bos(&self) -> Option<u32> {
        self.bos
    }

    pub fn eos(&self) -> Option<u32> {
        self.eos
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let mut ids = Vec::new();
        for piece in self.split_specials(text) {
            match piece {
                Piece::Special(id) => ids.push(id),
                Piece::Text(t) => {
                    for m in self.pretokenizer.find_iter(t) {
                        let m = m.map_err(|e| TokenizerError::Regex(e.to_string()))?;
                        let symbols: Vec<String> = m
                            .as_str()
                            .as_bytes()
                            .iter()
                            .map(|b| self.byte_encoder[*b as usize].to_string())
                            .collect();
                        for sym in bpe(symbols, &self.merges) {
                            let id = *self
                                .token_to_id
                                .get(&sym)
                                .ok_or_else(|| TokenizerError::UnknownToken(sym.clone()))?;
                            ids.push(id);
                        }
                    }
                }
            }
        }
        Ok(ids)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        let mut bytes = Vec::new();
        for id in ids {
            let tok = self.tokens.get(*id as usize).ok_or(TokenizerError::UnknownId(*id))?;
            for ch in tok.chars() {
                let b = *self
                    .byte_decoder
                    .get(&ch)
                    .ok_or_else(|| TokenizerError::UnknownToken(ch.to_string()))?;
                bytes.push(b);
            }
        }
        String::from_utf8(bytes).map_err(|_| TokenizerError::InvalidUtf8)
    }

    /// The chat template of the runner, applied to the messages.
    ///
    /// The template is the one of [`render_chatml`]: this method is the
    /// tokenizer's way of reaching it, and there is only one template.
    pub fn render_chatml(&self, messages: &[(String, String)]) -> String {
        render_chatml(messages)
    }

    fn split_specials<'a>(&self, text: &'a str) -> Vec<Piece<'a>> {
        let mut out = Vec::new();
        let mut cursor = 0usize;
        while cursor < text.len() {
            let rest = &text[cursor..];
            let mut hit: Option<(usize, usize, u32)> = None;
            for (s, id) in &self.special {
                if let Some(at) = rest.find(s.as_str()) {
                    let better = match hit {
                        None => true,
                        Some((h_at, h_len, _)) => at < h_at || (at == h_at && s.len() > h_len),
                    };
                    if better {
                        hit = Some((at, s.len(), *id));
                    }
                }
            }
            match hit {
                Some((at, len, id)) => {
                    if at > 0 {
                        out.push(Piece::Text(&rest[..at]));
                    }
                    out.push(Piece::Special(id));
                    cursor += at + len;
                }
                None => {
                    out.push(Piece::Text(rest));
                    break;
                }
            }
        }
        out
    }
}

/// The chat template of the runner.
///
/// The template is the one the model was trained with: every message is
/// wrapped in `<|im_start|>role ... <|im_end|>` and the prompt ends with the
/// assistant turn the model continues. The template does not depend on the
/// vocabulary of a model, so it is a function of its own and the tokenizer
/// reaches it through [`Tokenizer::render_chatml`].
///
/// There is one template in the workspace. The runner, the endpoint of the
/// product and the window of the product all build their prompt with it.
pub fn render_chatml(messages: &[(String, String)]) -> String {
    let mut out = String::new();
    for (role, content) in messages {
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        out.push_str(content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

fn strings(md: &Metadata, key: &str) -> Result<Vec<String>, TokenizerError> {
    md.array(key)
        .map_err(|_| TokenizerError::Metadata(key.to_owned()))?
        .iter()
        .map(|v| match v {
            Value::String(s) => Ok(s.clone()),
            _ => Err(TokenizerError::Metadata(key.to_owned())),
        })
        .collect()
}
