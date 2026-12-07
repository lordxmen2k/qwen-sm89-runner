//! A JSON reader and writer, written in tree.
//!
//! The approved dependency list has no JSON crate — the same reasoning that
//! produced the in-tree SHA-256 — so this module is the JSON support of the
//! runner. It is deliberately small: it reads what the Hugging Face API and
//! the settings file need, and it writes compact and pretty output.
//!
//! Two rules matter most. Object keys keep their order, so a settings file
//! does not churn between runs. And the nesting is bounded, so a hostile
//! document cannot overflow the stack.

use std::fmt;

/// How deep a document may nest before the parser refuses it.
const MAX_DEPTH: usize = 64;

/// A JSON value.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    /// The members of an object, in the order they were written.
    Object(Vec<(String, JsonValue)>),
}

/// Why a document could not be read.
#[derive(Debug, Clone, PartialEq)]
pub struct JsonError {
    /// What went wrong, in plain words.
    pub message: String,
    /// The byte offset in the input where it was noticed.
    pub offset: usize,
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at byte {}", self.message, self.offset)
    }
}

impl std::error::Error for JsonError {}

/// Read one JSON document.
///
/// The whole input must be one value: anything after it is an error.
pub fn parse(text: &str) -> Result<JsonValue, JsonError> {
    let mut parser = Parser {
        text,
        bytes: text.as_bytes(),
        pos: 0,
    };
    parser.skip_whitespace();
    let value = parser.parse_value(0)?;
    parser.skip_whitespace();
    if parser.pos != parser.bytes.len() {
        return Err(parser.error("there is more text after the value"));
    }
    Ok(value)
}

impl JsonValue {
    /// Read one JSON document.
    pub fn parse(text: &str) -> Result<JsonValue, JsonError> {
        parse(text)
    }

    /// The member of an object, by name.
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(members) => members
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value),
            _ => None,
        }
    }

    /// The value, if it is a string.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::String(text) => Some(text),
            _ => None,
        }
    }

    /// The value, if it is a number.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Number(value) => Some(*value),
            _ => None,
        }
    }

    /// The value, if it is an array.
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(items) => Some(items),
            _ => None,
        }
    }

    /// The value, if it is a boolean.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(value) => Some(*value),
            _ => None,
        }
    }

    /// The value as one compact line.
    pub fn write(&self) -> String {
        let mut out = String::new();
        self.write_into(&mut out, 0, 0);
        out
    }

    /// The value with two-space indentation and one member per line.
    pub fn write_pretty(&self) -> String {
        let mut out = String::new();
        self.write_into(&mut out, 2, 0);
        out
    }

    /// Write the value into `out`.
    ///
    /// `indent` is the number of spaces of one level, or zero for the compact
    /// form.
    fn write_into(&self, out: &mut String, indent: usize, depth: usize) {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(true) => out.push_str("true"),
            JsonValue::Bool(false) => out.push_str("false"),
            JsonValue::Number(value) => write_number(out, *value),
            JsonValue::String(text) => write_string(out, text),
            JsonValue::Array(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    write_newline_indent(out, indent, depth + 1);
                    item.write_into(out, indent, depth + 1);
                }
                write_newline_indent(out, indent, depth);
                out.push(']');
            }
            JsonValue::Object(members) => {
                if members.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push('{');
                for (index, (name, value)) in members.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    write_newline_indent(out, indent, depth + 1);
                    write_string(out, name);
                    out.push(':');
                    if indent > 0 {
                        out.push(' ');
                    }
                    value.write_into(out, indent, depth + 1);
                }
                write_newline_indent(out, indent, depth);
                out.push('}');
            }
        }
    }
}

/// A number.
///
/// JSON has no infinity and no NaN, so a value that is not finite is written
/// as `null` rather than as something a JSON parser would reject.
fn write_number(out: &mut String, value: f64) {
    if !value.is_finite() {
        out.push_str("null");
        return;
    }
    out.push_str(&format!("{value}"));
}

/// A string, with the escapes JSON defines.
fn write_string(out: &mut String, text: &str) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// A newline and the indentation of the level, if the output is indented.
fn write_newline_indent(out: &mut String, indent: usize, depth: usize) {
    if indent == 0 {
        return;
    }
    out.push('\n');
    for _ in 0..(indent * depth) {
        out.push(' ');
    }
}

/// The recursive descent parser.
struct Parser<'a> {
    text: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn error(&self, message: &str) -> JsonError {
        JsonError {
            message: message.to_string(),
            offset: self.pos,
        }
    }

    fn skip_whitespace(&mut self) {
        while let Some(byte) = self.bytes.get(self.pos) {
            match byte {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        if depth > MAX_DEPTH {
            return Err(self.error("the document nests too deeply"));
        }
        self.skip_whitespace();
        let byte = match self.bytes.get(self.pos) {
            Some(byte) => *byte,
            None => return Err(self.error("a value is expected")),
        };
        match byte {
            b'n' => self.parse_literal("null", JsonValue::Null),
            b't' => self.parse_literal("true", JsonValue::Bool(true)),
            b'f' => self.parse_literal("false", JsonValue::Bool(false)),
            b'"' => Ok(JsonValue::String(self.parse_string()?)),
            b'[' => self.parse_array(depth),
            b'{' => self.parse_object(depth),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(self.error("a value is expected")),
        }
    }

    fn parse_literal(&mut self, word: &str, value: JsonValue) -> Result<JsonValue, JsonError> {
        let end = self.pos + word.len();
        let slice = self.bytes.get(self.pos..end);
        if slice == Some(word.as_bytes()) {
            self.pos = end;
            return Ok(value);
        }
        Err(self.error(&format!("{word} is expected")))
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        let start = self.pos;
        self.pos += 1; // the opening quote
        let mut out = String::new();
        loop {
            let byte = match self.bytes.get(self.pos) {
                Some(byte) => *byte,
                None => {
                    self.pos = start;
                    return Err(self.error("the string is not terminated"));
                }
            };
            match byte {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    self.parse_escape(&mut out)?;
                }
                byte if byte < 0x20 => {
                    return Err(self.error("a control character must be escaped"));
                }
                _ => {
                    let rest = match self.text.get(self.pos..) {
                        Some(rest) => rest,
                        None => return Err(self.error("the string is not terminated")),
                    };
                    let ch = match rest.chars().next() {
                        Some(ch) => ch,
                        None => return Err(self.error("the string is not terminated")),
                    };
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
    }

    /// The escape that follows a backslash.
    fn parse_escape(&mut self, out: &mut String) -> Result<(), JsonError> {
        let byte = match self.bytes.get(self.pos) {
            Some(byte) => *byte,
            None => return Err(self.error("the string is not terminated")),
        };
        self.pos += 1;
        match byte {
            b'"' => out.push('"'),
            b'\\' => out.push('\\'),
            b'/' => out.push('/'),
            b'b' => out.push('\u{08}'),
            b'f' => out.push('\u{0c}'),
            b'n' => out.push('\n'),
            b'r' => out.push('\r'),
            b't' => out.push('\t'),
            b'u' => {
                let code = self.parse_hex4()?;
                if (0xD800..0xDC00).contains(&code) {
                    // A high surrogate must be followed by a low surrogate.
                    if self.bytes.get(self.pos) != Some(&b'\\')
                        || self.bytes.get(self.pos + 1) != Some(&b'u')
                    {
                        return Err(self.error("a high surrogate has no low surrogate"));
                    }
                    self.pos += 2;
                    let low = self.parse_hex4()?;
                    if !(0xDC00..0xE000).contains(&low) {
                        return Err(self.error("a high surrogate has no low surrogate"));
                    }
                    let combined = 0x1_0000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                    match char::from_u32(combined) {
                        Some(ch) => out.push(ch),
                        None => return Err(self.error("the escape is not a character")),
                    }
                } else if (0xDC00..0xE000).contains(&code) {
                    return Err(self.error("a lone surrogate is not a character"));
                } else {
                    match char::from_u32(code) {
                        Some(ch) => out.push(ch),
                        None => return Err(self.error("the escape is not a character")),
                    }
                }
            }
            _ => return Err(self.error("the escape is not known")),
        }
        Ok(())
    }

    /// The four hexadecimal digits of a `\u` escape.
    fn parse_hex4(&mut self) -> Result<u32, JsonError> {
        let mut value = 0u32;
        for _ in 0..4 {
            let byte = match self.bytes.get(self.pos) {
                Some(byte) => *byte,
                None => return Err(self.error("the escape needs four digits")),
            };
            let digit = match byte {
                b'0'..=b'9' => u32::from(byte - b'0'),
                b'a'..=b'f' => u32::from(byte - b'a') + 10,
                b'A'..=b'F' => u32::from(byte - b'A') + 10,
                _ => return Err(self.error("the escape needs four hexadecimal digits")),
            };
            value = value * 16 + digit;
            self.pos += 1;
        }
        Ok(value)
    }

    fn parse_number(&mut self) -> Result<JsonValue, JsonError> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        match self.bytes.get(self.pos) {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    self.pos = start;
                    return Err(self.error("a number must not have a leading zero"));
                }
            }
            Some(b'1'..=b'9') => {
                while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => {
                self.pos = start;
                return Err(self.error("a number needs an integer part"));
            }
        }
        if self.bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos = start;
                return Err(self.error("a number needs digits after the point"));
            }
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e') | Some(b'E')) {
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+') | Some(b'-')) {
                self.pos += 1;
            }
            if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos = start;
                return Err(self.error("a number needs digits in the exponent"));
            }
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let text = match self.text.get(start..self.pos) {
            Some(text) => text,
            None => return Err(self.error("the number is not readable")),
        };
        match text.parse::<f64>() {
            Ok(value) => Ok(JsonValue::Number(value)),
            Err(_) => Err(self.error("the number is not representable")),
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        self.pos += 1; // the opening bracket
        let mut items: Vec<JsonValue> = Vec::new();
        self.skip_whitespace();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            let value = self.parse_value(depth + 1)?;
            items.push(value);
            self.skip_whitespace();
            match self.bytes.get(self.pos) {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(self.error("an array needs a ',' or a ']'")),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        self.pos += 1; // the opening brace
        let mut members: Vec<(String, JsonValue)> = Vec::new();
        self.skip_whitespace();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(members));
        }
        loop {
            self.skip_whitespace();
            if self.bytes.get(self.pos) != Some(&b'"') {
                return Err(self.error("an object key must be a string"));
            }
            let key = self.parse_string()?;
            if members.iter().any(|(name, _)| *name == key) {
                return Err(self.error("the object has a duplicate key"));
            }
            self.skip_whitespace();
            if self.bytes.get(self.pos) != Some(&b':') {
                return Err(self.error("an object key needs a ':'"));
            }
            self.pos += 1;
            let value = self.parse_value(depth + 1)?;
            members.push((key, value));
            self.skip_whitespace();
            match self.bytes.get(self.pos) {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(members));
                }
                _ => return Err(self.error("an object needs a ',' or a '}'")),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_scalar_values() {
        assert_eq!(parse("null").unwrap(), JsonValue::Null);
        assert_eq!(parse("true").unwrap(), JsonValue::Bool(true));
        assert_eq!(parse("false").unwrap(), JsonValue::Bool(false));
        assert_eq!(parse("0").unwrap(), JsonValue::Number(0.0));
        assert_eq!(parse("-12").unwrap(), JsonValue::Number(-12.0));
        assert_eq!(parse("3.5").unwrap(), JsonValue::Number(3.5));
        assert_eq!(parse("-1.25e2").unwrap(), JsonValue::Number(-125.0));
        assert_eq!(
            parse("\"text\"").unwrap(),
            JsonValue::String("text".to_string())
        );
        assert_eq!(parse("\"\"").unwrap(), JsonValue::String(String::new()));
    }

    #[test]
    fn parses_escapes_and_unicode() {
        let v = parse("\"a\\nb\\u00e9\"").unwrap();
        assert_eq!(v.as_str(), Some("a\nbé"));
    }

    #[test]
    fn parses_nested_structures() {
        let v = parse(r#"{"siblings":[{"rfilename":"a.gguf"},{"rfilename":"b.gguf"}]}"#).unwrap();
        let siblings = v.get("siblings").and_then(|x| x.as_array()).unwrap();
        assert_eq!(siblings.len(), 2);
        assert_eq!(siblings[0].get("rfilename").and_then(|x| x.as_str()), Some("a.gguf"));
    }

    #[test]
    fn refuses_malformed_input() {
        for bad in ["", "{", "{\"a\"}", "[1,]", "{\"a\":}", "tru", "\"unterminated", "01", "{'a':1}"] {
            assert!(parse(bad).is_err(), "must refuse {bad:?}");
        }
    }

    #[test]
    fn writes_and_reads_back() {
        let value = JsonValue::Object(vec![
            ("name".to_string(), JsonValue::String("a.gguf".to_string())),
            ("size".to_string(), JsonValue::Number(1024.0)),
            ("ready".to_string(), JsonValue::Bool(true)),
            (
                "tags".to_string(),
                JsonValue::Array(vec![JsonValue::String("x".to_string())]),
            ),
        ]);
        let text = value.write();
        assert_eq!(parse(&text).unwrap(), value);
        let pretty = value.write_pretty();
        assert_eq!(parse(&pretty).unwrap(), value);
        assert!(pretty.contains('\n'), "the pretty form has one member per line");
    }

    #[test]
    fn keeps_the_order_of_the_keys() {
        let text = r#"{"b":1,"a":2}"#;
        let value = parse(text).unwrap();
        match &value {
            JsonValue::Object(members) => {
                assert_eq!(members[0].0, "b");
                assert_eq!(members[1].0, "a");
            }
            other => panic!("expected an object, got {other:?}"),
        }
        assert_eq!(value.write(), text);
    }

    #[test]
    fn refuses_a_duplicate_key() {
        assert!(parse(r#"{"a":1,"a":2}"#).is_err());
    }

    #[test]
    fn refuses_a_lone_surrogate() {
        assert!(parse("\"\\ud800\"").is_err());
        assert!(parse("\"\\udc00\"").is_err());
        assert!(parse("\"\\ud83d\\ude00\"").is_ok());
    }

    #[test]
    fn refuses_a_document_that_nests_too_deeply() {
        let deep = format!("{}1{}", "[".repeat(200), "]".repeat(200));
        let err = parse(&deep).unwrap_err();
        assert!(err.message.contains("too deeply"), "unexpected: {err}");
    }

    #[test]
    fn the_error_carries_the_offset() {
        let err = parse(r#"{"a":}"#).unwrap_err();
        assert_eq!(err.offset, 5);
    }

    #[test]
    fn escapes_the_same_characters_the_parser_accepts() {
        let value = JsonValue::String("a\"b\\c\nd\te\u{1}".to_string());
        let text = value.write();
        assert_eq!(parse(&text).unwrap(), value);
    }
}
