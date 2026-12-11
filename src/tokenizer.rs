#![allow(dead_code)]

use anyhow::{Context, Result};
use regex::Regex;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerKind {
    Unigram,
    SentencePiece, // GGUF llama / Nanbeige4.3-3B (▁ prefix + scores + <0xXX> byte fallback)
    ByteLevelBpe,  // HuggingFace tokenizer.json (Basil-1B) & GGUF gpt2 (Qwen2/Qwen3/Llama3)
}

#[derive(Debug, Clone)]
pub struct ChatTurn {
    pub role: String,    // "system", "user", "assistant"
    pub content: String,
}

#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
    emitted_any: bool,
}

impl StreamDecoder {
    pub fn push(&mut self, tok: &FreakyTokenizer, id: i32) -> String {
        let bytes = tok.decode_token_bytes(id, !self.emitted_any);
        if !bytes.is_empty() { self.emitted_any = true; }
        self.pending.extend(bytes);
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(_) => self.pending.len(),
            Err(e) => e.valid_up_to(),
        };
        let prefix = String::from_utf8(self.pending.drain(..valid).collect()).expect("valid UTF-8 prefix");
        prefix
    }

    pub fn flush(&mut self, _tok: &FreakyTokenizer) -> String {
        let tail = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        tail
    }
}

pub struct BuiltPrompt {
    pub tokens: Vec<i32>,
    pub stop_ids: Vec<i32>,
    pub prefilled_think: bool,
}

/// Token pieces of a chat format; see [`FreakyTokenizer::chat_pieces`].
pub struct ChatPieces {
    pub head: Vec<i32>,
    pub assistant_open: Vec<i32>,
    pub assistant_close: Vec<i32>,
    pub prefilled_think: bool,
    pub stop_ids: Vec<i32>,
}

enum ChatStyle {
    ChatMl { start: i32, end: i32 },
    Llama3 { header_start: i32, header_end: i32, eot: i32 },
    Generic,
}

pub struct FreakyTokenizer {
    pub kind: TokenizerKind,
    pub id_to_token: Vec<String>,
    pub token_to_id: HashMap<String, i32>,
    pub scores: Vec<f32>,
    unk_id: Option<i32>,
    byte_fallback: bool,
    max_token_len: usize,
    pub merge_ranks: HashMap<(String, String), usize>,
    pub special_tokens: Vec<(String, i32)>,
    pub bos_id: i32,
    pub eos_id: i32,
    pub pad_id: i32,
    pub add_bos: bool,
    pub add_space_prefix: bool,
    pub chat_template: String,

    // GPT-2 ByteLevel tables
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    split_re: Regex,
}

fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::new();
    for b in b'!'..=b'~' { bs.push(b); }
    for b in 0xA1u8..=0xACu8 { bs.push(b); }
    for b in 0xAEu8..=0xFFu8 { bs.push(b); }

    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u16..=255u16 {
        let b8 = b as u8;
        if !bs.contains(&b8) {
            bs.push(b8);
            cs.push(256 + n);
            n += 1;
        }
    }

    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).unwrap();
        b2c[b as usize] = ch;
        c2b.insert(ch, b);
    }
    (b2c, c2b)
}

#[derive(Deserialize)]
struct GgufTokJson {
    model: String,
    bos_token_id: i32,
    eos_token_id: i32,
    pad_token_id: i32,
    add_bos_token: bool,
    add_space_prefix: bool,
    chat_template: String,
    tokens: Vec<String>,
    scores: Vec<f32>,
    token_types: Vec<i32>,
    merges: Vec<String>,
}

#[derive(Deserialize)]
struct HfTokJson {
    model: HfTokModel,
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
    #[serde(default)]
    decoder: serde_json::Value,
    #[serde(default)]
    pre_tokenizer: serde_json::Value,
}

#[derive(Deserialize)]
struct HfTokModel {
    #[serde(rename = "type", default)]
    model_type: String,
    #[serde(default)]
    unk_id: Option<i32>,
    #[serde(default)]
    byte_fallback: bool,
    vocab: serde_json::Value,
    #[serde(default)]
    merges: Vec<serde_json::Value>,
}

#[derive(Deserialize)]
struct HfAddedToken {
    id: i32,
    content: String,
    #[serde(default)]
    special: bool,
}

impl FreakyTokenizer {
    fn pretok_regex() -> Regex {
        // Unicode-aware GPT-4 / Qwen / Basil pre-tokenizer pattern (without lookahead; handled cleanly)
        Regex::new(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+"
        ).unwrap()
    }

    pub fn from_gguf_json(json_str: &str) -> Result<Self> {
        let parsed: GgufTokJson = serde_json::from_str(json_str).context("Failed to parse GGUF tokenizer JSON")?;
        let kind = if parsed.model == "t5" || parsed.model == "unigram" {
            TokenizerKind::Unigram
        } else if parsed.model == "gpt2" || !parsed.merges.is_empty() {
            TokenizerKind::ByteLevelBpe
        } else {
            TokenizerKind::SentencePiece
        };

        let mut token_to_id = HashMap::with_capacity(parsed.tokens.len());
        let mut special_tokens = Vec::new();
        for (idx, tok) in parsed.tokens.iter().enumerate() {
            let id = idx as i32;
            token_to_id.insert(tok.clone(), id);
            let ttype = parsed.token_types.get(idx).copied().unwrap_or(1);
            // Control (3) or UserDefined (4) special markers like <|im_start|>, <|im_end|>, <think>, </think>
            if ttype == 3 || ttype == 4 || (tok.starts_with("<|") && tok.ends_with("|>")) || tok == "<think>" || tok == "</think>" {
                if tok.len() >= 3 {
                    special_tokens.push((tok.clone(), id));
                }
            }
        }
        // Longest special token first for greedy matching
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merge_ranks = HashMap::with_capacity(parsed.merges.len());
        for (rank, m) in parsed.merges.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                merge_ranks.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        Ok(Self {
            kind,
            token_to_id,
            max_token_len: parsed.tokens.iter().map(String::len).max().unwrap_or(0),
            unk_id: parsed.tokens.iter().position(|t| t == "<unk>").map(|i| i as i32),
            byte_fallback: parsed.tokens.iter().any(|t| t == "<0x00>"),
            id_to_token: parsed.tokens,
            scores: parsed.scores,
            merge_ranks,
            special_tokens,
            bos_id: parsed.bos_token_id,
            eos_id: parsed.eos_token_id,
            pad_id: parsed.pad_token_id,
            add_bos: parsed.add_bos_token,
            add_space_prefix: parsed.add_space_prefix,
            chat_template: parsed.chat_template,
            byte_to_char,
            char_to_byte,
            split_re: Self::pretok_regex(),
        })
    }

    pub fn from_hf_tokenizer_json(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path).with_context(|| format!("Failed to read {}", path.display()))?;
        let parsed: HfTokJson = serde_json::from_str(&raw).context("Failed to parse HuggingFace tokenizer.json")?;

        fn has_byte_level_decoder(value: &serde_json::Value) -> bool {
            let kind = value.get("type").and_then(|v| v.as_str()).unwrap_or("");
            match kind {
                "ByteLevel" => true,
                "Sequence" => value.get("decoders").and_then(|v| v.as_array())
                    .is_some_and(|items| items.iter().any(has_byte_level_decoder)),
                _ => false,
            }
        }
        fn has_sp_decoder(value: &serde_json::Value) -> bool {
            let kind = value.get("type").and_then(|v| v.as_str()).unwrap_or("");
            match kind {
                "Metaspace" | "ByteFallback" => true,
                "Replace" => value.pointer("/pattern/String").and_then(|v| v.as_str()) == Some("▁")
                    && value.get("content").and_then(|v| v.as_str()) == Some(" "),
                "Sequence" => value.get("decoders").and_then(|v| v.as_array())
                    .is_some_and(|items| items.iter().any(has_sp_decoder)),
                _ => false,
            }
        }
        let kind = if parsed.model.model_type == "Unigram" {
            TokenizerKind::Unigram
        } else if !has_byte_level_decoder(&parsed.decoder)
            && (has_sp_decoder(&parsed.decoder) || parsed.pre_tokenizer.to_string().contains("Metaspace"))
        {
            TokenizerKind::SentencePiece
        } else {
            TokenizerKind::ByteLevelBpe
        };
        let (vocab, scores): (HashMap<String, i32>, Vec<f32>) = match &parsed.model.vocab {
            serde_json::Value::Object(map) => {
                let mut vocab = HashMap::new();
                for (token, id) in map {
                    let id = id.as_i64().and_then(|n| i32::try_from(n).ok()).ok_or_else(|| anyhow::anyhow!("Invalid tokenizer ID"))?;
                    vocab.insert(token.clone(), id);
                }
                (vocab, Vec::new())
            }
            serde_json::Value::Array(items) => {
                let mut vocab = HashMap::new();
                let mut scores = Vec::new();
                for (id, item) in items.iter().enumerate() {
                    let pair = item.as_array().filter(|p| p.len() == 2).ok_or_else(|| anyhow::anyhow!("Invalid Unigram vocabulary entry"))?;
                    let token = pair[0].as_str().ok_or_else(|| anyhow::anyhow!("Invalid Unigram token"))?;
                    let score = pair[1].as_f64().ok_or_else(|| anyhow::anyhow!("Invalid Unigram score"))?;
                    vocab.insert(token.to_string(), i32::try_from(id)?);
                    scores.push(score as f32);
                }
                (vocab, scores)
            }
            _ => anyhow::bail!("Unsupported tokenizer vocabulary"),
        };
        let max_id_i32 = vocab
            .values()
            .copied()
            .chain(parsed.added_tokens.iter().map(|t| t.id))
            .filter(|&id| id >= 0)
            .max()
            .unwrap_or(0);
        if max_id_i32 > 2_000_000 {
            anyhow::bail!("Tokenizer vocabulary ID out of safe bounds: {max_id_i32}");
        }
        let max_id = max_id_i32 as usize;
        let mut id_to_token = vec![String::new(); max_id + 1];
        let mut token_to_id = HashMap::with_capacity(max_id + 1);

        for (tok, id) in vocab {
            if id >= 0 && (id as usize) < id_to_token.len() {
                id_to_token[id as usize] = tok.clone();
                token_to_id.insert(tok, id);
            }
        }

        let mut special_tokens = Vec::new();
        for at in &parsed.added_tokens {
            if at.id >= 0 && (at.id as usize) < id_to_token.len() {
                id_to_token[at.id as usize] = at.content.clone();
                token_to_id.insert(at.content.clone(), at.id);
                if at.special || at.content.starts_with("<|") || at.content == "<think>" || at.content == "</think>" {
                    special_tokens.push((at.content.clone(), at.id));
                }
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merge_ranks = HashMap::with_capacity(parsed.model.merges.len());
        for (rank, val) in parsed.model.merges.iter().enumerate() {
            match val {
                serde_json::Value::String(s) => {
                    if let Some((a, b)) = s.split_once(' ') {
                        merge_ranks.insert((a.to_string(), b.to_string()), rank);
                    }
                }
                serde_json::Value::Array(arr) if arr.len() == 2 => {
                    if let (Some(a), Some(b)) = (arr[0].as_str(), arr[1].as_str()) {
                        merge_ranks.insert((a.to_string(), b.to_string()), rank);
                    }
                }
                _ => {}
            }
        }

        let bos_id = token_to_id.get("<|im_start|>").copied().unwrap_or(2);
        let eos_id = token_to_id.get("<|im_end|>").copied().unwrap_or(3);
        let pad_id = token_to_id.get("<|pad|>").copied().unwrap_or(1);

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        Ok(Self {
            kind,
            max_token_len: id_to_token.iter().map(String::len).max().unwrap_or(0),
            unk_id: parsed.model.unk_id.or_else(|| token_to_id.get("<unk>").copied()),
            byte_fallback: parsed.model.byte_fallback,
            id_to_token,
            token_to_id,
            scores,
            merge_ranks,
            special_tokens,
            bos_id,
            eos_id,
            pad_id,
            add_bos: false,
            add_space_prefix: false,
            chat_template: String::new(),
            byte_to_char,
            char_to_byte,
            split_re: Self::pretok_regex(),
        })
    }

    pub fn token_id(&self, s: &str) -> Option<i32> {
        self.token_to_id.get(s).copied()
    }

    /// Encode plain text (NEVER treating embedded `<|im_end|>` etc. as markup)
    pub fn encode_plain(&self, text: &str) -> Vec<i32> {
        if text.is_empty() {
            return Vec::new();
        }
        match self.kind {
            TokenizerKind::SentencePiece | TokenizerKind::Unigram => self.encode_sentencepiece(text, false),
            TokenizerKind::ByteLevelBpe => self.encode_byte_bpe(text),
        }
    }

    /// Encode text recognizing special/control tokens
    pub fn encode(&self, text: &str, add_special_bos: bool) -> Vec<i32> {
        let mut out = Vec::new();
        if add_special_bos && self.add_bos {
            out.push(self.bos_id);
        }
        let mut rest = text;
        let mut is_first_piece = true;
        while !rest.is_empty() {
            // Find earliest special token match
            let mut best: Option<(usize, usize, i32)> = None;
            for (st, id) in &self.special_tokens {
                if let Some(pos) = rest.find(st.as_str()) {
                    let take = match best {
                        None => true,
                        Some((bp, bl, _)) => pos < bp || (pos == bp && st.len() > bl),
                    };
                    if take {
                        best = Some((pos, st.len(), *id));
                    }
                }
            }
            if let Some((pos, len, sid)) = best {
                if pos > 0 {
                    let chunk = &rest[..pos];
                    let ids = match self.kind {
                        TokenizerKind::SentencePiece | TokenizerKind::Unigram => self.encode_sentencepiece(chunk, is_first_piece && self.add_space_prefix),
                        TokenizerKind::ByteLevelBpe => self.encode_byte_bpe(chunk),
                    };
                    out.extend(ids);
                }
                out.push(sid);
                rest = &rest[pos + len..];
                is_first_piece = false;
            } else {
                let ids = match self.kind {
                    TokenizerKind::SentencePiece | TokenizerKind::Unigram => self.encode_sentencepiece(rest, is_first_piece && self.add_space_prefix),
                    TokenizerKind::ByteLevelBpe => self.encode_byte_bpe(rest),
                };
                out.extend(ids);
                break;
            }
        }
        out
    }

    fn encode_sentencepiece(&self, text: &str, prepend_space: bool) -> Vec<i32> {
        // Replace spaces with U+2581 '▁'
        let mut norm = String::with_capacity(text.len() + 4);
        if prepend_space && !text.starts_with('\n') && !text.starts_with(' ') {
            norm.push('\u{2581}');
        }
        for ch in text.chars() {
            if ch == ' ' {
                norm.push('\u{2581}');
            } else {
                norm.push(ch);
            }
        }

        if self.kind == TokenizerKind::Unigram {
            return self.encode_unigram(&norm);
        }

        // Start with UTF-8 character symbols (falling back to <0xXX> bytes if unseen)
        let mut syms: Vec<String> = Vec::with_capacity(norm.len());
        for ch in norm.chars() {
            let s = ch.to_string();
            if self.token_to_id.contains_key(&s) {
                syms.push(s);
            } else {
                let mut buf = [0u8; 4];
                for &b in ch.encode_utf8(&mut buf).as_bytes() {
                    syms.push(format!("<0x{:02X}>", b));
                }
            }
        }

        // Greedy SentencePiece BPE merge using highest score
        loop {
            if syms.len() < 2 {
                break;
            }
            let mut best_score = f32::NEG_INFINITY;
            let mut best_idx: Option<usize> = None;
            let mut best_merged = String::new();

            for i in 0..syms.len() - 1 {
                let mut cand = String::with_capacity(syms[i].len() + syms[i + 1].len());
                cand.push_str(&syms[i]);
                cand.push_str(&syms[i + 1]);
                if let Some(&tid) = self.token_to_id.get(&cand) {
                    let sc = self.scores.get(tid as usize).copied().unwrap_or(-(tid as f32));
                    if sc > best_score {
                        best_score = sc;
                        best_idx = Some(i);
                        best_merged = cand;
                    }
                }
            }

            if let Some(i) = best_idx {
                syms[i] = best_merged;
                syms.remove(i + 1);
            } else {
                break;
            }
        }

        let mut ids = Vec::with_capacity(syms.len());
        for s in syms {
            if let Some(&id) = self.token_to_id.get(&s) {
                ids.push(id);
            } else {
                for &b in s.as_bytes() {
                    let hex = format!("<0x{:02X}>", b);
                    if let Some(&bid) = self.token_to_id.get(&hex) {
                        ids.push(bid);
                    }
                }
            }
        }
        ids
    }

    fn encode_unigram(&self, text: &str) -> Vec<i32> {
        let n = text.len();
        let mut best = vec![f64::NEG_INFINITY; n + 1];
        let mut prev: Vec<Option<(usize, Vec<i32>)>> = vec![None; n + 1];
        best[0] = 0.0;
        let min_score = self.scores.iter().copied().filter(|s| s.is_finite())
            .fold(0.0_f32, f32::min) as f64 - 10.0;
        for (start, ch) in text.char_indices() {
            if !best[start].is_finite() { continue; }
            let char_end = start + ch.len_utf8();
            let mut has_single = false;
            for (offset, next) in text[start..].char_indices() {
                let end = start + offset + next.len_utf8();
                if end - start > self.max_token_len { break; }
                if let Some(&id) = self.token_to_id.get(&text[start..end]) {
                    if let Some(&score) = self.scores.get(id as usize) {
                        if end == char_end { has_single = true; }
                        let candidate = best[start] + score as f64;
                        if candidate > best[end] {
                            best[end] = candidate;
                            prev[end] = Some((start, vec![id]));
                        }
                    }
                }
            }
            if !has_single {
                let bytes = &text.as_bytes()[start..char_end];
                let fallback: Option<Vec<i32>> = if self.byte_fallback {
                    bytes.iter().map(|b| self.token_id(&format!("<0x{b:02X}>"))).collect()
                } else { None };
                let ids = fallback.or_else(|| self.unk_id.map(|id| vec![id]));
                if let Some(ids) = ids {
                    let candidate = best[start] + min_score;
                    if candidate > best[char_end] {
                        best[char_end] = candidate;
                        prev[char_end] = Some((start, ids));
                    }
                }
            }
        }
        let mut parts = Vec::new();
        let mut at = n;
        while at > 0 {
            let Some((start, ids)) = prev[at].take() else { return Vec::new(); };
            parts.push(ids);
            at = start;
        }
        parts.into_iter().rev().flatten().collect()
    }

    fn encode_byte_bpe(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        let mut remaining = text;
        while !remaining.is_empty() {
            let Some(m) = self.split_re.find(remaining) else { break };
            let mut end = m.end();
            // Emulate \s+(?!\S), unsupported by regex: leave the final
            // whitespace character to be attached to the following word.
            let matched = m.as_str();
            if matched.chars().all(char::is_whitespace) && end < remaining.len()
                && !matched.contains(['\r', '\n']) && matched.chars().count() > 1
            {
                end -= matched.chars().last().unwrap().len_utf8();
            }
            let piece = &remaining[m.start()..end];
            remaining = &remaining[end..];
            let mut syms: Vec<String> = piece
                .as_bytes()
                .iter()
                .map(|&b| self.byte_to_char[b as usize].to_string())
                .collect();

            loop {
                if syms.len() < 2 {
                    break;
                }
                let mut best_rank = usize::MAX;
                let mut best_idx = None;
                for i in 0..syms.len() - 1 {
                    if let Some(&r) = self.merge_ranks.get(&(syms[i].clone(), syms[i + 1].clone()))
                        && r < best_rank
                    {
                        best_rank = r;
                        best_idx = Some(i);
                    }
                }
                if let Some(i) = best_idx {
                    let next = syms.remove(i + 1);
                    syms[i].push_str(&next);
                } else {
                    break;
                }
            }

            for s in syms {
                if let Some(&id) = self.token_to_id.get(&s) {
                    out.push(id);
                }
            }
        }
        out
    }

    pub fn decode_token(&self, id: i32) -> String {
        if id < 0 || (id as usize) >= self.id_to_token.len() {
            return String::new();
        }
        let raw = &self.id_to_token[id as usize];
        // Special tokens decoded cleanly for downstream `<think>` parser
        if raw == "<think>" || raw == "</think>" {
            return raw.clone();
        }
        if (raw.starts_with("<|") && raw.ends_with("|>")) || raw == "<s>" || raw == "</s>" {
            return String::new();
        }

        match self.kind {
            TokenizerKind::SentencePiece | TokenizerKind::Unigram => {
                if raw.starts_with("<0x") && raw.ends_with('>') && raw.len() == 6 {
                    if let Ok(b) = u8::from_str_radix(&raw[3..5], 16) {
                        return String::from_utf8_lossy(&[b]).into_owned();
                    }
                }
                raw.replace('\u{2581}', " ")
            }
            TokenizerKind::ByteLevelBpe => {
                let mut bytes = Vec::with_capacity(raw.len());
                for ch in raw.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        bytes.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
                String::from_utf8_lossy(&bytes).into_owned()
            }
        }
    }

    fn decode_token_bytes(&self, id: i32, _is_first: bool) -> Vec<u8> {
        let Some(raw) = usize::try_from(id).ok().and_then(|i| self.id_to_token.get(i)) else { return Vec::new(); };
        if raw == "<think>" || raw == "</think>" { return raw.as_bytes().to_vec(); }
        if (raw.starts_with("<|") && raw.ends_with("|>")) || raw == "<s>" || raw == "</s>" { return Vec::new(); }
        match self.kind {
            TokenizerKind::SentencePiece | TokenizerKind::Unigram => {
                if raw.starts_with("<0x") && raw.ends_with('>') && raw.len() == 6 {
                    if let Ok(b) = u8::from_str_radix(&raw[3..5], 16) { return vec![b]; }
                }
                raw.replace('▁', " ").into_bytes()
            }
            TokenizerKind::ByteLevelBpe => {
                let mut bytes = Vec::with_capacity(raw.len());
                for ch in raw.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) { bytes.push(b); }
                    else { let mut buf = [0; 4]; bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes()); }
                }
                bytes
            }
        }
    }

    pub fn decode_bytes(&self, ids: &[i32]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids { bytes.extend(self.decode_token_bytes(id, bytes.is_empty())); }
        bytes
    }

    pub fn decode(&self, ids: &[i32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    fn chat_style(&self, is_basil: bool) -> ChatStyle {
        let im_start = self.token_id("<|im_start|>");
        let im_end = self.token_id("<|im_end|>");
        if is_basil {
            // Basil-1B formatting.py protocol uses ChatML with fixed fallback ids.
            return ChatStyle::ChatMl { start: im_start.unwrap_or(2), end: im_end.unwrap_or(3) };
        }
        if let (Some(start), Some(end)) = (im_start, im_end) {
            return ChatStyle::ChatMl { start, end };
        }
        if let (Some(header_start), Some(header_end), Some(eot)) = (
            self.token_id("<|start_header_id|>"),
            self.token_id("<|end_header_id|>"),
            self.token_id("<|eot_id|>"),
        ) {
            return ChatStyle::Llama3 { header_start, header_end, eot };
        }
        ChatStyle::Generic
    }

    /// Tokens of one complete, closed chat turn in the model's chat format.
    pub fn encode_turn(&self, turn: &ChatTurn, is_basil: bool) -> Vec<i32> {
        match self.chat_style(is_basil) {
            ChatStyle::ChatMl { start, end } => {
                let mut toks = vec![start];
                toks.extend(self.encode_plain(&format!("{}\n{}", turn.role, turn.content)));
                toks.push(end);
                toks.extend(self.encode_plain("\n"));
                toks
            }
            ChatStyle::Llama3 { header_start, header_end, eot } => {
                let mut toks = vec![header_start];
                toks.extend(self.encode_plain(&turn.role));
                toks.push(header_end);
                toks.extend(self.encode_plain(&format!("\n\n{}", turn.content)));
                toks.push(eot);
                toks
            }
            ChatStyle::Generic => self.encode_plain(&format!("{}: {}\n", turn.role, turn.content)),
        }
    }

    /// The fixed token pieces around the turns: what precedes the first turn, what opens the
    /// assistant's reply (including any `<think>` prefill) and what closes a reply that
    /// generation left open. A prompt is `head + turns + assistant_open`, so a conversation
    /// can be extended turn by turn without re-encoding what is already in the KV cache.
    pub fn chat_pieces(&self, is_basil: bool, enable_thinking: bool) -> ChatPieces {
        let mut stop_ids = Vec::new();
        for name in ["<|im_end|>", "<|eot_id|>", "<|endoftext|>"] {
            if let Some(id) = self.token_id(name) { stop_ids.push(id); }
        }
        let mut pieces = ChatPieces {
            head: Vec::new(),
            assistant_open: Vec::new(),
            assistant_close: Vec::new(),
            prefilled_think: false,
            stop_ids,
        };
        match self.chat_style(is_basil) {
            ChatStyle::ChatMl { start, end } => {
                pieces.assistant_open.push(start);
                pieces.assistant_open.extend(self.encode_plain("assistant\n"));
                pieces.assistant_close.push(end);
                pieces.assistant_close.extend(self.encode_plain("\n"));
                if !enable_thinking {
                    // no-think prefill: <think>\n\n</think>\n\n
                    pieces.assistant_open.extend(self.encode("<think>\n\n</think>\n\n", false));
                } else if !is_basil && self.template_prefills_think() {
                    pieces.assistant_open.extend(self.encode("<think>\n", false));
                    pieces.prefilled_think = true;
                }
            }
            ChatStyle::Llama3 { header_start, header_end, eot } => {
                pieces.head.push(self.bos_id);
                pieces.assistant_open.push(header_start);
                pieces.assistant_open.extend(self.encode_plain("assistant"));
                pieces.assistant_open.push(header_end);
                pieces.assistant_open.extend(self.encode_plain("\n\n"));
                pieces.assistant_close.push(eot);
            }
            ChatStyle::Generic => {
                pieces.head = self.encode("", true);
                pieces.assistant_open = self.encode_plain("assistant: ");
                pieces.assistant_close = self.encode_plain("\n");
            }
        }
        pieces
    }

    /// Whether the model's chat template opens the reply with `<think>\n` when thinking is on.
    fn template_prefills_think(&self) -> bool {
        let generation = self.chat_template.rsplit_once("if add_generation_prompt").map(|(_, section)| section).unwrap_or(&self.chat_template);
        let enabled_branch = if let Some((_, conditional)) = generation.split_once("enable_thinking is false") {
            conditional.split_once("else").map(|(_, branch)| branch).unwrap_or("")
        } else {
            generation
        };
        enabled_branch.contains("<think>\\n") || enabled_branch.contains("<think>\n")
    }

    /// Full prompt for a list of turns: `head + turns + assistant_open`.
    pub fn build_chat_prompt(
        &self,
        turns: &[ChatTurn],
        is_basil: bool,
        enable_thinking: bool,
    ) -> BuiltPrompt {
        let pieces = self.chat_pieces(is_basil, enable_thinking);
        let mut tokens = pieces.head;
        for t in turns {
            tokens.extend(self.encode_turn(t, is_basil));
        }
        tokens.extend(pieces.assistant_open);
        BuiltPrompt { tokens, stop_ids: pieces.stop_ids, prefilled_think: pieces.prefilled_think }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn byte_tokenizer(template: &str) -> FreakyTokenizer {
        let (b2c, _) = build_gpt2_byte_tables();
        let mut tokens: Vec<String> = b2c.iter().map(char::to_string).collect();
        tokens.extend(["<|im_start|>", "<|im_end|>", "<think>", "</think>"].iter().map(|s| s.to_string()));
        let json = serde_json::json!({"model":"gpt2", "bos_token_id":256, "eos_token_id":257, "pad_token_id":0,
            "add_bos_token":false, "add_space_prefix":false, "chat_template":template,
            "tokens":tokens, "scores":[], "token_types":[], "merges":[]});
        FreakyTokenizer::from_gguf_json(&json.to_string()).unwrap()
    }

    #[test]
    fn stream_decoder_waits_for_complete_utf8() {
        let tok = byte_tokenizer("");
        for sample in ["ğüşöçıİ", "你好世界", "🚀"] {
            let mut decoder = StreamDecoder::default();
            let mut output = String::new();
            for &byte in sample.as_bytes() {
                let delta = decoder.push(&tok, byte as i32);
                assert!(!delta.contains('\u{fffd}'));
                output.push_str(&delta);
            }
            output.push_str(&decoder.flush(&tok));
            assert_eq!(output, sample);
        }
        let mut decoder = StreamDecoder::default();
        assert_eq!(decoder.push(&tok, 0xf0), "");
        assert_eq!(decoder.flush(&tok), "�");
    }

    #[test]
    fn prompt_prefill_obeys_template_and_basil_protocol() {
        let tok = byte_tokenizer("{% if enable_thinking %}{{ '<think>\\n' }}{% endif %}");
        let on = tok.build_chat_prompt(&[], false, true);
        assert!(on.prefilled_think);
        assert!(tok.decode(&on.tokens).ends_with("assistant\n<think>\n"));
        let off = tok.build_chat_prompt(&[], false, false);
        assert!(!off.prefilled_think);
        assert!(tok.decode(&off.tokens).ends_with("assistant\n<think>\n\n</think>\n\n"));
        let no_prefill = byte_tokenizer("{% if add_generation_prompt %}{% if enable_thinking is false %}{{ '<think>\\n\\n</think>\\n\\n' }}{% else %}{{ '' }}{% endif %}{% endif %}");
        assert!(!no_prefill.build_chat_prompt(&[], false, true).prefilled_think);
        let on = tok.build_chat_prompt(&[], true, true);
        assert!(!on.prefilled_think);
        assert!(tok.decode(&on.tokens).ends_with("assistant\n"));
        let off = tok.build_chat_prompt(&[], true, false);
        assert!(!off.prefilled_think);
        assert!(tok.decode(&off.tokens).ends_with("assistant\n<think>\n\n</think>\n\n"));
    }

    #[test]
    fn hf_metaspace_and_unigram_vocab_are_detected() {
        let path = std::env::temp_dir().join(format!("freaky-tokenizer-{}.json", std::process::id()));
        std::fs::write(&path, r#"{"model":{"type":"Unigram","vocab":[["▁",0.0],["a",-1.0]]},"decoder":{"type":"Metaspace"}}"#).unwrap();
        let tokenizer = FreakyTokenizer::from_hf_tokenizer_json(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(tokenizer.kind, TokenizerKind::Unigram);
        assert_eq!(tokenizer.decode(&[0, 1]), " a");
    }
    fn hf_fixture(name: &str, json: serde_json::Value) -> FreakyTokenizer {
        let path = std::env::temp_dir().join(format!("freaky-{}-{}.json", name, std::process::id()));
        std::fs::write(&path, json.to_string()).unwrap();
        let tok = FreakyTokenizer::from_hf_tokenizer_json(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        tok
    }

    #[test]
    fn sequence_decoder_and_metaspace_pretokenizer_are_detected() {
        let model = serde_json::json!({"type":"BPE", "vocab":{"▁a":0, "<0xF0>":1}});
        let tok = hf_fixture("sequence", serde_json::json!({"model":model,
            "decoder":{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "},{"type":"ByteFallback"}]}}));
        assert_eq!(tok.kind, TokenizerKind::SentencePiece);
        assert_eq!(tok.decode(&[0]), " a");
        let tok = hf_fixture("pretok", serde_json::json!({"model":{"type":"BPE","vocab":{"▁a":0}},
            "pre_tokenizer":{"type":"Metaspace"}}));
        assert_eq!(tok.kind, TokenizerKind::SentencePiece);
    }

    #[test]
    fn unigram_chooses_highest_total_score_and_falls_back() {
        let tok = hf_fixture("viterbi", serde_json::json!({"model":{"type":"Unigram", "unk_id":0,
            "byte_fallback":true, "vocab":[["<unk>",-20.0],["a",-1.0],["bc",-1.0],
            ["ab",-0.1],["c",-10.0],["<0xF0>",-20.0],["<0x9F>",-20.0],
            ["<0x9A>",-20.0],["<0x80>",-20.0]]}}));
        assert_eq!(tok.kind, TokenizerKind::Unigram);
        assert_eq!(tok.encode_plain("abc"), vec![1, 2]);
        assert_eq!(tok.decode(&tok.encode_plain("🚀")), "🚀");
        assert_eq!(tok.encode_plain("z"), vec![0]);
    }

    #[test]
    fn sentencepiece_stream_preserves_spaces_and_split_bytes() {
        let tok = hf_fixture("stream", serde_json::json!({"model":{"type":"BPE",
            "vocab":{"▁hello":0,"▁world":1,"<0xF0>":2,"<0x9F>":3,"<0x9A>":4,"<0x80>":5}},
            "decoder":{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "},{"type":"ByteFallback"}]}}));
        let mut decoder = StreamDecoder::default();
        let mut text = String::new();
        for id in [0, 1, 2, 3, 4, 5] { text.push_str(&decoder.push(&tok, id)); }
        text.push_str(&decoder.flush(&tok));
        assert_eq!(text, " hello world🚀");
        assert_eq!(text, tok.decode(&[0, 1, 2, 3, 4, 5]));
        assert!(decoder.pending.is_empty());
    }

    #[test]
    fn byte_level_with_strip_stays_bpe() {
        let tok = hf_fixture(
            "bpe-strip",
            serde_json::json!({
                "model": {"type": "BPE", "vocab": {"Ġhi": 0, "a": 1, "Ġ": 2}},
                "decoder": {"type": "Sequence", "decoders": [{"type": "ByteLevel"}, {"type": "Strip", "content": " ", "start": 1, "stop": 0}]}
            }),
        );
        assert_eq!(tok.kind, TokenizerKind::ByteLevelBpe);
        assert_eq!(tok.decode(&[0]), " hi");
    }

}
