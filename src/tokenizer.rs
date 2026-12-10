#![allow(dead_code)]

use anyhow::{Context, Result};
use regex::Regex;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerKind {
    SentencePiece, // GGUF llama / Nanbeige4.3-3B (▁ prefix + scores + <0xXX> byte fallback)
    ByteLevelBpe,  // HuggingFace tokenizer.json (Basil-1B) & GGUF gpt2 (Qwen2/Qwen3/Llama3)
}

#[derive(Debug, Clone)]
pub struct ChatTurn {
    pub role: String,    // "system", "user", "assistant"
    pub content: String,
}

pub struct FreakyTokenizer {
    pub kind: TokenizerKind,
    pub id_to_token: Vec<String>,
    pub token_to_id: HashMap<String, i32>,
    pub scores: Vec<f32>,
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
}

#[derive(Deserialize)]
struct HfTokModel {
    vocab: HashMap<String, i32>,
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
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+"
        ).unwrap()
    }

    pub fn from_gguf_json(json_str: &str) -> Result<Self> {
        let parsed: GgufTokJson = serde_json::from_str(json_str).context("Failed to parse GGUF tokenizer JSON")?;
        let kind = if parsed.model == "gpt2" || !parsed.merges.is_empty() {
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
            id_to_token: parsed.tokens,
            token_to_id,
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

        let max_id_i32 = parsed
            .model
            .vocab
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

        for (tok, id) in parsed.model.vocab {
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
            kind: TokenizerKind::ByteLevelBpe,
            id_to_token,
            token_to_id,
            scores: Vec::new(),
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
            TokenizerKind::SentencePiece => self.encode_sentencepiece(text, false),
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
                        TokenizerKind::SentencePiece => self.encode_sentencepiece(chunk, is_first_piece && self.add_space_prefix),
                        TokenizerKind::ByteLevelBpe => self.encode_byte_bpe(chunk),
                    };
                    out.extend(ids);
                }
                out.push(sid);
                rest = &rest[pos + len..];
                is_first_piece = false;
            } else {
                let ids = match self.kind {
                    TokenizerKind::SentencePiece => self.encode_sentencepiece(rest, is_first_piece && self.add_space_prefix),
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

    fn encode_byte_bpe(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        for m in self.split_re.find_iter(text) {
            let piece = m.as_str();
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
            TokenizerKind::SentencePiece => {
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

    pub fn decode(&self, ids: &[i32]) -> String {
        let mut bytes: Vec<u8> = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if id < 0 || (id as usize) >= self.id_to_token.len() {
                continue;
            }
            let raw = &self.id_to_token[id as usize];
            if raw == "<think>" || raw == "</think>" {
                bytes.extend_from_slice(raw.as_bytes());
                continue;
            }
            if (raw.starts_with("<|") && raw.ends_with("|>")) || raw == "<s>" || raw == "</s>" {
                continue;
            }
            match self.kind {
                TokenizerKind::SentencePiece => {
                    if raw.starts_with("<0x") && raw.ends_with('>') && raw.len() == 6 {
                        if let Ok(b) = u8::from_str_radix(&raw[3..5], 16) {
                            bytes.push(b);
                            continue;
                        }
                    }
                    bytes.extend_from_slice(raw.replace('\u{2581}', " ").as_bytes());
                }
                TokenizerKind::ByteLevelBpe => {
                    for ch in raw.chars() {
                        if let Some(&b) = self.char_to_byte.get(&ch) {
                            bytes.push(b);
                        } else {
                            let mut buf = [0u8; 4];
                            bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Format multi-turn chat prompt accurately for Basil-1B, Nanbeige4.3-3B, or ChatML/Llama3 models
    pub fn build_chat_prompt(
        &self,
        turns: &[ChatTurn],
        is_basil: bool,
        enable_thinking: bool,
    ) -> (Vec<i32>, Vec<i32>) {
        // Returns (prompt_tokens, extra_stop_tokens)
        let im_start = self.token_id("<|im_start|>");
        let im_end = self.token_id("<|im_end|>");
        let think_open = self.token_id("<think>");
        let think_close = self.token_id("</think>");
        let eot_llama3 = self.token_id("<|eot_id|>");

        let mut stop_ids = Vec::new();
        if let Some(id) = im_end { stop_ids.push(id); }
        if let Some(id) = eot_llama3 { stop_ids.push(id); }
        if let Some(id) = self.token_id("<|endoftext|>") { stop_ids.push(id); }

        if is_basil {
            // Exact Basil-1B formatting.py protocol:
            // <|im_start|>{role}\n{content}<|im_end|>\n ... <|im_start|>assistant\n
            // no-think prefill: <think>\n\n</think>\n\n
            let ims = im_start.unwrap_or(2);
            let ime = im_end.unwrap_or(3);
            let mut toks = Vec::new();
            for t in turns {
                toks.push(ims);
                toks.extend(self.encode_plain(&format!("{}\n{}", t.role, t.content)));
                toks.push(ime);
                toks.extend(self.encode_plain("\n"));
            }
            toks.push(ims);
            toks.extend(self.encode_plain("assistant\n"));
            if !enable_thinking {
                let sep = self.encode_plain("\n\n");
                if let (Some(to), Some(tc)) = (think_open, think_close) {
                    toks.push(to);
                    toks.extend(&sep);
                    toks.push(tc);
                    toks.extend(&sep);
                }
            }
            return (toks, stop_ids);
        }

        // ChatML (Nanbeige4.3-3B, Qwen2/2.5/3, SmolLM2)
        if let (Some(ims), Some(ime)) = (im_start, im_end) {
            let mut toks = Vec::new();
            for t in turns {
                toks.push(ims);
                toks.extend(self.encode_plain(&format!("{}\n{}", t.role, t.content)));
                toks.push(ime);
                toks.extend(self.encode_plain("\n"));
            }
            toks.push(ims);
            toks.extend(self.encode_plain("assistant\n"));
            if !enable_thinking
                && let (Some(to), Some(tc)) = (think_open, think_close)
            {
                toks.push(to);
                toks.extend(self.encode_plain("\n\n"));
                toks.push(tc);
                toks.extend(self.encode_plain("\n\n"));
            }
            return (toks, stop_ids);
        }

        // Llama-3 header format
        if let (Some(sh), Some(eh), Some(eot)) = (
            self.token_id("<|start_header_id|>"),
            self.token_id("<|end_header_id|>"),
            eot_llama3,
        ) {
            let mut toks = Vec::new();
            toks.push(self.bos_id);
            for t in turns {
                toks.push(sh);
                toks.extend(self.encode_plain(&t.role));
                toks.push(eh);
                toks.extend(self.encode_plain(&format!("\n\n{}", t.content)));
                toks.push(eot);
            }
            toks.push(sh);
            toks.extend(self.encode_plain("assistant"));
            toks.push(eh);
            toks.extend(self.encode_plain("\n\n"));
            return (toks, stop_ids);
        }

        // Generic fallback
        let mut s = String::new();
        for t in turns {
            s.push_str(&format!("{}: {}\n", t.role, t.content));
        }
        s.push_str("assistant: ");
        (self.encode(&s, true), stop_ids)
    }
}
