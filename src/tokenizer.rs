#![allow(dead_code)]

use anyhow::{Context, Result};
use regex::Regex;
use serde::Deserialize;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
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
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(text) => {
                    out.push_str(text);
                    self.pending.clear();
                    return out;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    out.push_str(&String::from_utf8_lossy(&self.pending[..valid]));
                    if let Some(bad) = e.error_len() {
                        // These bytes can never become valid: replace them and carry on.
                        out.push('\u{fffd}');
                        self.pending.drain(..valid + bad);
                    } else {
                        // A truncated sequence at the end: wait for its remaining bytes.
                        self.pending.drain(..valid);
                        return out;
                    }
                }
            }
        }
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

pub const TEMPLATE_FALLBACK: &str = "Using the built-in chat format: the model's template could not be reused.";

/// Token pieces of a chat format; see [`FreakyTokenizer::chat_pieces`].
pub struct ChatPieces {
    pub head: Vec<i32>,
    pub assistant_open: Vec<i32>,
    pub assistant_close: Vec<i32>,
    pub prefilled_think: bool,
    pub stop_ids: Vec<i32>,
}

#[derive(Debug)]
pub struct ChatFormat {
    head: Vec<i32>,
    user: TurnWrapper,
    assistant: TurnWrapper,
    generation: [Vec<i32>; 2],
    prefilled_think: bool,
}

#[derive(Debug)]
struct TurnWrapper {
    open: String,
    close: String,
    trim: bool,
}

impl TurnWrapper {
    fn encode(&self, tok: &FreakyTokenizer, content: &str) -> Vec<i32> {
        let content = if self.trim { content.trim() } else { content };
        // Encode across text boundaries so newline/space merges match the full template.
        if !tok.special_tokens.iter().any(|(special, _)| content.contains(special)) {
            return tok.encode_markup(&format!("{}{content}{}", self.open, self.close), false, false);
        }
        // As in the fallback format, control delimiters written by a user stay literal.
        let mut ids = tok.encode_markup(&self.open, false, false);
        ids.extend(tok.encode_plain(content));
        ids.extend(tok.encode_markup(&self.close, false, false));
        ids
    }
}

impl ChatFormat {
    pub fn encode_turn(&self, tok: &FreakyTokenizer, turn: &ChatTurn, is_basil: bool) -> Vec<i32> {
        match turn.role.as_str() {
            "user" => self.user.encode(tok, &turn.content),
            "assistant" => self.assistant.encode(tok, &turn.content),
            _ => tok.encode_turn(turn, is_basil),
        }
    }

    pub fn history_think(&self) -> bool {
        self.assistant.open.contains("<think>") && self.assistant.open.contains("</think>")
    }

    pub fn history_reply(&self, tok: &FreakyTokenizer, text: &str) -> (Vec<i32>, bool) {
        let reply = self.assistant.encode(tok, text);
        let suffix = tok.encode_markup(&self.assistant.close, false, false);
        match reply.strip_suffix(suffix.as_slice()) {
            Some(open) => (open.to_vec(), true),
            // A merged answer/closer token cannot be split without changing token IDs.
            None => (reply, false),
        }
    }

    pub fn pieces(&self, tok: &FreakyTokenizer, enable_thinking: bool) -> ChatPieces {
        ChatPieces {
            head: self.head.clone(),
            assistant_open: self.generation[usize::from(enable_thinking)].clone(),
            assistant_close: tok.encode_markup(&self.assistant.close, false, false),
            prefilled_think: enable_thinking && self.prefilled_think,
            stop_ids: tok.chat_stop_ids(),
        }
    }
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

/// Two adjacent symbols that may merge. Larger `priority` merges first; equal priorities go to the
/// leftmost pair, the choice a left-to-right scan with a strict comparison makes.
struct MergeCandidate {
    priority: f64,
    left: usize,
    right: usize,
    /// Combined byte length when queued: if either symbol has changed since, the length differs.
    len: usize,
}

impl Ord for MergeCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Priorities are never NaN: `merge_symbols` only queues values above -inf.
        self.priority
            .partial_cmp(&other.priority)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.left.cmp(&self.left))
    }
}

impl PartialOrd for MergeCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for MergeCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for MergeCandidate {}

/// Greedy pairwise merging shared by both BPE flavours, O(n log n) in the number of symbols.
/// The work buffers are kept between calls so a long run of short pieces does not reallocate.
#[derive(Default)]
struct SymbolMerger {
    start: Vec<usize>,
    len: Vec<usize>, // a symbol absorbed by its left neighbour has length 0
    prev: Vec<usize>,
    next: Vec<usize>,
    heap: BinaryHeap<MergeCandidate>,
    symbols: Vec<std::ops::Range<usize>>,
}

impl SymbolMerger {
    /// `buf` holds the initial symbols back to back and `lens` their byte lengths, so every
    /// symbol, merged or not, is a slice of `buf` and no string is built per symbol.
    /// `priority(pair, split)` rates merging the adjacent symbols `pair[..split]` and
    /// `pair[split..]`: the highest priority merges first, ties go to the leftmost pair, and
    /// `None`, NaN and -inf never merge. Returns the surviving symbols as ranges of `buf`.
    fn merge(
        &mut self,
        buf: &str,
        lens: &[usize],
        mut priority: impl FnMut(&str, usize) -> Option<f64>,
    ) -> &[std::ops::Range<usize>] {
        const NONE: usize = usize::MAX;
        let Self { start, len, prev, next, heap, symbols } = self;
        let n = lens.len();
        symbols.clear();
        if n < 2 {
            if n == 1 {
                symbols.push(0..buf.len());
            }
            return symbols;
        }
        start.clear();
        let mut at = 0;
        for &l in lens {
            start.push(at);
            at += l;
        }
        debug_assert_eq!(at, buf.len());
        len.clear();
        len.extend_from_slice(lens);
        prev.clear();
        prev.extend((0..n).map(|i| i.wrapping_sub(1)));
        next.clear();
        next.extend((1..=n).map(|i| if i < n { i } else { NONE }));

        let mut candidate = |left: usize, right: usize, start: &[usize], len: &[usize]| {
            let total = len[left] + len[right];
            let pair = &buf[start[left]..start[left] + total];
            let priority = priority(pair, len[left])?;
            (priority > f64::NEG_INFINITY).then_some(MergeCandidate { priority, left, right, len: total })
        };
        heap.clear();
        heap.extend((1..n).filter_map(|right| candidate(right - 1, right, start, len)));

        while let Some(c) = heap.pop() {
            // A merge only absorbs a symbol or lengthens one, so a stale entry has a dead symbol
            // or a different combined length.
            if len[c.left] == 0 || len[c.right] == 0 || len[c.left] + len[c.right] != c.len {
                continue;
            }
            len[c.left] = c.len;
            len[c.right] = 0;
            next[c.left] = next[c.right];
            if next[c.right] != NONE {
                prev[next[c.right]] = c.left;
            }
            if prev[c.left] != NONE {
                heap.extend(candidate(prev[c.left], c.left, start, len));
            }
            if next[c.left] != NONE {
                heap.extend(candidate(c.left, next[c.left], start, len));
            }
        }

        let mut i = 0; // symbol 0 has no left neighbour, so it is always the head
        while i != NONE {
            symbols.push(start[i]..start[i] + len[i]);
            i = next[i];
        }
        symbols
    }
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
        // Default for byte-level models without a recognized split pattern.
        Regex::new(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+"
        ).unwrap()
    }

    fn hf_pretok_regex(pre: &serde_json::Value) -> Regex {
        // Match the known mathcode split exactly. Never compile arbitrary model-provided regexes.
        // The whitespace lookahead is implemented by encode_byte_bpe.
        const MATHCODE: &str = concat!(
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
            r"\p{N}| ?[^\s\p{L}\p{N}]+|[^\S\r\n]*[\r\n]+|\s+(?!\S)|\s+"
        );
        if pre.pointer("/pretokenizers/0/pattern/Regex").and_then(|v| v.as_str()) == Some(MATHCODE) {
            Regex::new(&MATHCODE.replace(r"\s+(?!\S)|", "")).unwrap()
        } else {
            Self::pretok_regex()
        }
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
        let config_path = path.with_file_name("tokenizer_config.json");
        let chat_template = fs::read_to_string(config_path).ok()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
            .and_then(|config| config["chat_template"].as_str().map(str::to_owned))
            .unwrap_or_default();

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
            chat_template,
            byte_to_char,
            char_to_byte,
            split_re: Self::hf_pretok_regex(&parsed.pre_tokenizer),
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
        self.encode_markup(text, add_special_bos, self.add_space_prefix)
    }

    pub fn encode_without_prefix(&self, text: &str) -> Vec<i32> {
        self.encode_markup(text, false, false)
    }

    fn encode_markup(&self, text: &str, add_special_bos: bool, add_space_prefix: bool) -> Vec<i32> {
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
                        TokenizerKind::SentencePiece | TokenizerKind::Unigram => self.encode_sentencepiece(chunk, is_first_piece && add_space_prefix),
                        TokenizerKind::ByteLevelBpe => self.encode_byte_bpe(chunk),
                    };
                    out.extend(ids);
                }
                out.push(sid);
                rest = &rest[pos + len..];
                is_first_piece = false;
            } else {
                let ids = match self.kind {
                    TokenizerKind::SentencePiece | TokenizerKind::Unigram => self.encode_sentencepiece(rest, is_first_piece && add_space_prefix),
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
        let mut buf = String::with_capacity(norm.len());
        let mut lens = Vec::with_capacity(norm.len());
        let mut utf8 = [0u8; 4];
        for ch in norm.chars() {
            let sym: &str = ch.encode_utf8(&mut utf8);
            if self.token_to_id.contains_key(sym) {
                buf.push_str(sym);
                lens.push(sym.len());
            } else {
                for &b in sym.as_bytes() {
                    buf.push_str(&format!("<0x{b:02X}>"));
                    lens.push(6);
                }
            }
        }

        // Greedy SentencePiece BPE merge using highest score, leftmost first on ties
        let mut merger = SymbolMerger::default();
        let symbols = merger.merge(&buf, &lens, |pair, _| {
            let tid = *self.token_to_id.get(pair)?;
            let score = self.scores.get(tid as usize).copied().unwrap_or(-(tid as f32));
            Some(f64::from(score))
        });

        let mut ids = Vec::with_capacity(symbols.len());
        for range in symbols {
            let s = &buf[range.clone()];
            if let Some(&id) = self.token_to_id.get(s) {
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
        let mut buf = String::new();
        let mut lens = Vec::new();
        let mut merger = SymbolMerger::default();
        // The lowest merge rank wins; the key strings are reused so a lookup does not allocate.
        let mut key = (String::new(), String::new());
        let mut rank_priority = |pair: &str, split: usize| {
            key.0.clear();
            key.0.push_str(&pair[..split]);
            key.1.clear();
            key.1.push_str(&pair[split..]);
            self.merge_ranks.get(&key).map(|&rank| -(rank as f64))
        };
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
            buf.clear();
            lens.clear();
            for &b in piece.as_bytes() {
                let ch = self.byte_to_char[b as usize];
                buf.push(ch);
                lens.push(ch.len_utf8());
            }

            for range in merger.merge(&buf, &lens, &mut rank_priority) {
                if let Some(&id) = self.token_to_id.get(&buf[range.clone()]) {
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
        let mut pieces = ChatPieces {
            head: Vec::new(),
            assistant_open: Vec::new(),
            assistant_close: Vec::new(),
            prefilled_think: false,
            stop_ids: self.chat_stop_ids(),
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

    fn chat_stop_ids(&self) -> Vec<i32> {
        ["<|im_end|>", "<|eot_id|>", "<|endoftext|>"]
            .iter().filter_map(|name| self.token_id(name)).collect()
    }

    pub fn chat_for_model(&self, arch: &str, system: Option<&str>) -> Result<ChatFormat> {
        const DIRECT: &str = "Follow the user's instructions exactly. Match the requested language and format without extra text or formatting.";
        if system.is_none() && arch == "nanbeige" {
            // A custom template may not support a system role.
            return self.compile_chat_with_system(Some(DIRECT)).or_else(|_| self.compile_chat());
        }
        self.compile_chat_with_system(system)
    }

    pub fn compile_chat(&self) -> Result<ChatFormat> {
        self.compile_chat_with_system(None)
    }

    pub fn compile_chat_with_system(&self, system: Option<&str>) -> Result<ChatFormat> {
        use minijinja::{Environment, Error, ErrorKind, context};

        if let Some(system) = system {
            anyhow::ensure!(!system.trim().is_empty(), "The system prompt cannot be empty.");
            anyhow::ensure!(!self.special_tokens.iter().any(|(token, _)| !token.is_empty() && system.contains(token.as_str())),
                "The system prompt cannot contain model control tokens.");
        }

        anyhow::ensure!(!self.chat_template.trim().is_empty(), "missing chat template");
        let mut env = Environment::new();
        env.set_fuel(Some(50_000));
        // Match Hugging Face's Jinja whitespace rules. Otherwise a newline after the
        // final block can make a completed turn cease to be a prefix of the next prompt.
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |message: String| -> std::result::Result<String, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, message))
        });
        env.add_template("chat", &self.chat_template)?;
        let template = env.get_template("chat")?;
        let turn = |role: &str, content: &str| serde_json::json!({"role": role, "content": content});
        let messages = [turn("user", "sentinelUserAlpha"), turn("assistant", "sentinelAnswerBeta"),
            turn("user", "sentinelUserGamma"), turn("assistant", "sentinelAnswerDelta"), turn("user", "sentinelUserEpsilon")];
        let system_turn = system.map(|content| turn("system", content));
        let render = |messages: &[serde_json::Value], add_generation_prompt, enable_thinking| {
            let messages: Vec<_> = system_turn.iter().chain(messages).collect();
            template.render(context!(messages, add_generation_prompt, enable_thinking, preserve_thinking => false,
                bos_token => self.id_to_token.get(self.bos_id as usize).map(String::as_str).unwrap_or(""),
                eos_token => self.id_to_token.get(self.eos_id as usize).map(String::as_str).unwrap_or("")))
        };
        let unsupported = || anyhow::anyhow!("chat template has non-reusable turn wrappers");
        let one = render(&messages[..1], false, false)?;
        let two = render(&messages[..2], false, false)?;
        let three = render(&messages[..3], false, false)?;
        let five = render(&messages, false, false)?;
        let (first_open, user_close) = one.split_once("sentinelUserAlpha").ok_or_else(unsupported)?;
        let (assistant_open, assistant_close) = two.strip_prefix(&one)
            .and_then(|s| s.split_once("sentinelAnswerBeta")).ok_or_else(unsupported)?;
        let (user_open, second_close) = three.strip_prefix(&two)
            .and_then(|s| s.split_once("sentinelUserGamma")).ok_or_else(unsupported)?;
        anyhow::ensure!(second_close == user_close, "chat template changes the user turn wrapper");
        let head = first_open.strip_suffix(user_open).ok_or_else(unsupported)?;
        anyhow::ensure!(system.is_none_or(|text| head.contains(text.trim())),
            "The chat template did not preserve the system prompt.");
        let off = render(&messages, true, false)?;
        let on = render(&messages, true, true)?;
        let off_suffix = off.strip_prefix(&five).ok_or_else(unsupported)?;
        let on_suffix = on.strip_prefix(&five).ok_or_else(unsupported)?;
        anyhow::ensure!(!off_suffix.is_empty() && !on_suffix.is_empty(), "chat template has no generation prompt");
        let padded = [turn("user", " \n sentinelUserAlpha \t "),
            turn("assistant", " \t sentinelAnswerBeta \n "), messages[2].clone()];
        let padded_render = render(&padded, false, false)?;
        let mut user = TurnWrapper { open: user_open.into(), close: user_close.into(), trim: false };
        let mut assistant = TurnWrapper { open: assistant_open.into(), close: assistant_close.into(), trim: false };
        let probe = |wrapper: &TurnWrapper, sample: &serde_json::Value, rest: &str| -> Result<bool> {
            let content = sample["content"].as_str().unwrap();
            for trim in [false, true] {
                let content = if trim { content.trim() } else { content };
                if rest.starts_with(&format!("{}{content}{}", wrapper.open, wrapper.close)) {
                    return Ok(trim);
                }
            }
            Err(unsupported())
        };
        let user_render = padded_render.strip_prefix(head).ok_or_else(unsupported)?;
        user.trim = probe(&user, &padded[0], user_render)?;
        let user_text = padded[0]["content"].as_str().unwrap();
        let user_text = if user.trim { user_text.trim() } else { user_text };
        let assistant_render = user_render.strip_prefix(&format!("{}{user_text}{}", user.open, user.close)).ok_or_else(unsupported)?;
        assistant.trim = probe(&assistant, &padded[1], assistant_render)?;
        let generation = [self.encode_markup(off_suffix, false, false), self.encode_markup(on_suffix, false, false)];
        let prefilled_think = self.token_id("<think>").zip(self.token_id("</think>")).is_some_and(|(open, close)| {
            generation[1].iter().rev().find(|&&id| id == open || id == close) == Some(&open)
        });
        let format = ChatFormat { head: self.encode(head, false), user, assistant, generation, prefilled_think };
        for thinking in [false, true] {
            for sample in [&messages[..1], &messages[..], &padded[..]] {
                let mut ids = format.head.clone();
                for m in sample {
                    ids.extend(format.encode_turn(self, &ChatTurn {
                        role: m["role"].as_str().unwrap().into(),
                        content: m["content"].as_str().unwrap().into(),
                    }, false));
                }
                ids.extend(&format.generation[usize::from(thinking)]);
                let full = render(sample, true, thinking)?;
                anyhow::ensure!(ids == self.encode(&full, false), "chat template token boundaries cannot be reused");
            }
        }
        Ok(format)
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
        let format = self.compile_chat().ok();
        self.compose_chat(turns, is_basil, enable_thinking, format.as_ref())
    }

    pub fn compose_chat(&self, turns: &[ChatTurn], is_basil: bool, enable_thinking: bool, format: Option<&ChatFormat>) -> BuiltPrompt {
        let pieces = format.map_or_else(
            || self.chat_pieces(is_basil, enable_thinking),
            |f| f.pieces(self, enable_thinking),
        );
        let mut tokens = pieces.head;
        for t in turns {
            tokens.extend(format.map_or_else(|| self.encode_turn(t, is_basil), |f| f.encode_turn(self, t, is_basil)));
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

    const TEST_CHAT: &str = r#"{{- '<|im_start|>system\nDefault.<|im_end|>\n' -}}
        {%- for m in messages -%}
        {{- '<|im_start|>' + m.get('role') + '\n' -}}
        {%- if m.role == 'assistant' %}{{- '<think>\n\n</think>\n\n' -}}{% endif -%}
        {{- m.content + '<|im_end|>\n' -}}
        {%- endfor -%}
        {%- if add_generation_prompt %}{{- '<|im_start|>assistant\n<think>\n' -}}
        {%- if not enable_thinking %}{{- '\n</think>\n\n' -}}{% endif -%}{% endif -%}"#;

    #[test]
    fn reusable_wrappers_preserve_the_template_and_reject_dynamic_layouts() {
        let tok = byte_tokenizer(TEST_CHAT);
        let format = tok.compile_chat().unwrap();
        assert!(format.history_think());
        assert_eq!(format.head, tok.encode("<|im_start|>system\nDefault.<|im_end|>\n", false));
        assert_eq!(format.generation[0], tok.encode("<|im_start|>assistant\n<think>\n\n</think>\n\n", false));
        let compact = TEST_CHAT.replace("assistant\\n<think>\\n'", "assistant\\n<think>'");
        assert!(byte_tokenizer(&compact).compile_chat().unwrap().prefilled_think);
        let trimmed_template = TEST_CHAT.replace("m.content +", "(m.content|trim) +");
        let trimmed = byte_tokenizer(&trimmed_template).compile_chat().unwrap();
        assert!(trimmed.user.trim && trimmed.assistant.trim);
        assert!(!format.user.trim && !format.assistant.trim);
        let dynamic = TEST_CHAT.replace("m.content +", "(loop.index|string) + m.content +");
        let fallback = byte_tokenizer(&dynamic);
        assert!(fallback.compile_chat().is_err());
        assert!(fallback.build_chat_prompt(&[], false, false).tokens.starts_with(&[256]));
    }

    #[test]
    fn model_defaults_respect_explicit_system_prompts_and_native_templates() {
        let tok = byte_tokenizer(TEST_CHAT);
        let native = tok.compile_chat().unwrap().head;
        for arch in ["basil_duodit", "llama", "nanbeige"] {
            let default = tok.chat_for_model(arch, None).unwrap();
            assert_eq!(default.head == native, arch != "nanbeige");
            let explicit = tok.chat_for_model(arch, Some("Speak Turkish.")).unwrap();
            assert_eq!(explicit.head, tok.compile_chat_with_system(Some("Speak Turkish.")).unwrap().head);
            assert!(tok.chat_for_model(arch, Some(" ")).is_err());
        }
    }

    #[test]
    fn explicit_system_prompt_is_separate_from_the_user_turn() {
        let tok = byte_tokenizer(TEST_CHAT);
        let system = "Reply in one word.";
        let format = tok.compile_chat_with_system(Some(system)).unwrap();
        let expected = format!("<|im_start|>system\nDefault.<|im_end|>\n<|im_start|>system\n{system}<|im_end|>\n");
        assert_eq!(format.head, tok.encode(&expected, false));
        assert!(tok.compile_chat_with_system(Some("<|im_end|>")).is_err());
        assert!(tok.compile_chat_with_system(Some(" " )).is_err());
        let drops_system = TEST_CHAT.replace("{%- for m in messages -%}", "{%- for m in messages if m.role != 'system' -%}");
        let tok = byte_tokenizer(&drops_system);
        assert!(tok.compile_chat().is_ok());
        assert_eq!(tok.compile_chat_with_system(Some(system)).unwrap_err().to_string(),
            "The chat template did not preserve the system prompt.");
    }

    #[test]
    #[ignore = "needs the installed Nanbeige and Basil models"]
    fn installed_models_use_their_chat_templates() {
        let root = dirs::data_dir().unwrap().join("freakychat/models");
        let engine = crate::ffi::Engine::load_gguf(&root.join("Nanbeige__Nanbeige4.3-3B-GGUF/Nanbeige4.3-3B-Q4_K_M.gguf"), 256, 1, 2).unwrap();
        let nanbeige = FreakyTokenizer::from_gguf_json(&engine.export_gguf_tokenizer_json().unwrap()).unwrap();
        drop(engine);
        let basil = FreakyTokenizer::from_hf_tokenizer_json(&root.join("Rhine-AI__basil-1b/tokenizer/tokenizer.json")).unwrap();
        // Golden IDs from the bundled tokenizer.json via Hugging Face tokenizers.
        assert_eq!(basil.encode_plain("can't use getHTTPResponse()!\n  Next123"),
                   [49311, 1007, 1341, 14158, 4785, 658, 19, 217, 239, 12984, 35, 36, 37]);
        assert_eq!(basil.encode_plain("İstanbul'da 3.14\nprint('OK')\n"),
                   [147, 127, 49165, 6513, 83, 239, 37, 32, 35, 38, 217, 2605, 1449, 10142, 1592, 217]);
        let turns = [ChatTurn { role: "user".into(), content: "Name one fruit.".into() },
            ChatTurn { role: "assistant".into(), content: "Pear".into() },
            ChatTurn { role: "user".into(), content: "What color is it?".into() }];
        for (tok, is_basil) in [(&nanbeige, false), (&basil, true)] {
            let format = tok.compile_chat().unwrap_or_else(|e| panic!("Basil={is_basil}: {e:#}"));
            assert_eq!(format.history_think(), !is_basil);
            let system = "Answer in exactly one word.";
            let with_system = tok.compile_chat_with_system(Some(system)).unwrap_or_else(|e| panic!("Basil={is_basil}: {e:#}"));
            assert_ne!(with_system.head, format.head);
            assert!(tok.decode(&with_system.head).contains(system));
            for think in [false, true] {
                let p = tok.compose_chat(&turns, is_basil, think, Some(&format));
                let bytes: Vec<u8> = p.tokens.iter().flat_map(|&id| {
                    tok.special_tokens.iter().find(|(s, tid)| s.starts_with("<|") && *tid == id)
                        .map_or_else(|| tok.decode_token_bytes(id, false), |(s, _)| s.as_bytes().to_vec())
                }).collect();
                eprintln!("Basil={is_basil} think={think}: {:?}", String::from_utf8(bytes).unwrap());
                assert_eq!(p.prefilled_think, think && !is_basil);
            }
        }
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

    #[test]
    fn stream_decoder_replaces_invalid_bytes_and_keeps_streaming() {
        let tok = byte_tokenizer("");
        let feed = |bytes: &[u8]| {
            let mut decoder = StreamDecoder::default();
            let steps: Vec<String> = bytes.iter().map(|&b| decoder.push(&tok, b as i32)).collect();
            (steps, decoder.flush(&tok))
        };
        // A byte that can never start a sequence is replaced at once and later text still flows.
        let (steps, tail) = feed(b"a\xffb");
        assert_eq!(steps, ["a", "\u{fffd}", "b"]);
        assert_eq!(tail, "");
        // A lead byte followed by ASCII is invalid as soon as the ASCII arrives; the ASCII is kept.
        let (steps, tail) = feed(b"\xe4a");
        assert_eq!(steps, ["", "\u{fffd}a"]);
        assert_eq!(tail, "");
        // Several invalid bytes inside one token's output are each replaced.
        let mut decoder = StreamDecoder::default();
        let mut text = decoder.push(&tok, 0xc0);
        text.push_str(&decoder.push(&tok, 0xc1));
        text.push_str(&decoder.push(&tok, b'z' as i32));
        assert_eq!(text, "\u{fffd}\u{fffd}z");
        // A truncated but still valid prefix keeps waiting and completes normally.
        let (steps, tail) = feed("你x".as_bytes());
        assert_eq!(steps, ["", "", "你", "x"]);
        assert_eq!(tail, "");
    }

    // ---- BPE merge equivalence: the heap implementation against the original loops -----------

    /// The `encode_sentencepiece` BPE path as it was before the heap rewrite.
    fn reference_sentencepiece(tok: &FreakyTokenizer, text: &str, prepend_space: bool) -> Vec<i32> {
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
        let mut syms: Vec<String> = Vec::with_capacity(norm.len());
        for ch in norm.chars() {
            let s = ch.to_string();
            if tok.token_to_id.contains_key(&s) {
                syms.push(s);
            } else {
                let mut buf = [0u8; 4];
                for &b in ch.encode_utf8(&mut buf).as_bytes() {
                    syms.push(format!("<0x{:02X}>", b));
                }
            }
        }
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
                if let Some(&tid) = tok.token_to_id.get(&cand) {
                    let sc = tok.scores.get(tid as usize).copied().unwrap_or(-(tid as f32));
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
            if let Some(&id) = tok.token_to_id.get(&s) {
                ids.push(id);
            } else {
                for &b in s.as_bytes() {
                    let hex = format!("<0x{:02X}>", b);
                    if let Some(&bid) = tok.token_to_id.get(&hex) {
                        ids.push(bid);
                    }
                }
            }
        }
        ids
    }

    /// `encode_byte_bpe` as it was before the heap rewrite.
    fn reference_byte_bpe(tok: &FreakyTokenizer, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        let mut remaining = text;
        while !remaining.is_empty() {
            let Some(m) = tok.split_re.find(remaining) else { break };
            let mut end = m.end();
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
                .map(|&b| tok.byte_to_char[b as usize].to_string())
                .collect();
            loop {
                if syms.len() < 2 {
                    break;
                }
                let mut best_rank = usize::MAX;
                let mut best_idx = None;
                for i in 0..syms.len() - 1 {
                    if let Some(&r) = tok.merge_ranks.get(&(syms[i].clone(), syms[i + 1].clone()))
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
                if let Some(&id) = tok.token_to_id.get(&s) {
                    out.push(id);
                }
            }
        }
        out
    }

    /// Small fixed-seed generator so the "random" cases are the same on every run.
    struct XorShift(u64);

    impl XorShift {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    /// Edge cases first, then a few hundred strings made of repetitive atoms so that equal
    /// priorities, overlapping pairs and unseen characters all come up often.
    fn merge_samples() -> Vec<String> {
        let mut samples: Vec<String> = [
            "",
            "a",
            "é",
            "🚀",
            "the quick brown fox jumps over the lazy dog. The dog sleeps; the fox runs away!",
            "fn main() { let x = vec![1, 2, 3]; println!(\"{x:?}\"); }",
            "Türkçe: ığüşöçİ çalışıyorum, 你好世界, 🚀😀 mixed ünïcödé",
            "unseen: Ω ǅ ß ∑ 🜁🜂 and 𝔘𝔫𝔦𝔠𝔬𝔡𝔢",
            "x  \n\n   \t\t y\r\n\r\n  z \n",
        ]
        .map(String::from)
        .to_vec();
        samples.push("a".repeat(500));
        samples.push("ab".repeat(250));
        samples.push("a b ".repeat(120));
        samples.push(" ".repeat(300));
        samples.push("\n".repeat(60));
        samples.push(format!("{}{}", "=".repeat(200), "-".repeat(200)));
        let atoms = [
            "a", "b", "ab", "aa", "aaa", "e", "the ", "th", " ", "  ", "\n", "\t", "ğ", "ü", "你", "好",
            "🚀", "Ω", "ǅ", "0", "1", ".", ",", "▁", "<", "0x41>",
        ];
        let mut rng = XorShift(0x9e37_79b9_7f4a_7c15);
        for _ in 0..400 {
            let n = rng.below(60);
            samples.push((0..n).map(|_| atoms[rng.below(atoms.len())]).collect());
        }
        samples
    }

    /// SentencePiece-style vocabularies built from substrings of the samples. Characters outside
    /// the vocabulary (Ω, ǅ, emoji, ...) must go through the `<0xXX>` byte fallback.
    fn sentencepiece_fixtures(samples: &[String]) -> Vec<(&'static str, FreakyTokenizer)> {
        let singles: Vec<String> = "abcdefghijklmnopqrstuvwxyz0123456789.,;:!?(){}[]<>=\"'-_/\\\n\t\r\u{2581}ğüşöçıİé你好世界\u{fffd}"
            .chars()
            .map(String::from)
            .collect();
        let mut rng = XorShift(0x2545_f491_4f6c_dd1d);
        let mut multi: Vec<String> = ["aa", "aaa", "aaaa", "aaaaaaaa", "\u{2581}\u{2581}", "ab", "ba", "\u{2581}a", "\u{2581}the"]
            .map(String::from)
            .to_vec();
        for _ in 0..700 {
            let text: Vec<char> = samples[rng.below(samples.len())].replace(' ', "\u{2581}").chars().collect();
            if text.len() < 2 {
                continue;
            }
            let from = rng.below(text.len() - 1);
            let len = 2 + rng.below(7);
            multi.push(text[from..(from + len).min(text.len())].iter().collect());
        }
        multi.sort();
        multi.dedup();
        multi.retain(|t| t.chars().count() >= 2);

        let build = |bytes: &dyn Fn(u32) -> bool, score: &mut dyn FnMut(usize) -> Option<f32>| {
            let mut tokens = singles.clone();
            tokens.extend((0..=255u32).filter(|&b| bytes(b)).map(|b| format!("<0x{b:02X}>")));
            tokens.extend(multi.iter().cloned());
            let mut scores = Vec::new();
            for id in 0..tokens.len() {
                match score(id) {
                    Some(s) => scores.push(s),
                    None => break,
                }
            }
            let json = serde_json::json!({"model":"llama", "bos_token_id":0, "eos_token_id":0, "pad_token_id":0,
                "add_bos_token":false, "add_space_prefix":true, "chat_template":"",
                "tokens":tokens, "scores":scores, "token_types":[], "merges":[]});
            FreakyTokenizer::from_gguf_json(&json.to_string()).unwrap()
        };
        let mut rng = XorShift(0x1234_5678_9abc_def1);
        let mut rng2 = XorShift(0x0fed_cba9_8765_4321);
        let mut tied = build(&|_| true, &mut |_| Some(-((1 + rng.below(3)) as f32)));
        let distinct = build(&|_| true, &mut |id| Some(-(id as f32) - rng2.below(1000) as f32 / 1024.0));
        // No scores at all: every token falls back to -id.
        let unscored = build(&|_| true, &mut |_| None);
        // Only some bytes have `<0xXX>` tokens, so some fallback symbols have no id; scores cover
        // just the first half of the vocabulary and tie heavily.
        let n_half = singles.len() + 100;
        let sparse = build(&|b| b % 3 != 0, &mut |id| (id < n_half).then_some(-((id % 4) as f32)));
        // Non-finite and signed-zero scores, which the original comparison never selects or ties.
        for (i, s) in tied.scores.iter_mut().enumerate() {
            match i % 11 {
                3 => *s = f32::NEG_INFINITY,
                5 => *s = f32::NAN,
                7 => *s = 0.0,
                8 => *s = -0.0,
                _ => {}
            }
        }
        vec![("tied", tied), ("distinct", distinct), ("unscored", unscored), ("sparse", sparse)]
    }

    /// Byte-level BPE vocabularies trained on the samples with a small deterministic trainer.
    /// `drop_every` leaves every n-th merged token out of the vocabulary (0 keeps all of them).
    fn byte_bpe_fixture(samples: &[String], n_merges: usize, drop_every: usize) -> FreakyTokenizer {
        let (b2c, _) = build_gpt2_byte_tables();
        let re = FreakyTokenizer::pretok_regex();
        let mut words: Vec<Vec<String>> = Vec::new();
        for text in samples {
            for m in re.find_iter(text) {
                words.push(m.as_str().bytes().map(|b| b2c[b as usize].to_string()).collect());
            }
        }
        let mut tokens: Vec<String> = b2c.iter().map(char::to_string).collect();
        let mut merges = Vec::new();
        for _ in 0..n_merges {
            let mut counts: HashMap<(String, String), usize> = HashMap::new();
            for w in &words {
                for pair in w.windows(2) {
                    *counts.entry((pair[0].clone(), pair[1].clone())).or_default() += 1;
                }
            }
            let Some(((a, b), _)) = counts.into_iter().max_by(|x, y| x.1.cmp(&y.1).then_with(|| y.0.cmp(&x.0))) else { break };
            for w in &mut words {
                let mut i = 0;
                while i + 1 < w.len() {
                    if w[i] == a && w[i + 1] == b {
                        let next = w.remove(i + 1);
                        w[i].push_str(&next);
                    }
                    i += 1;
                }
            }
            merges.push(format!("{a} {b}"));
            if (drop_every == 0 || merges.len() % drop_every != 0) && !tokens.contains(&format!("{a}{b}")) {
                tokens.push(format!("{a}{b}"));
            }
        }
        let json = serde_json::json!({"model":"gpt2", "bos_token_id":0, "eos_token_id":0, "pad_token_id":0,
            "add_bos_token":false, "add_space_prefix":false, "chat_template":"",
            "tokens":tokens, "scores":[], "token_types":[], "merges":merges});
        let tok = FreakyTokenizer::from_gguf_json(&json.to_string()).unwrap();
        assert_eq!(tok.kind, TokenizerKind::ByteLevelBpe);
        tok
    }

    #[test]
    fn sentencepiece_merge_matches_reference() {
        let samples = merge_samples();
        let mut compared = 0;
        for (name, tok) in sentencepiece_fixtures(&samples) {
            assert_eq!(tok.kind, TokenizerKind::SentencePiece);
            let mut merged_something = false;
            for text in &samples {
                for prepend_space in [false, true] {
                    let ids = tok.encode_sentencepiece(text, prepend_space);
                    assert_eq!(ids, reference_sentencepiece(&tok, text, prepend_space), "{name}: {text:?}");
                    merged_something |= ids.len() < text.chars().count();
                    compared += 1;
                }
            }
            assert!(merged_something, "{name}: the vocabulary never merged anything");
        }
        println!("sentencepiece: {compared} encodings identical to the reference");
    }

    #[test]
    fn byte_level_bpe_merge_matches_reference() {
        let samples = merge_samples();
        let mut compared = 0;
        for (name, tok) in [
            ("all merged tokens", byte_bpe_fixture(&samples, 400, 0)),
            ("some merged tokens missing", byte_bpe_fixture(&samples[..120], 250, 4)),
        ] {
            let mut merged_something = false;
            for text in &samples {
                let ids = tok.encode_byte_bpe(text);
                assert_eq!(ids, reference_byte_bpe(&tok, text), "{name}: {text:?}");
                merged_something |= ids.len() < text.len();
                compared += 1;
            }
            assert!(merged_something, "{name}: the vocabulary never merged anything");
        }
        println!("byte-level bpe: {compared} encodings identical to the reference");
    }

    /// English prose and code taken from this repository, as one text of at least `bytes` bytes.
    fn repo_text(bytes: usize) -> String {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut files = Vec::new();
        for dir in ["src", "engine/src", "engine/include", "docs", "."] {
            let Ok(entries) = fs::read_dir(root.join(dir)) else { continue };
            for entry in entries.flatten() {
                let path = entry.path();
                let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
                if path.is_file() && ["rs", "cpp", "h", "md"].contains(&ext) {
                    files.push(path);
                }
            }
        }
        files.sort();
        let mut text = String::new();
        while text.len() < bytes {
            let before = text.len();
            for path in &files {
                text.push_str(&fs::read_to_string(path).unwrap_or_default());
            }
            assert!(text.len() > before, "no repository text found");
        }
        let mut end = bytes;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        text.truncate(end);
        text
    }

    fn timed<T>(f: impl FnOnce() -> T) -> (T, f64) {
        let started = std::time::Instant::now();
        let value = f();
        (value, started.elapsed().as_secs_f64() * 1000.0)
    }

    /// Lowercase letters only, so the pre-tokenizer yields one huge piece: the worst case for the merge.
    fn unbroken_letters(len: usize) -> String {
        let mut rng = XorShift(0x5851_f42d_4c95_7f2d);
        (0..len).map(|_| (b'a' + rng.below(26) as u8) as char).collect()
    }

    /// Needs the downloaded Nanbeige GGUF. Run: `cargo test --release -- --ignored --nocapture real_`
    #[test]
    #[ignore = "needs the Nanbeige GGUF under the models directory"]
    fn real_nanbeige_sentencepiece_matches_reference_and_reports_speed() {
        let gguf = crate::hf::models_root_dir().join("Nanbeige__Nanbeige4.3-3B-GGUF/Nanbeige4.3-3B-Q4_K_M.gguf");
        if !gguf.is_file() {
            println!("skipped: {} not found", gguf.display());
            return;
        }
        let engine = crate::ffi::Engine::load_gguf(&gguf, 256, 1, 2).unwrap();
        let json = engine.export_gguf_tokenizer_json().expect("embedded tokenizer");
        drop(engine);
        let tok = FreakyTokenizer::from_gguf_json(&json).unwrap();
        assert_eq!(tok.kind, TokenizerKind::SentencePiece);
        let text_200k = repo_text(200_000);
        for slice in repo_slices(&text_200k) {
            for prepend_space in [false, true] {
                assert_eq!(tok.encode_sentencepiece(slice, prepend_space), reference_sentencepiece(&tok, slice, prepend_space), "{slice:?}");
            }
        }
        // The original is quadratic, so it is only timed on the smaller texts.
        for bytes in [5_000, 20_000] {
            let text = &text_200k[..bytes];
            let (new, new_ms) = timed(|| tok.encode_sentencepiece(text, true));
            let (old, old_ms) = timed(|| reference_sentencepiece(&tok, text, true));
            assert_eq!(new, old);
            println!("nanbeige sentencepiece {:>6} bytes -> {:>6} tokens: new {new_ms:8.2} ms, old {old_ms:10.1} ms", text.len(), new.len());
        }
        let (new, new_ms) = timed(|| tok.encode_sentencepiece(&text_200k, true));
        println!("nanbeige sentencepiece {:>6} bytes -> {:>6} tokens: new {new_ms:8.2} ms", text_200k.len(), new.len());
    }

    /// Needs the downloaded Basil tokenizer. Run: `cargo test --release -- --ignored --nocapture real_`
    #[test]
    #[ignore = "needs the Basil tokenizer.json under the models directory"]
    fn real_basil_byte_level_bpe_matches_reference_and_reports_speed() {
        let basil = crate::hf::models_root_dir().join("Rhine-AI__basil-1b/tokenizer/tokenizer.json");
        if !basil.is_file() {
            println!("skipped: {} not found", basil.display());
            return;
        }
        let tok = FreakyTokenizer::from_hf_tokenizer_json(&basil).unwrap();
        assert_eq!(tok.kind, TokenizerKind::ByteLevelBpe);
        let text_200k = repo_text(200_000);
        for slice in repo_slices(&text_200k) {
            assert_eq!(tok.encode_byte_bpe(slice), reference_byte_bpe(&tok, slice), "{slice:?}");
        }
        let text_20k = repo_text(20_000);
        let letters = unbroken_letters(10_000);
        for (label, text) in [("20 KB text", &text_20k), ("200 KB text", &text_200k), ("10 KB one piece", &letters)] {
            let (new, new_ms) = timed(|| tok.encode_byte_bpe(text));
            let (old, old_ms) = timed(|| reference_byte_bpe(&tok, text));
            assert_eq!(new, old);
            println!("basil byte-level bpe {label:>16} -> {:>6} tokens: new {new_ms:8.2} ms, old {old_ms:10.1} ms", new.len());
        }
    }

    /// 300 reproducible slices of up to 300 bytes taken from `text`.
    fn repo_slices(text: &str) -> Vec<&str> {
        let mut rng = XorShift(0xdead_beef_cafe_f00d);
        (0..300)
            .map(|_| {
                let mut from = rng.below(text.len() - 400);
                while !text.is_char_boundary(from) { from += 1; }
                let mut to = from + 1 + rng.below(300);
                while !text.is_char_boundary(to) { to += 1; }
                &text[from..to]
            })
            .collect()
    }
}
