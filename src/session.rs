//! Token-exact mirror of the engine's KV cache for one conversation.
//!
//! The KV cache is the expensive state of a chat: refilling it costs seconds per hundred
//! tokens on a CPU. `Session` records which tokens the cache holds, turn by turn, so that
//!
//! - a new turn prefills only the new user message, never the history;
//! - reasoning (`<think>…</think>`) is cut out of the cache in place once a reply is done,
//!   as the chat template drops it from history anyway;
//! - at the context limit the oldest turns are evicted from the cache in place (a context
//!   shift), or the cache grows when memory allows, instead of refilling what is kept.
//!
//! The engine is reached only through [`KvStore`], so the policy is tested without a model.

use anyhow::Result;
use serde::{Deserialize, Serialize};

/// Free slots kept beyond `max_new` so the reply's closing tokens always fit.
const RESERVE_MARGIN: usize = 8;
/// Context sizes are multiples of this many tokens.
pub const CTX_STEP: usize = 256;
/// A reply shorter than this is refilled exactly next turn instead of being kept from a
/// cache that saw the removed reasoning: the refill costs about two seconds at most.
const EXACT_REFILL_BELOW: usize = 48;
/// A cut this short is an empty reasoning block (the no-think prefill), which the answer
/// did not build on: it is always removed in place.
const EMPTY_THINK_MAX: usize = 8;

/// The KV cache operations the session policy needs.
pub trait KvStore {
    fn capacity(&self) -> usize;
    /// Drop cached tokens `[start, end)` and shift everything after them down.
    fn remove_range(&mut self, start: usize, end: usize) -> Result<()>;
    /// Change the capacity, keeping the cached tokens. Returns the new capacity.
    fn resize(&mut self, new_ctx: usize) -> Result<usize>;
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct Turn {
    tokens: Vec<i32>,
    assistant: bool,
}

/// What `prepare` did to make the turn fit.
#[derive(Debug, Clone, PartialEq)]
pub enum Notice {
    Grew { from: usize, to: usize },
    Evicted { turns: usize, tokens: usize },
}

#[derive(Debug)]
pub enum TurnError {
    /// The new message alone does not fit the context, even with all history evicted.
    TooLong { needed: usize, capacity: usize },
    Kv(anyhow::Error),
}

impl std::fmt::Display for TurnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooLong { needed, capacity } => write!(
                f,
                "Message needs {needed} tokens with room for the reply, but the context holds {capacity}. Shorten it or raise the context with /ctx."
            ),
            Self::Kv(e) => write!(f, "KV cache error: {e}"),
        }
    }
}

/// Everything `prepare` needs to know about the turn being submitted.
pub struct TurnRequest<'a> {
    /// Conversation identity: changes whenever history was edited other than by appending.
    pub epoch: u64,
    /// The whole conversation as encoded turns `(tokens, is_assistant)`; the last one is
    /// the new user message. Only read in full when the cache cannot be extended.
    pub turn_count: usize,
    pub encode_turn: &'a dyn Fn(usize) -> (Vec<i32>, bool),
    pub head: &'a [i32],
    pub assistant_open: &'a [i32],
    pub assistant_close: &'a [i32],
    pub max_new: usize,
    /// Largest capacity the cache may grow to now (0 or the current capacity = no growth).
    pub grow_limit: usize,
}

/// The prompt to hand to the engine: `prompt[..prefix_keep]` is already cached.
#[derive(Debug)]
pub struct Prepared {
    pub prompt: Vec<i32>,
    pub prefix_keep: usize,
    pub notices: Vec<Notice>,
}

/// Token ids that delimit reasoning, and which tokens are blank (whitespace only).
pub struct ThinkTokens<'a> {
    pub open: i32,
    pub close: i32,
    pub is_blank: &'a dyn Fn(i32) -> bool,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Session {
    epoch: u64,
    /// Conversation turns this mirror accounts for, evicted ones included.
    synced_turns: usize,
    head: Vec<i32>,
    turns: Vec<Turn>,
    /// The cache holds exactly the first `kv_len` tokens of `head + turns`.
    kv_len: usize,
    /// The last turn is a reply that still lacks its closing tokens.
    reply_open: bool,
    /// False until a turn has been prepared, and after anything that desynchronised the cache.
    live: bool,
}

impl Session {
    /// Forget everything: the cache was cleared or belongs to another model.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// The cache content is unknown (an engine error): refill from scratch next turn.
    pub fn invalidate(&mut self) {
        self.live = false;
        self.kv_len = 0;
    }

    /// The cache was resized; `kv_used` tokens survived.
    pub fn after_resize(&mut self, kv_used: usize) {
        self.kv_len = self.kv_len.min(kv_used);
    }

    /// Rebind a session restored from disk: `kv_used` is what a KV snapshot restored (0 if none).
    pub fn restored(mut self, epoch: u64, kv_used: usize) -> Self {
        self.epoch = epoch;
        if kv_used != self.kv_len {
            self.kv_len = 0;
        }
        self
    }

    pub fn kv_len(&self) -> usize {
        self.kv_len
    }

    fn flat_len(&self) -> usize {
        self.head.len() + self.turns.iter().map(|t| t.tokens.len()).sum::<usize>()
    }

    fn flat(&self) -> Vec<i32> {
        let mut out = Vec::with_capacity(self.flat_len());
        out.extend_from_slice(&self.head);
        for t in &self.turns {
            out.extend_from_slice(&t.tokens);
        }
        out
    }

    /// Make the new turn fit and return the prompt for the engine.
    ///
    /// Nothing is changed (session or cache) when this returns `TooLong`.
    pub fn prepare(&mut self, kv: &mut dyn KvStore, req: &TurnRequest) -> Result<Prepared, TurnError> {
        let appendable = self.live
            && self.epoch == req.epoch
            && self.synced_turns.checked_add(1) == Some(req.turn_count)
            && self.head == req.head;

        let mut turns: Vec<Turn> = if appendable {
            let mut turns = self.turns.clone();
            if self.reply_open
                && let Some(last) = turns.last_mut()
            {
                last.tokens.extend_from_slice(req.assistant_close);
            }
            let (tokens, assistant) = (req.encode_turn)(req.turn_count - 1);
            turns.push(Turn { tokens, assistant });
            turns
        } else {
            (0..req.turn_count)
                .map(|i| {
                    let (tokens, assistant) = (req.encode_turn)(i);
                    Turn { tokens, assistant }
                })
                .collect()
        };

        // Plan first, with no side effects: growth, then eviction of the oldest turns.
        let fixed = req.head.len() + req.assistant_open.len() + req.max_new + RESERVE_MARGIN;
        let mut total = fixed + turns.iter().map(|t| t.tokens.len()).sum::<usize>();
        let old_cap = kv.capacity();
        let mut cap = old_cap;
        if total > cap && req.grow_limit > cap {
            let want = total.max(cap + cap / 2).div_ceil(CTX_STEP) * CTX_STEP;
            cap = want.min(req.grow_limit);
        }
        let mut evict = 0usize;
        let mut evicted_tokens = 0usize;
        if total > cap {
            let target = cap - cap / 8;
            let last = turns.len().saturating_sub(1);
            while evict < last && total > target {
                total -= turns[evict].tokens.len();
                evicted_tokens += turns[evict].tokens.len();
                evict += 1;
            }
            // Kept history starts with a user turn, as the chat format expects.
            while evict < last && turns[evict].assistant {
                total -= turns[evict].tokens.len();
                evicted_tokens += turns[evict].tokens.len();
                evict += 1;
            }
            if total > cap {
                return Err(TurnError::TooLong { needed: total, capacity: cap });
            }
        }

        // Apply.
        let mut notices = Vec::new();
        if cap != old_cap {
            let got = kv.resize(cap).map_err(TurnError::Kv)?;
            if got < cap {
                return Err(TurnError::Kv(anyhow::anyhow!("context grew to {got} tokens instead of {cap}")));
            }
            notices.push(Notice::Grew { from: old_cap, to: got });
        }
        let mut kv_len = if appendable { self.kv_len } else { 0 };
        if evict > 0 {
            if appendable {
                let start = req.head.len();
                let cached_end = (start + evicted_tokens).min(kv_len);
                if cached_end > start {
                    if let Err(e) = kv.remove_range(start, cached_end) {
                        self.invalidate();
                        return Err(TurnError::Kv(e));
                    }
                    kv_len -= cached_end - start;
                }
            }
            turns.drain(..evict);
            notices.push(Notice::Evicted { turns: evict, tokens: evicted_tokens });
        }

        let mut prompt = Vec::with_capacity(total);
        prompt.extend_from_slice(req.head);
        for t in &turns {
            prompt.extend_from_slice(&t.tokens);
        }
        prompt.extend_from_slice(req.assistant_open);

        if !appendable && self.live {
            // History was edited (regenerate, load): reuse whatever prefix still matches.
            let old = self.flat();
            kv_len = old[..self.kv_len.min(old.len())]
                .iter()
                .zip(&prompt)
                .take_while(|(a, b)| a == b)
                .count();
        }

        // The engine must forward at least one token to have logits to sample from.
        let prefix_keep = kv_len.min(prompt.len() - 1);

        self.epoch = req.epoch;
        self.synced_turns = req.turn_count;
        self.head = req.head.to_vec();
        self.turns = turns;
        // A matching prefix can reach into the reply opener, which is not part of the turns.
        self.kv_len = prefix_keep.min(prompt.len() - req.assistant_open.len());
        self.reply_open = false;
        self.live = true;
        Ok(Prepared { prompt, prefix_keep, notices })
    }

    /// Record the reply the engine produced for `prepared`.
    ///
    /// `kv_used` is the engine's cache fill after generation; `generated` are the emitted
    /// tokens, of which the last may not have been forwarded into the cache yet. With
    /// `think`, reasoning is cut from the mirror and from the cache. Returns whether a
    /// reply turn was recorded (false when nothing was generated).
    pub fn record_reply(
        &mut self,
        kv: &mut dyn KvStore,
        prepared: &Prepared,
        assistant_open: &[i32],
        kv_used: usize,
        generated: &[i32],
        think: Option<&ThinkTokens>,
        canonical: Option<(Vec<i32>, bool)>,
    ) -> Result<bool> {
        let prompt_len = prepared.prompt.len();
        let reply_start = prompt_len - assistant_open.len();
        if generated.is_empty() || kv_used < prompt_len {
            // Stopped during prefill, or before the first token: no reply turn.
            let keep = kv_used.min(reply_start);
            self.kv_len = kv_used;
            self.remove_cached(kv, keep, kv_used)?;
            return Ok(false);
        }
        if kv_used > prompt_len + generated.len() {
            self.invalidate();
            anyhow::bail!("engine reports {kv_used} cached tokens, more than the {} it was given", prompt_len + generated.len());
        }

        let mut reply = Vec::with_capacity(assistant_open.len() + generated.len());
        reply.extend_from_slice(assistant_open);
        reply.extend_from_slice(generated);
        self.kv_len = kv_used;

        let mut reply_open = true;
        if let Some((canonical, open)) = canonical {
            reply_open = open;
            let shared = reply.iter().zip(&canonical).take_while(|(a, b)| a == b).count();
            // If canonicalization needs only an in-place deletion, retain a long answer.
            // Otherwise refill the changed suffix on the next turn, including any new tokens.
            let deletion = reply.len().saturating_sub(canonical.len());
            let rest = reply.get(shared + deletion..);
            let can_cut = deletion > 0 && rest == Some(&canonical[shared..])
                && (deletion <= EMPTY_THINK_MAX || self.kv_len.saturating_sub(reply_start + shared + deletion) >= EXACT_REFILL_BELOW);
            let end = if can_cut { reply_start + shared + deletion } else { self.kv_len };
            self.remove_cached(kv, reply_start + shared, end)?;
            reply = canonical;
        } else if let Some(think) = think
            && let Some((a, b)) = think_cut(&reply, assistant_open.len(), think)
        {
            let (cut_start, cut_end) = (reply_start + a, reply_start + b);
            let cached_answer = self.kv_len.saturating_sub(cut_end);
            let end = if cached_answer < EXACT_REFILL_BELOW && b - a > EMPTY_THINK_MAX {
                // Short answer: drop it from the cache too and refill it exactly next turn.
                self.kv_len
            } else { cut_end };
            // The final generated token may not be cached; remove_cached clamps to the fill.
            self.remove_cached(kv, cut_start, end)?;
            reply.drain(a..b);
        }

        self.turns.push(Turn { tokens: reply, assistant: true });
        self.reply_open = reply_open;
        self.synced_turns += 1;
        Ok(true)
    }

    fn remove_cached(&mut self, kv: &mut dyn KvStore, start: usize, end: usize) -> Result<()> {
        let end = end.min(self.kv_len);
        if start < end {
            if let Err(e) = kv.remove_range(start, end) {
                self.invalidate();
                return Err(e);
            }
            self.kv_len -= end - start;
        }
        Ok(())
    }

    /// Evict the oldest turns until at most `keep_tokens` remain. Returns (turns, tokens) dropped.
    pub fn trim_to(&mut self, kv: &mut dyn KvStore, keep_tokens: usize) -> Result<(usize, usize)> {
        // Cut only where a user turn begins, so no reply is left without its question.
        let total = self.flat_len();
        let (mut evict, mut dropped) = (0usize, 0usize);
        let mut passed = 0usize;
        for (i, turn) in self.turns.iter().enumerate() {
            if i > 0 && !turn.assistant {
                (evict, dropped) = (i, passed);
                if total - passed <= keep_tokens {
                    break;
                }
            }
            passed += turn.tokens.len();
        }
        if evict == 0 || total <= keep_tokens {
            return Ok((0, 0));
        }
        let start = self.head.len();
        let cached_end = (start + dropped).min(self.kv_len);
        if cached_end > start {
            if let Err(e) = kv.remove_range(start, cached_end) {
                self.invalidate();
                return Err(e);
            }
            self.kv_len -= cached_end - start;
        }
        self.turns.drain(..evict);
        Ok((evict, dropped))
    }
}

/// The token range of `reply` to cut so no reasoning stays in history, mirroring what the
/// chat template does with text: a `<think>…</think>` block and the blank tokens after it,
/// everything up to an orphan `</think>`, or an unfinished `<think>…` to the end.
fn think_cut(reply: &[i32], content_start: usize, think: &ThinkTokens) -> Option<(usize, usize)> {
    let open = reply.iter().position(|&t| t == think.open);
    let close = reply.iter().position(|&t| t == think.close);
    let (start, mut end) = match (open, close) {
        (Some(a), Some(c)) if a < c => (a, c + 1),
        (_, Some(c)) => (content_start.min(c), c + 1),
        (Some(a), None) => return Some((a, reply.len())),
        (None, None) => return None,
    };
    while end < reply.len() && (think.is_blank)(reply[end]) {
        end += 1;
    }
    Some((start, end))
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEAD: [i32; 1] = [1];
    const OPEN: [i32; 2] = [90, 91];
    const CLOSE: [i32; 1] = [92];
    const THINK_OPEN: i32 = 70;
    const THINK_CLOSE: i32 = 71;
    const BLANK: i32 = 72;

    /// A stand-in engine: holds the cached tokens and applies the same operations.
    struct MockKv {
        tokens: Vec<i32>,
        cap: usize,
        removals: usize,
        fail_remove: bool,
    }

    impl MockKv {
        fn new(cap: usize) -> Self {
            Self { tokens: Vec::new(), cap, removals: 0, fail_remove: false }
        }

        /// What the engine does: keep the prefix, prefill the rest, forward all but the
        /// last generated token. Returns how many tokens had to be prefilled.
        fn generate(&mut self, p: &Prepared, generated: &[i32]) -> usize {
            assert!(p.prefix_keep <= self.tokens.len(), "prefix beyond the cache");
            assert_eq!(&self.tokens[..p.prefix_keep], &p.prompt[..p.prefix_keep], "kept prefix must match the cache");
            let forwarded = generated.len().saturating_sub(1);
            assert!(p.prompt.len() + forwarded <= self.cap, "prompt overflows the context");
            self.tokens = p.prompt.clone();
            self.tokens.extend_from_slice(&generated[..forwarded]);
            p.prompt.len() - p.prefix_keep
        }
    }

    impl KvStore for MockKv {
        fn capacity(&self) -> usize {
            self.cap
        }
        fn remove_range(&mut self, start: usize, end: usize) -> Result<()> {
            if self.fail_remove {
                anyhow::bail!("remove failed");
            }
            assert!(start <= end && end <= self.tokens.len());
            self.tokens.drain(start..end);
            self.removals += 1;
            Ok(())
        }
        fn resize(&mut self, new_ctx: usize) -> Result<usize> {
            self.tokens.truncate(new_ctx);
            self.cap = new_ctx;
            Ok(new_ctx)
        }
    }

    struct Chat {
        session: Session,
        kv: MockKv,
        /// The conversation as the UI holds it: (tokens, is_assistant).
        turns: Vec<(Vec<i32>, bool)>,
        epoch: u64,
        max_new: usize,
        grow_limit: usize,
    }

    impl Chat {
        fn new(cap: usize) -> Self {
            Self { session: Session::default(), kv: MockKv::new(cap), turns: Vec::new(), epoch: 1, max_new: 80, grow_limit: 0 }
        }

        fn prepare(&mut self, user: Vec<i32>) -> Result<Prepared, TurnError> {
            self.turns.push((user, false));
            let turns = self.turns.clone();
            let encode = move |i: usize| turns[i].clone();
            let req = TurnRequest {
                epoch: self.epoch,
                turn_count: self.turns.len(),
                encode_turn: &encode,
                head: &HEAD,
                assistant_open: &OPEN,
                assistant_close: &CLOSE,
                max_new: self.max_new,
                grow_limit: self.grow_limit,
            };
            let res = self.session.prepare(&mut self.kv, &req);
            if res.is_err() {
                self.turns.pop();
            }
            res
        }

        /// One full turn. Returns the number of tokens the engine had to prefill.
        fn turn(&mut self, user: Vec<i32>, generated: &[i32]) -> usize {
            self.try_turn(user, generated).expect("turn fits")
        }

        /// A turn, or `None` when the message does not fit the context.
        fn try_turn(&mut self, user: Vec<i32>, generated: &[i32]) -> Option<usize> {
            let p = self.prepare(user).ok()?;
            let prefilled = self.kv.generate(&p, generated);
            let think = ThinkTokens { open: THINK_OPEN, close: THINK_CLOSE, is_blank: &|t| t == BLANK };
            let used = self.kv.tokens.len();
            let recorded = self.session.record_reply(&mut self.kv, &p, &OPEN, used, generated, Some(&think), None).unwrap();
            if recorded {
                // The UI stores the reply text with reasoning stripped, closed like any turn.
                let mut text: Vec<i32> = OPEN.to_vec();
                text.extend(strip_think(generated));
                text.extend_from_slice(&CLOSE);
                self.turns.push((text, true));
            }
            self.check();
            Some(prefilled)
        }

        fn check(&self) {
            let flat = self.session.flat();
            let n = self.session.kv_len();
            assert_eq!(n, self.kv.tokens.len(), "mirror and engine must have the same length");
            assert!(n <= flat.len());
            assert_eq!(&self.kv.tokens[..n], &flat[..n], "mirror must equal the cache");
        }
    }

    fn strip_think(generated: &[i32]) -> Vec<i32> {
        match generated.iter().position(|&t| t == THINK_CLOSE) {
            Some(c) => generated[c + 1..].iter().copied().skip_while(|&t| t == BLANK).collect(),
            None if generated.contains(&THINK_OPEN) => Vec::new(),
            None => generated.to_vec(),
        }
    }

    fn user(seed: i32, len: usize) -> Vec<i32> {
        (0..len as i32).map(|i| 1000 + seed * 100 + i).collect()
    }

    fn answer(seed: i32, think: usize, len: usize) -> Vec<i32> {
        let mut g = vec![THINK_OPEN];
        g.extend((0..think as i32).map(|i| 5000 + seed * 100 + i));
        g.extend([THINK_CLOSE, BLANK]);
        g.extend((0..len as i32).map(|i| 3000 + seed * 100 + i));
        g
    }

    #[test]
    fn later_turns_prefill_only_the_new_message() {
        let mut chat = Chat::new(4096);
        let first = chat.turn(user(1, 10), &answer(1, 30, 60));
        assert_eq!(first, HEAD.len() + 10 + OPEN.len());
        // Reasoning is cut from the cache in place: next turn prefills only the unforwarded
        // last reply token, the close, the new message and the reply opener.
        let second = chat.turn(user(2, 12), &answer(2, 30, 60));
        assert_eq!(second, 1 + CLOSE.len() + 12 + OPEN.len());
        assert_eq!(chat.kv.removals, 2, "one in-place cut per reply");
        // History holds no reasoning tokens.
        let flat = chat.session.flat();
        assert!(!flat.contains(&THINK_OPEN) && !flat.contains(&THINK_CLOSE) && !flat.contains(&5000));
    }

    #[test]
    fn short_answers_are_refilled_exactly_instead_of_kept() {
        let mut chat = Chat::new(4096);
        chat.turn(user(1, 10), &answer(1, 30, 5));
        assert_eq!(chat.kv.removals, 1);
        let second = chat.turn(user(2, 10), &answer(2, 30, 5));
        // The first reply's opener stays cached; its answer is prefilled again.
        assert_eq!(second, 5 + CLOSE.len() + 10 + OPEN.len());
    }

    #[test]
    fn canonical_history_keeps_empty_think_from_both_generation_modes() {
        let mut chat = Chat::new(1024);
        let closed = [90, 91, THINK_OPEN, BLANK, BLANK, THINK_CLOSE, BLANK, 900, 901];
        for generated in [&closed[OPEN.len()..], &[THINK_OPEN, BLANK, 500, THINK_CLOSE, BLANK, 900, 901][..]] {
            let p = chat.prepare(user(1, 10)).unwrap();
            chat.kv.generate(&p, generated);
            let used = chat.kv.tokens.len();
            assert!(chat.session.record_reply(&mut chat.kv, &p, &OPEN, used, generated, None, Some((closed.to_vec(), true))).unwrap());
            assert_eq!(chat.session.turns.last().unwrap().tokens, closed);
            assert_eq!(chat.kv.tokens.len(), p.prompt.len() + if generated.contains(&500) { 2 } else { 6 });
            chat.turns.push(([closed.as_slice(), &CLOSE].concat(), true));
            chat.check();
        }
    }

    #[test]
    fn empty_reasoning_block_is_removed_in_place_even_before_a_short_answer() {
        let mut chat = Chat::new(4096);
        chat.turn(user(1, 10), &answer(1, 2, 5));
        assert_eq!(chat.kv.removals, 1);
        let second = chat.turn(user(2, 10), &answer(2, 2, 5));
        assert_eq!(second, 1 + CLOSE.len() + 10 + OPEN.len());
    }

    #[test]
    fn full_context_evicts_oldest_turns_in_place_without_refilling_history() {
        let mut chat = Chat::new(512);
        let mut worst = 0;
        for i in 0..40 {
            let prefilled = chat.turn(user(i, 20), &answer(i, 10, 60));
            if i > 0 {
                worst = worst.max(prefilled);
            }
            assert!(chat.kv.tokens.len() <= 512);
        }
        // Never more than a new message's worth of prefill, however long the chat runs.
        assert!(worst <= 1 + CLOSE.len() + 20 + OPEN.len(), "prefilled {worst}");
        assert!(chat.session.turns.len() < 80, "old turns were evicted");
        assert!(!chat.session.turns[0].assistant, "kept history starts with a user turn");
        assert_eq!(chat.session.synced_turns, 80);
    }

    #[test]
    fn grows_before_evicting_when_allowed() {
        let mut chat = Chat::new(256);
        chat.grow_limit = 1024;
        for i in 0..6 {
            chat.turn(user(i, 20), &answer(i, 10, 60));
        }
        assert!(chat.kv.cap > 256 && chat.kv.cap <= 1024 && chat.kv.cap % CTX_STEP == 0);
        assert_eq!(chat.session.turns.len(), 12, "nothing evicted while growth was possible");
    }

    #[test]
    fn oversized_message_is_rejected_without_side_effects() {
        let mut chat = Chat::new(256);
        chat.turn(user(1, 10), &answer(1, 5, 60));
        let before = (chat.session.flat(), chat.session.kv_len(), chat.kv.tokens.clone());
        let err = chat.prepare(user(2, 400)).unwrap_err();
        assert!(matches!(err, TurnError::TooLong { capacity: 256, .. }));
        assert_eq!(before, (chat.session.flat(), chat.session.kv_len(), chat.kv.tokens.clone()));
        // The conversation carries on normally afterwards.
        let next = chat.turn(user(3, 10), &answer(3, 5, 60));
        assert_eq!(next, 1 + CLOSE.len() + 10 + OPEN.len());
    }

    #[test]
    fn edited_history_reuses_the_matching_prefix() {
        let mut chat = Chat::new(4096);
        chat.turn(user(1, 10), &answer(1, 0, 60));
        chat.turn(user(2, 10), &answer(2, 0, 60));
        // Regenerate: drop the last reply and its question, ask again in a new epoch.
        chat.turns.truncate(2);
        chat.epoch += 1;
        let prefilled = chat.turn(user(2, 10), &answer(9, 0, 60));
        // The same question is still cached in full: only the last prompt token is forwarded again.
        assert_eq!(prefilled, 1);
    }

    #[test]
    fn failed_removal_after_an_empty_generation_invalidates_the_mirror() {
        let mut chat = Chat::new(4096);
        chat.turn(user(1, 10), &answer(1, 0, 60));
        // The whole prompt was prefilled, then the reply ended before its first token.
        let p = chat.prepare(user(2, 10)).unwrap();
        chat.kv.tokens = p.prompt.clone();
        chat.kv.fail_remove = true;
        let used = chat.kv.tokens.len();
        assert!(chat.session.record_reply(&mut chat.kv, &p, &OPEN, used, &[], None, None).is_err());
        // The cache still holds the reply opener, so the mirror must not claim it was cut.
        assert_eq!(chat.session.kv_len(), 0);
        chat.kv.fail_remove = false;
        chat.kv.tokens.clear();
        chat.turns.push((vec![1], true));
        assert_eq!(chat.prepare(user(3, 10)).unwrap().prefix_keep, 0);
    }

    #[test]
    fn stop_during_prefill_and_engine_errors_keep_the_mirror_safe() {
        let mut chat = Chat::new(4096);
        chat.turn(user(1, 10), &answer(1, 0, 60));
        // Cancelled halfway through prefill: the cache holds only part of the prompt.
        let p = chat.prepare(user(2, 30)).unwrap();
        let half = p.prefix_keep + 10;
        chat.kv.tokens = p.prompt[..half].to_vec();
        assert!(!chat.session.record_reply(&mut chat.kv, &p, &OPEN, half, &[], None, None).unwrap());
        chat.check();
        assert_eq!(chat.session.kv_len(), half);
        // The next message continues from the partial prefill.
        chat.turn(user(3, 10), &answer(3, 0, 60));

        // A failing cache operation invalidates the mirror: full refill, still correct.
        chat.kv.fail_remove = true;
        let p = chat.prepare(user(4, 10)).unwrap();
        chat.kv.generate(&p, &answer(4, 30, 60));
        let think = ThinkTokens { open: THINK_OPEN, close: THINK_CLOSE, is_blank: &|t| t == BLANK };
        let used = chat.kv.tokens.len();
        assert!(chat.session.record_reply(&mut chat.kv, &p, &OPEN, used, &answer(4, 30, 60), Some(&think), None).is_err());
        assert_eq!(chat.session.kv_len(), 0);
        chat.kv.fail_remove = false;
        chat.turns.push((vec![1], true));
        let p = chat.prepare(user(5, 10)).unwrap();
        assert_eq!(p.prefix_keep, 0);
    }

    /// Long random conversations with every operation the app has (replies with and without
    /// reasoning, stops, regeneration, /clear, /ctx resize and trim, engine failures, small
    /// contexts with and without growth): the mirror must equal the cache after each step and
    /// the engine's preconditions must hold. A failing seed is printed.
    #[test]
    fn random_conversations_keep_the_mirror_equal_to_the_cache() {
        for seed in 1..=40u64 {
            let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            let mut next = |n: u64| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng % n
            };
            let mut chat = Chat::new(256 * (1 + next(3) as usize));
            chat.grow_limit = if next(2) == 0 { 0 } else { 1280 };
            for step in 0..120 {
                let what = format!("seed {seed} step {step}");
                let (user_len, think_len, answer_len) = (1 + next(120) as usize, next(30) as usize, next(40) as usize);
                match next(100) {
                    0..=69 => {
                        let generated = match next(6) {
                            0 => answer(step, think_len, answer_len),
                            1 => vec![THINK_OPEN, 5000, 5001],
                            2 => Vec::new(),
                            3 => vec![3000 + step],
                            _ => answer(step, think_len / 2, answer_len),
                        };
                        // An empty reply is a stop before the first token: the cache holds the prompt only.
                        if generated.is_empty() {
                            if let Ok(p) = chat.prepare(user(step, user_len)) {
                                chat.kv.generate(&p, &[]);
                                let used = chat.kv.tokens.len();
                                assert!(!chat.session.record_reply(&mut chat.kv, &p, &OPEN, used, &[], None, None).unwrap(), "{what}");
                                chat.check();
                            }
                        } else {
                            chat.try_turn(user(step, user_len), &generated);
                        }
                    }
                    70..=77 => {
                        let keep = next(400) as usize;
                        chat.session.trim_to(&mut chat.kv, keep).unwrap();
                        chat.check();
                    }
                    78..=85 => {
                        let cap = 256 * (1 + next(5) as usize);
                        chat.kv.resize(cap).unwrap();
                        chat.session.after_resize(chat.kv.tokens.len());
                        chat.check();
                    }
                    86..=93 => {
                        // Regenerate: the last exchange is dropped and asked again in a new epoch.
                        let keep = chat.turns.len().saturating_sub(2);
                        chat.turns.truncate(keep);
                        chat.epoch += 1;
                        chat.try_turn(user(step, user_len), &answer(step, think_len, answer_len));
                    }
                    94..=96 => {
                        chat.turns.clear();
                        chat.epoch += 1;
                        chat.session.reset();
                        chat.kv.tokens.clear();
                    }
                    _ => {
                        chat.session.invalidate();
                        chat.kv.tokens.clear();
                    }
                }
                assert!(chat.kv.tokens.len() <= chat.kv.cap, "{what}: cache overflows its capacity");
            }
        }
    }

    #[test]
    fn think_cut_matches_text_pruning_cases() {
        let think = ThinkTokens { open: THINK_OPEN, close: THINK_CLOSE, is_blank: &|t| t == BLANK };
        // block + trailing blanks
        assert_eq!(think_cut(&[9, 70, 5, 71, 72, 72, 3], 1, &think), Some((1, 6)));
        // orphan close: everything from the content start
        assert_eq!(think_cut(&[9, 5, 5, 71, 3], 1, &think), Some((1, 4)));
        // unfinished reasoning runs to the end
        assert_eq!(think_cut(&[9, 70, 5, 5], 1, &think), Some((1, 4)));
        assert_eq!(think_cut(&[9, 3, 3], 1, &think), None);
    }

    #[test]
    fn trim_and_restore() {
        let mut chat = Chat::new(4096);
        for i in 0..6 {
            chat.turn(user(i, 20), &answer(i, 0, 60));
        }
        let before = chat.session.flat_len();
        let (turns, tokens) = chat.session.trim_to(&mut chat.kv, before / 2).unwrap();
        assert!(turns >= 2 && tokens > 0);
        chat.check();
        assert!(chat.session.flat_len() <= before / 2);
        assert!(!chat.session.turns[0].assistant);
        // Asking for less than the newest exchange keeps that exchange whole.
        chat.session.trim_to(&mut chat.kv, 0).unwrap();
        chat.check();
        assert_eq!(chat.session.turns.len(), 2);
        assert!(!chat.session.turns[0].assistant && chat.session.turns[1].assistant);

        // Round trip through disk; a snapshot of another size is not trusted.
        let json = serde_json::to_string(&chat.session).unwrap();
        let kv_len = chat.session.kv_len();
        let same: Session = serde_json::from_str::<Session>(&json).unwrap().restored(7, kv_len);
        assert_eq!(same.kv_len(), kv_len);
        assert_eq!(same.flat(), chat.session.flat());
        let stale: Session = serde_json::from_str::<Session>(&json).unwrap().restored(7, kv_len - 1);
        assert_eq!(stale.kv_len(), 0);
    }
}
