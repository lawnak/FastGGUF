// Tokenizer — SentencePiece (SPM, greedy longest-prefix match) or GPT-2 BPE (the pre-tokenizer
// split and the merges, as llama.cpp does them), plus the chat templates (role tokens are added by
// id, never matched from text).

use crate::gguf::{Gguf, KvVal};
use crate::ucd::UCD;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tmpl {
    Gemma,
    ChatMl,
    Mistral,
    Llama3,
    Gemma4,
    Bitnet,
}

impl Tmpl {
    pub fn name(self) -> &'static str {
        match self {
            Tmpl::Gemma => "gemma",
            Tmpl::ChatMl => "chatml",
            Tmpl::Mistral => "mistral",
            Tmpl::Llama3 => "llama3",
            Tmpl::Gemma4 => "gemma4",
            Tmpl::Bitnet => "bitnet",
        }
    }
}

const TOKEN_TYPE_CONTROL: i32 = 3;
const TOKEN_TYPE_USER_DEFINED: i32 = 4;

#[derive(Clone)]
pub struct Msg {
    pub role: String,
    pub content: String,
}

/// How a BPE vocabulary cuts text into words before the merges (tokenizer.ggml.pre), with the
/// regexes of llama.cpp's llm_tokenizer_bpe
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pre {
    /// no key or "default": punctuation runs, then the GPT-2 regex, then digit runs, then digits
    /// in threes (BitNet b1.58 2B-4T has no key)
    Default,
    /// 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)
    Gpt2,
    /// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    Llama3,
    /// as Llama3 but one digit at a time (\p{N})
    Qwen2,
}

impl Pre {
    /// the pre-tokenizer for a tokenizer.ggml.pre value, whether whole words that are tokens skip
    /// the merges (llama.cpp's ignore_merges), and whether the name is known
    pub fn from_name(name: Option<&str>) -> (Pre, bool, bool) {
        let Some(n) = name else { return (Pre::Default, false, true) };
        match n {
            "default" => (Pre::Default, false, true),
            "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "pixtral" | "midm-2.0" | "lfm2" | "jina-v5-nano" => {
                (Pre::Llama3, true, true)
            }
            "smaug-bpe" | "dbrx" => (Pre::Llama3, false, true),
            "qwen2" | "deepseek-r1-qwen" | "kormo" | "f2llmv2" | "megrez" | "stablelm2" => (Pre::Qwen2, false, true),
            "gpt-2" | "phi-2" | "jina-es" | "jina-de" | "gigachat" | "jina-v2-es" | "jina-v2-de" | "a.x-4.0" | "mellum"
            | "modern-bert" | "jina-v1-en" | "jina-v2-code" | "roberta-bpe" | "exaone4" | "mpt" | "olmo" | "jais"
            | "trillion" => (Pre::Gpt2, false, true),
            _ => (Pre::Default, false, false),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Pre::Default => "default",
            Pre::Gpt2 => "gpt2",
            Pre::Llama3 => "llama3",
            Pre::Qwen2 => "qwen2",
        }
    }
}

/// a hasher for the token map and the merge table, 8 bytes per step (SipHash makes loading the
/// ~280k merges of Llama 3 markedly slower)
#[derive(Default)]
pub struct FastHasher(u64);

impl Hasher for FastHasher {
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.write_u64(u64::from_le_bytes(c.try_into().unwrap()));
        }
        let r = chunks.remainder();
        if !r.is_empty() {
            let mut b = [0u8; 8];
            b[..r.len()].copy_from_slice(r);
            self.write_u64(u64::from_le_bytes(b));
        }
    }
    fn write_u64(&mut self, v: u64) {
        let x = (v ^ self.0) as u128 * 0x9E37_79B9_7F4A_7C15u128;
        self.0 = (x as u64) ^ ((x >> 64) as u64);
    }
    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

/// GPT-2 BPE: the merges and the pre-tokenizer. The symbols of a word are token ids.
struct Bpe {
    pre: Pre,
    ignore_merges: bool,
    /// (left symbol << 32 | right symbol) → (rank << 32 | merged symbol); the first rank wins
    merges: FastMap<u64, u64>,
    byte_sym: [u32; 256], // byte → the token of its GPT-2 character (NONE: no such token)
    /// USER_DEFINED tokens, longest first: llama.cpp matches them in the text before anything else
    /// (unlike control tokens, even without special-token parsing)
    user: Vec<(Vec<u8>, i32)>,
}

/// code point classes, from llama.cpp's Unicode table
const K_L: u8 = 1; // \p{L}
const K_N: u8 = 2; // \p{N}
const K_P: u8 = 4; // \p{P}
const K_WS: u8 = 8; // \s
const K_IN: u8 = 16; // inside the piece being split (llama.cpp: flags != 0)
const OUT: u32 = u32::MAX;
const NONE: u32 = u32::MAX; // a byte without a token

/// the class bits of a code point
pub fn ucd_class(cp: u32) -> u8 {
    let i = UCD.partition_point(|&e| e >> 8 <= cp);
    (UCD[i - 1] & 0xFF) as u8
}

/// pieces of a text being cut: each split adds the end of every new piece to `out`
struct Cut<'a> {
    prev: usize,
    out: &'a mut Vec<usize>,
}

impl Cut<'_> {
    fn add(&mut self, end: usize) -> usize {
        let len = end - self.prev;
        if len > 0 {
            self.out.push(end);
        }
        self.prev = end;
        len
    }
}

fn is_rn(c: u32) -> bool {
    c == '\r' as u32 || c == '\n' as u32
}

fn ascii_lower(c: u32) -> u32 {
    if (b'A' as u32..=b'Z' as u32).contains(&c) {
        c + 32
    } else {
        c
    }
}

/// llama.cpp's unicode_regex_split_custom_gpt2 on cp[ini..end]
fn split_gpt2(cp: &[u32], k: &[u8], ini: usize, end: usize, out: &mut Vec<usize>) {
    let cpt = |p: usize| if p < end { cp[p] } else { OUT };
    let fl = |p: usize| if p < end { k[p] | K_IN } else { 0 };
    let mut cut = Cut { prev: ini, out };
    let mut pos = ini;
    while pos < end {
        let c = cp[pos];
        let f = fl(pos);
        // 's|'t|'re|'ve|'m|'ll|'d
        if c == '\'' as u32 && pos + 1 < end {
            let n1 = cpt(pos + 1);
            if [b's', b't', b'm', b'd'].iter().any(|&x| n1 == x as u32) {
                pos += cut.add(pos + 2);
                continue;
            }
            if pos + 2 < end {
                let n2 = cpt(pos + 2);
                let pair = |a: u8, b: u8| n1 == a as u32 && n2 == b as u32;
                if pair(b'r', b'e') || pair(b'v', b'e') || pair(b'l', b'l') {
                    pos += cut.add(pos + 3);
                    continue;
                }
            }
        }
        let sp = (c == ' ' as u32) as usize;
        let mut f2 = if sp == 1 { fl(pos + 1) } else { f };
        // <space>?\p{L}+ | <space>?\p{N}+ | <space>?[^\s\p{L}\p{N}]+
        let run = if f2 & K_L != 0 {
            Some(K_L)
        } else if f2 & K_N != 0 {
            Some(K_N)
        } else if f2 & (K_WS | K_L | K_N) == 0 && f2 != 0 {
            None
        } else {
            Some(0)
        };
        if run != Some(0) {
            pos += sp;
            let inside = |f: u8| match run {
                Some(class) => f & class != 0,
                None => f & (K_WS | K_L | K_N) == 0 && f != 0,
            };
            while inside(f2) {
                pos += 1;
                f2 = fl(pos);
            }
            cut.add(pos);
            continue;
        }
        let mut nws = 0;
        while fl(pos + nws) & K_WS != 0 {
            nws += 1;
        }
        // \s+(?!\S)
        if nws > 1 && cpt(pos + nws) != OUT {
            pos += nws - 1;
            cut.add(pos);
            continue;
        }
        // \s+
        if nws > 0 {
            pos += nws;
            cut.add(pos);
            continue;
        }
        pos += 1;
        cut.add(pos);
    }
}

/// llama.cpp's unicode_regex_split_custom_llama3 (digits = 3) and _qwen2 (digits = 1) on cp[ini..end]
fn split_llama3(cp: &[u32], k: &[u8], ini: usize, end: usize, digits: usize, out: &mut Vec<usize>) {
    let cpt = |p: usize| if p < end { cp[p] } else { OUT };
    let fl = |p: usize| if p < end { k[p] | K_IN } else { 0 };
    let mut cut = Cut { prev: ini, out };
    let mut pos = ini;
    while pos < end {
        let c = cp[pos];
        let f = fl(pos);
        // (?i:'s|'t|'re|'ve|'m|'ll|'d)  (no code point above ASCII lowercases to these letters)
        if c == '\'' as u32 && pos + 1 < end {
            let n1 = ascii_lower(cpt(pos + 1));
            if [b's', b't', b'm', b'd'].iter().any(|&x| n1 == x as u32) {
                pos += cut.add(pos + 2);
                continue;
            }
            if pos + 2 < end {
                let n2 = ascii_lower(cpt(pos + 2));
                let pair = |a: u8, b: u8| n1 == a as u32 && n2 == b as u32;
                if pair(b'r', b'e') || pair(b'v', b'e') || pair(b'l', b'l') {
                    pos += cut.add(pos + 3);
                    continue;
                }
            }
        }
        // [^\r\n\p{L}\p{N}]?\p{L}+
        if !(is_rn(c) || f & K_N != 0) && (f & K_L != 0 || fl(pos + 1) & K_L != 0) {
            pos += 1;
            while fl(pos) & K_L != 0 {
                pos += 1;
            }
            cut.add(pos);
            continue;
        }
        // \p{N}{1,3} or \p{N}
        if f & K_N != 0 {
            let mut first = pos;
            while fl(pos) & K_N != 0 {
                pos += 1;
                if pos - first >= digits {
                    cut.add(pos);
                    first = pos;
                }
            }
            cut.add(pos);
            continue;
        }
        // <space>?[^\s\p{L}\p{N}]+[\r\n]*
        let sp = (c == ' ' as u32) as usize;
        let mut f2 = if sp == 1 { fl(pos + 1) } else { f };
        if f2 & (K_WS | K_L | K_N) == 0 && f != 0 {
            pos += sp;
            while f2 & (K_WS | K_L | K_N) == 0 && f2 != 0 {
                pos += 1;
                f2 = fl(pos);
            }
            while is_rn(cpt(pos)) {
                pos += 1;
            }
            cut.add(pos);
            continue;
        }
        let (mut nws, mut last_rn) = (0, 0);
        while fl(pos + nws) & K_WS != 0 {
            if is_rn(cpt(pos + nws)) {
                last_rn = pos + nws + 1;
            }
            nws += 1;
        }
        // \s*[\r\n]+
        if last_rn > 0 {
            pos = last_rn;
            cut.add(pos);
            continue;
        }
        // \s+(?!\S)
        if nws > 1 && cpt(pos + nws) != OUT {
            pos += nws - 1;
            cut.add(pos);
            continue;
        }
        // \s+
        if nws > 0 {
            pos += nws;
            cut.add(pos);
            continue;
        }
        pos += 1;
        cut.add(pos);
    }
}

/// a regex of the form `[class]+` through std::regex: the runs of the class and the text between
/// them each become a piece
fn split_runs(ini: usize, end: usize, inside: impl Fn(usize) -> bool, out: &mut Vec<usize>) {
    let mut i = ini;
    while i < end {
        let v = inside(i);
        let mut j = i + 1;
        while j < end && inside(j) == v {
            j += 1;
        }
        out.push(j);
        i = j;
    }
}

/// `[0-9][0-9][0-9]` through std::regex: every three ASCII digits from the left are a piece
fn split_three_digits(cp: &[u32], ini: usize, end: usize, out: &mut Vec<usize>) {
    let digit = |p: usize| (b'0' as u32..=b'9' as u32).contains(&cp[p]);
    let (mut i, mut last) = (ini, ini);
    while i + 3 <= end {
        if digit(i) && digit(i + 1) && digit(i + 2) {
            if i > last {
                out.push(i);
            }
            out.push(i + 3);
            i += 3;
            last = i;
        } else {
            i += 1;
        }
    }
    if last < end {
        out.push(end);
    }
}

/// applies one split to every piece (ends = the end of each piece)
fn each_piece(ends: &[usize], mut split: impl FnMut(usize, usize, &mut Vec<usize>)) -> Vec<usize> {
    let mut out = Vec::with_capacity(ends.len() * 2);
    let mut s = 0;
    for &e in ends {
        split(s, e, &mut out);
        s = e;
    }
    out
}

/// cuts code points into the words llama.cpp's unicode_regex_split gives (k = their classes);
/// returns the end of each word
pub fn pre_split(pre: Pre, cp: &[u32], k: &[u8]) -> Vec<usize> {
    let whole = [cp.len()];
    match pre {
        Pre::Gpt2 => each_piece(&whole, |s, e, o| split_gpt2(cp, k, s, e, o)),
        Pre::Llama3 => each_piece(&whole, |s, e, o| split_llama3(cp, k, s, e, 3, o)),
        Pre::Qwen2 => each_piece(&whole, |s, e, o| split_llama3(cp, k, s, e, 1, o)),
        Pre::Default => {
            // [\p{P}\$\+<=>\^~\|]+ : ASCII punctuation and symbols except the backtick; above
            // ASCII the punctuation class (llama.cpp's "collapsed" text keeps ASCII as it is)
            let punct = |i: usize| {
                let c = cp[i];
                if c < 0x80 {
                    c > 0x20 && c != 0x60 && c != 0x7F && !(c as u8).is_ascii_alphanumeric()
                } else {
                    k[i] & (K_P | K_WS) == K_P
                }
            };
            let a = each_piece(&whole, |s, e, o| split_runs(s, e, punct, o));
            let b = each_piece(&a, |s, e, o| split_gpt2(cp, k, s, e, o));
            // \p{N}+
            let num = |i: usize| {
                let c = cp[i];
                if c < 0x80 {
                    (c as u8).is_ascii_digit()
                } else {
                    k[i] & (K_N | K_WS) == K_N
                }
            };
            let c = each_piece(&b, |s, e, o| split_runs(s, e, num, o));
            each_piece(&c, |s, e, o| split_three_digits(cp, s, e, o))
        }
    }
}

/// scratch space of one BPE word
#[derive(Default)]
struct Word {
    sym: Vec<u32>,
    len: Vec<u32>, // bytes; 0 = merged into the symbol on its left
    next: Vec<i32>,
    prev: Vec<i32>,
    /// (rank, left, right, left symbol, right symbol): lowest rank first, then leftmost, as in
    /// llama.cpp's queue; an entry is stale once either side has changed
    heap: BinaryHeap<Reverse<(u32, u32, u32, u32, u32)>>,
    mapped: Vec<u8>,
}

pub struct Tokenizer {
    pub tokens: Vec<Vec<u8>>,
    map: FastMap<Box<[u8]>, i32>,
    pub bos_id: i32,
    pub stop_ids: Vec<i32>,
    byte_tok: [i32; 256], // SPM: <0xXX> → id (or -1)
    pub is_bpe: bool,     // GPT-2 BPE (Qwen, Llama 3) or SentencePiece (Gemma, Mistral)
    pub add_bos: bool,
    pub tmpl: Tmpl,
    ttype: Vec<i32>,
    byte_cp: [u16; 256], // BPE: byte → codepoint (GPT-2 map)
    cp_byte: [i16; 512], // BPE: codepoint → byte (or -1)
    bpe: Option<Bpe>,    // BPE with tokenizer.ggml.merges (without them: greedy longest match)
}

/// the first position of needle (not empty) in hay
fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.len() > hay.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

fn parse_byte_token(s: &[u8]) -> Option<u8> {
    // "<0xXX>"
    if s.len() == 6 && s.starts_with(b"<0x") && s[5] == b'>' {
        let h = std::str::from_utf8(&s[3..5]).ok()?;
        return u8::from_str_radix(h, 16).ok();
    }
    None
}

/// first UTF-8 code point of s and its length in bytes (a broken byte counts as one)
fn utf8_decode(s: &[u8]) -> (u32, usize) {
    let c = s[0];
    let cont = |i: usize| s.get(i).is_some_and(|b| b & 0xC0 == 0x80);
    if c < 0x80 {
        (c as u32, 1)
    } else if c >> 5 == 6 && cont(1) {
        (((c & 0x1F) as u32) << 6 | (s[1] & 0x3F) as u32, 2)
    } else if c >> 4 == 14 && cont(1) && cont(2) {
        (((c & 0x0F) as u32) << 12 | ((s[1] & 0x3F) as u32) << 6 | (s[2] & 0x3F) as u32, 3)
    } else if c >> 3 == 30 && cont(1) && cont(2) && cont(3) {
        (
            ((c & 0x07) as u32) << 18 | ((s[1] & 0x3F) as u32) << 12 | ((s[2] & 0x3F) as u32) << 6 | (s[3] & 0x3F) as u32,
            4,
        )
    } else {
        (c as u32, 1)
    }
}

impl Tokenizer {
    pub fn load(g: &Gguf) -> Result<Tokenizer, String> {
        let tokens = match g.kv("tokenizer.ggml.tokens") {
            Some(KvVal::StrArr(v)) => v.clone(),
            _ => return Err("tokenizer.ggml.tokens not found".into()),
        };
        let is_bpe = g.str("tokenizer.ggml.model") == Some("gpt2");
        let ttype = match g.kv("tokenizer.ggml.token_type") {
            Some(KvVal::IntArr(v)) => v.clone(),
            _ => Vec::new(),
        };
        let mut map = FastMap::with_capacity_and_hasher(tokens.len(), Default::default());
        for (i, t) in tokens.iter().enumerate() {
            // with duplicates the lowest id wins, like the C hash map
            map.entry(t.clone().into_boxed_slice()).or_insert(i as i32);
        }
        let mut t = Tokenizer {
            tokens,
            map,
            bos_id: -1,
            stop_ids: Vec::new(),
            byte_tok: [-1; 256],
            is_bpe,
            add_bos: false,
            tmpl: Tmpl::Mistral,
            ttype,
            byte_cp: [0; 256],
            cp_byte: [-1; 512],
            bpe: None,
        };
        if is_bpe {
            // GPT-2 map: printable bytes stay as they are, the rest move to 256+
            let mut n = 0u16;
            for b in 0..256usize {
                let keep = (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
                let cp = if keep {
                    b as u16
                } else {
                    n += 1;
                    255 + n
                };
                t.byte_cp[b] = cp;
                t.cp_byte[cp as usize] = b as i16;
            }
            if let Some(KvVal::StrArr(merges)) = g.kv("tokenizer.ggml.merges") {
                let (pre, ignore_merges, known) = Pre::from_name(g.str("tokenizer.ggml.pre"));
                if !known {
                    println!(
                        "[Tokenizer] unknown pre-tokenizer '{}': splitting words like 'default'",
                        g.str("tokenizer.ggml.pre").unwrap_or("")
                    );
                }
                t.bpe = Some(t.build_bpe(merges, pre, ignore_merges));
            }
        }

        t.bos_id = g.num("tokenizer.ggml.bos_token_id", -1.0) as i32;
        if t.bos_id < 0 {
            t.bos_id = t.lookup(b"<bos>");
        }
        t.add_bos = g.num("tokenizer.ggml.add_bos_token", if is_bpe { 0.0 } else { 1.0 }) != 0.0;
        if t.bos_id < 0 {
            t.add_bos = false;
        }

        let eos = g.num("tokenizer.ggml.eos_token_id", -1.0) as i32;
        if eos >= 0 {
            t.stop_ids.push(eos); // from metadata: always accepted
        }
        for name in ["<eos>", "<end_of_turn>", "<turn|>", "<|im_end|>", "<|eot_id|>", "<|endoftext|>", "</s>"] {
            let id = t.lookup(name.as_bytes());
            t.add_stop(id);
        }

        if !is_bpe {
            for (i, s) in t.tokens.iter().enumerate() {
                if let Some(b) = parse_byte_token(s) {
                    t.byte_tok[b as usize] = i as i32;
                }
            }
        }

        // the chat template: from tokenizer.chat_template first, then from the vocabulary
        let cts = g.str("tokenizer.chat_template").unwrap_or("");
        let has = |s: &str| cts.contains(s);
        // BitNet b1.58 has the Llama 3 vocabulary but not its header template (the GGUF's
        // template text is a placeholder with "BITNETAssistant")
        let bitnet = has("BITNET") || g.str("general.architecture").is_some_and(|a| a.starts_with("bitnet"));
        t.tmpl = if bitnet {
            Tmpl::Bitnet
        } else if has("<|turn>") {
            Tmpl::Gemma4
        } else if has("<start_of_turn>") {
            Tmpl::Gemma
        } else if has("<|im_start|>") {
            Tmpl::ChatMl
        } else if has("<|start_header_id|>") {
            Tmpl::Llama3
        } else if has("[INST]") {
            Tmpl::Mistral
        } else if t.lookup(b"<|turn>") >= 0 {
            Tmpl::Gemma4
        } else if t.lookup(b"<start_of_turn>") >= 0 {
            Tmpl::Gemma
        } else if t.lookup(b"<|im_start|>") >= 0 {
            Tmpl::ChatMl
        } else if t.lookup(b"<|start_header_id|>") >= 0 {
            Tmpl::Llama3
        } else if t.lookup(b"[INST]") >= 0 {
            Tmpl::Mistral
        } else {
            let arch = g.str("general.architecture").unwrap_or("");
            if arch.starts_with("gemma") {
                Tmpl::Gemma
            } else if arch.starts_with("qwen") {
                Tmpl::ChatMl
            } else {
                Tmpl::Mistral
            }
        };
        // the Llama 3 template always starts with <|begin_of_text|>; many files do not set add_bos_token
        if t.tmpl == Tmpl::Llama3 && t.bos_id >= 0 && g.kv("tokenizer.ggml.add_bos_token").is_none() {
            t.add_bos = true;
        }

        let stops: Vec<String> = t.stop_ids.iter().map(|i| i.to_string()).collect();
        let kind = match &t.bpe {
            Some(b) => format!("BPE {}, {} merges", b.pre.name(), b.merges.len()),
            None if is_bpe => "BPE, no merges: longest match".into(),
            None => "SPM".into(),
        };
        println!(
            "[Tokenizer] {} tokens ({kind}), template={}, bos={} add_bos={}, stops={} ",
            t.tokens.len(),
            t.tmpl.name(),
            t.bos_id,
            t.add_bos as i32,
            stops.join(" ")
        );
        Ok(t)
    }

    /// an empty tokenizer (self-test of the sampler)
    pub fn empty() -> Tokenizer {
        Tokenizer {
            tokens: Vec::new(),
            map: FastMap::default(),
            bos_id: -1,
            stop_ids: Vec::new(),
            byte_tok: [-1; 256],
            is_bpe: false,
            add_bos: false,
            tmpl: Tmpl::Mistral,
            ttype: Vec::new(),
            byte_cp: [0; 256],
            cp_byte: [-1; 512],
            bpe: None,
        }
    }

    /// a GPT-2 BPE tokenizer from a vocabulary and its merges, with nothing else (self-test)
    pub fn from_vocab(tokens: Vec<Vec<u8>>, merges: &[Vec<u8>], pre: Pre, ignore_merges: bool) -> Tokenizer {
        let mut t = Tokenizer::empty();
        t.is_bpe = true;
        for (i, s) in tokens.iter().enumerate() {
            t.map.entry(s.clone().into_boxed_slice()).or_insert(i as i32);
        }
        t.tokens = tokens;
        let mut n = 0u16;
        for b in 0..256usize {
            let keep = (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
            let cp = if keep {
                b as u16
            } else {
                n += 1;
                255 + n
            };
            t.byte_cp[b] = cp;
            t.cp_byte[cp as usize] = b as i16;
        }
        t.bpe = Some(t.build_bpe(merges, pre, ignore_merges));
        t
    }

    /// the text of a byte as a BPE character (GPT-2 map), appended to out
    fn push_mapped(&self, b: u8, out: &mut Vec<u8>) {
        let cp = self.byte_cp[b as usize] as u32;
        if cp < 0x80 {
            out.push(cp as u8);
        } else {
            out.push((0xC0 | (cp >> 6)) as u8);
            out.push((0x80 | (cp & 0x3F)) as u8);
        }
    }

    /// the merge table: "left right" strings → pairs of symbols, ranked by their order
    fn build_bpe(&self, merges: &[Vec<u8>], pre: Pre, ignore_merges: bool) -> Bpe {
        let mut byte_sym = [NONE; 256];
        let mut buf = Vec::with_capacity(64);
        for (b, s) in byte_sym.iter_mut().enumerate() {
            buf.clear();
            self.push_mapped(b as u8, &mut buf);
            let id = self.lookup(&buf);
            if id >= 0 {
                *s = id as u32;
            }
        }
        // a merge whose sides or result are not tokens is left out (Hugging Face refuses such
        // files); so is one that would make a control token
        // the lookups on all cores (they wait on memory more than they compute), then the table
        // in rank order: the first rank of a pair wins
        use rayon::prelude::*;
        let pairs: Vec<Option<(u64, u64)>> = merges
            .par_iter()
            .enumerate()
            .map_init(Vec::new, |buf, (rank, m)| {
                // llama.cpp splits at the first space after the first byte
                let p = m.iter().skip(1).position(|&c| c == b' ')? + 1;
                let (a, b) = (&m[..p], &m[p + 1..]);
                buf.clear();
                buf.extend_from_slice(a);
                buf.extend_from_slice(b);
                let (la, lb, r) = (self.lookup(a), self.lookup(b), self.lookup(buf));
                if la < 0 || lb < 0 || r < 0 || self.is_control(r) {
                    return None;
                }
                Some(((la as u64) << 32 | lb as u64, (rank as u64) << 32 | r as u64))
            })
            .collect();
        let mut table: FastMap<u64, u64> = FastMap::default();
        table.reserve(merges.len());
        let mut skipped = 0;
        for p in pairs {
            match p {
                Some((k, v)) => {
                    table.entry(k).or_insert(v);
                }
                None => skipped += 1,
            }
        }
        if skipped > 0 {
            println!("[Tokenizer] {skipped} merges name strings that are not tokens: left out");
        }
        let mut user: Vec<(Vec<u8>, i32)> = (0..self.tokens.len())
            .filter(|&i| self.ttype.get(i) == Some(&TOKEN_TYPE_USER_DEFINED) && std::str::from_utf8(&self.tokens[i]).is_ok_and(|s| !s.is_empty()))
            .map(|i| (self.tokens[i].clone(), i as i32))
            .collect();
        user.sort_by_key(|(s, _)| Reverse(s.len()));
        Bpe { pre, ignore_merges, merges: table, byte_sym, user }
    }

    /// the pre-tokenizer of a BPE vocabulary with merges
    pub fn pre(&self) -> Option<Pre> {
        self.bpe.as_ref().map(|b| b.pre)
    }

    pub fn lookup(&self, s: &[u8]) -> i32 {
        self.map.get(s).copied().unwrap_or(-1)
    }

    fn is_control(&self, id: i32) -> bool {
        id >= 0 && (id as usize) < self.ttype.len() && self.ttype[id as usize] == TOKEN_TYPE_CONTROL
    }

    fn add_stop(&mut self, id: i32) {
        if id < 0 {
            return;
        }
        // a token found by text lookup counts only if it is CONTROL — otherwise it may be ordinary text
        if (id as usize) < self.ttype.len() && self.ttype[id as usize] != TOKEN_TYPE_CONTROL {
            return;
        }
        if !self.stop_ids.contains(&id) && self.stop_ids.len() < 8 {
            self.stop_ids.push(id);
        }
    }

    pub fn is_stop(&self, id: i32) -> bool {
        self.stop_ids.contains(&id)
    }

    /// text → token ids. BPE: llama.cpp's way (user-defined tokens, the pre-tokenizer split, the
    /// merges by rank). SPM and BPE files without merges: greedy longest match. Control tokens
    /// never come from text: the template adds them by id, otherwise the user could break the
    /// template by typing them.
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<i32> {
        let Some(bpe) = &self.bpe else { return self.encode_greedy(text, add_bos) };
        let mut ids = Vec::with_capacity(text.len() / 3 + 2);
        if add_bos && self.bos_id >= 0 {
            ids.push(self.bos_id);
        }
        let mut w = Word::default();
        // user-defined tokens first: each splits the pieces of text it occurs in (longest first)
        let src = text.as_bytes();
        let mut frags: Vec<(usize, usize, i32)> = vec![(0, src.len(), -1)]; // (start, end, token or -1)
        for (s, id) in &bpe.user {
            if !frags.iter().any(|&(a, b, t)| t < 0 && find(&src[a..b], s).is_some()) {
                continue;
            }
            let mut next = Vec::with_capacity(frags.len() + 2);
            for &(a, b, t) in &frags {
                if t >= 0 {
                    next.push((a, b, t));
                    continue;
                }
                let mut a = a;
                while let Some(p) = find(&src[a..b], s) {
                    if p > 0 {
                        next.push((a, a + p, -1));
                    }
                    next.push((a + p, a + p + s.len(), *id));
                    a += p + s.len();
                }
                if a < b {
                    next.push((a, b, -1));
                }
            }
            frags = next;
        }
        for (a, b, t) in frags {
            if t >= 0 {
                ids.push(t);
            } else {
                // whole tokens on both sides: the cuts fall between characters
                self.encode_words(bpe, &text[a..b], &mut ids, &mut w);
            }
        }
        ids
    }

    /// pre-tokenizer split, then each word through the merges
    fn encode_words(&self, bpe: &Bpe, text: &str, ids: &mut Vec<i32>, w: &mut Word) {
        let n = text.chars().count();
        let (mut cp, mut k, mut off) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n + 1));
        for (i, c) in text.char_indices() {
            cp.push(c as u32);
            k.push(ucd_class(c as u32));
            off.push(i);
        }
        off.push(text.len());
        let mut s = 0;
        for e in pre_split(bpe.pre, &cp, &k) {
            self.bpe_word(bpe, &text.as_bytes()[off[s]..off[e]], ids, w);
            s = e;
        }
    }

    /// one word: its bytes as GPT-2 characters, merged pair by pair, lowest rank first
    fn bpe_word(&self, bpe: &Bpe, word: &[u8], ids: &mut Vec<i32>, w: &mut Word) {
        if word.is_empty() {
            return;
        }
        if bpe.ignore_merges {
            // Llama 3: a word that is a token as a whole is that token
            w.mapped.clear();
            for &b in word {
                self.push_mapped(b, &mut w.mapped);
            }
            let id = self.lookup(&w.mapped);
            if id >= 0 && !self.is_control(id) {
                ids.push(id);
                return;
            }
        }
        let n = word.len();
        w.sym.clear();
        w.len.clear();
        w.prev.clear();
        w.next.clear();
        w.heap.clear();
        for (i, &b) in word.iter().enumerate() {
            w.sym.push(bpe.byte_sym[b as usize]);
            w.len.push(1);
            w.prev.push(i as i32 - 1);
            w.next.push(if i + 1 < n { i as i32 + 1 } else { -1 });
        }
        let pair = |w: &mut Word, a: i32, b: i32| {
            if a < 0 || b < 0 {
                return;
            }
            // (NONE never has a merge: no token has that id)
            let (sa, sb) = (w.sym[a as usize], w.sym[b as usize]);
            if let Some(&v) = bpe.merges.get(&((sa as u64) << 32 | sb as u64)) {
                w.heap.push(Reverse(((v >> 32) as u32, a as u32, b as u32, sa, sb)));
            }
        };
        for i in 1..n as i32 {
            pair(w, i - 1, i);
        }
        while let Some(Reverse((_, a, b, sa, sb))) = w.heap.pop() {
            let (a, b) = (a as usize, b as usize);
            if w.len[a] == 0 || w.len[b] == 0 || w.sym[a] != sa || w.sym[b] != sb || w.next[a] != b as i32 {
                continue; // stale: a side was merged since
            }
            let v = bpe.merges[&((sa as u64) << 32 | sb as u64)];
            w.sym[a] = v as u32;
            w.len[a] += w.len[b];
            w.len[b] = 0;
            let nb = w.next[b];
            w.next[a] = nb;
            if nb >= 0 {
                w.prev[nb as usize] = a as i32;
            }
            let pa = w.prev[a];
            pair(w, pa, a as i32);
            pair(w, a as i32, nb);
        }
        let mut i = 0i32;
        while i >= 0 {
            // a byte whose character is not a token gives nothing, as in llama.cpp
            if w.sym[i as usize] != NONE {
                ids.push(w.sym[i as usize] as i32);
            }
            i = w.next[i as usize];
        }
    }

    /// SPM: space → U+2581, BPE without merges: the GPT-2 byte → code point map; then greedy
    /// longest match
    fn encode_greedy(&self, text: &str, add_bos: bool) -> Vec<i32> {
        let src = text.as_bytes();
        let mut buf = Vec::with_capacity(src.len() * 3);
        if self.is_bpe {
            for &c in src {
                let cp = self.byte_cp[c as usize] as u32;
                if cp < 0x80 {
                    buf.push(cp as u8);
                } else {
                    buf.push((0xC0 | (cp >> 6)) as u8);
                    buf.push((0x80 | (cp & 0x3F)) as u8);
                }
            }
        } else {
            for &c in src {
                if c == b' ' {
                    buf.extend_from_slice(&[0xE2, 0x96, 0x81]);
                } else {
                    buf.push(c);
                }
            }
        }
        let mut ids = Vec::with_capacity(buf.len() + 2);
        if add_bos && self.bos_id >= 0 {
            ids.push(self.bos_id);
        }
        let mut i = 0;
        while i < buf.len() {
            let max_l = (buf.len() - i).min(64);
            let mut found = None;
            for l in (1..=max_l).rev() {
                let id = self.lookup(&buf[i..i + l]);
                // control tokens never come from text: the template adds them by id, otherwise
                // the user could break the template by typing them
                if id >= 0 && !self.is_control(id) {
                    found = Some((id, l));
                    break;
                }
            }
            match found {
                Some((id, l)) => {
                    ids.push(id);
                    i += l;
                }
                None if self.is_bpe => i += if buf[i] >= 0xC0 { 2 } else { 1 },
                None => {
                    let b = self.byte_tok[buf[i] as usize];
                    if b >= 0 {
                        ids.push(b);
                    }
                    i += 1;
                }
            }
        }
        ids
    }

    fn push_text(&self, out: &mut Vec<i32>, a: &str, b: &str) {
        if a.is_empty() && b.is_empty() {
            return;
        }
        out.extend(self.encode(&format!("{a}{b}"), false));
    }

    /// special token by name: by id when the vocabulary has it, otherwise as text
    fn push_special(&self, out: &mut Vec<i32>, name: &str) {
        let id = self.lookup(name.as_bytes());
        if id >= 0 {
            out.push(id);
        } else {
            self.push_text(out, name, "");
        }
    }

    /// encodes the conversation with the model's template and opens the assistant turn.
    /// close_prev: first close the model's previous reply (console mode: the stop token that
    /// ended it was never passed through the model)
    pub fn encode_chat(&self, msgs: &[Msg], add_bos: bool, close_prev: bool) -> Vec<i32> {
        let mut b = Vec::new();
        if add_bos && self.bos_id >= 0 {
            b.push(self.bos_id);
        }
        match self.tmpl {
            Tmpl::ChatMl => {
                if close_prev {
                    self.push_special(&mut b, "<|im_end|>");
                    self.push_text(&mut b, "\n", "");
                }
                for m in msgs {
                    let role: String = m.role.chars().take(15).collect();
                    self.push_special(&mut b, "<|im_start|>");
                    self.push_text(&mut b, &format!("{role}\n"), &m.content);
                    self.push_special(&mut b, "<|im_end|>");
                    self.push_text(&mut b, "\n", "");
                }
                self.push_special(&mut b, "<|im_start|>");
                self.push_text(&mut b, "assistant\n", "");
            }
            Tmpl::Llama3 => {
                if close_prev {
                    self.push_special(&mut b, "<|eot_id|>");
                }
                for m in msgs {
                    self.push_special(&mut b, "<|start_header_id|>");
                    self.push_text(&mut b, &m.role, "");
                    self.push_special(&mut b, "<|end_header_id|>");
                    self.push_text(&mut b, "\n\n", &m.content);
                    self.push_special(&mut b, "<|eot_id|>");
                }
                self.push_special(&mut b, "<|start_header_id|>");
                self.push_text(&mut b, "assistant", "");
                self.push_special(&mut b, "<|end_header_id|>");
                self.push_text(&mut b, "\n\n", "");
            }
            Tmpl::Bitnet => {
                // the 2B-4T model card / tokenizer_config: "Role: content<|eot_id|>" for every
                // message, then "Assistant: "
                if close_prev {
                    self.push_special(&mut b, "<|eot_id|>");
                }
                for m in msgs {
                    let role = match m.role.as_str() {
                        "system" => "System: ",
                        "assistant" => "Assistant: ",
                        _ => "User: ",
                    };
                    self.push_text(&mut b, role, m.content.trim());
                    self.push_special(&mut b, "<|eot_id|>");
                }
                self.push_text(&mut b, "Assistant: ", "");
            }
            Tmpl::Mistral => {
                if close_prev {
                    self.push_special(&mut b, "</s>");
                }
                // system is merged into the first user message that follows
                let mut sys: Option<&str> = None;
                for m in msgs {
                    if m.role == "system" {
                        sys = Some(&m.content);
                        continue;
                    }
                    if m.role == "assistant" {
                        self.push_text(&mut b, " ", &m.content);
                        self.push_special(&mut b, "</s>");
                    } else {
                        self.push_special(&mut b, "[INST]");
                        if let Some(s) = sys.take() {
                            self.push_text(&mut b, " ", s);
                            self.push_text(&mut b, "\n\n", &m.content);
                        } else {
                            self.push_text(&mut b, " ", &m.content);
                        }
                        self.push_text(&mut b, " ", "");
                        self.push_special(&mut b, "[/INST]");
                    }
                }
            }
            Tmpl::Gemma4 => {
                if close_prev {
                    self.push_special(&mut b, "<turn|>");
                    self.push_text(&mut b, "\n", "");
                }
                for m in msgs {
                    let role = match m.role.as_str() {
                        "assistant" => "model\n",
                        "system" => "system\n",
                        _ => "user\n",
                    };
                    self.push_special(&mut b, "<|turn>");
                    self.push_text(&mut b, role, &m.content);
                    self.push_special(&mut b, "<turn|>");
                    self.push_text(&mut b, "\n", "");
                }
                self.push_special(&mut b, "<|turn>");
                self.push_text(&mut b, "model\n", "");
            }
            Tmpl::Gemma => {
                // no separate system role: it becomes a user turn
                if close_prev {
                    self.push_special(&mut b, "<end_of_turn>");
                    self.push_text(&mut b, "\n", "");
                }
                for m in msgs {
                    let role = if m.role == "assistant" { "model\n" } else { "user\n" };
                    self.push_special(&mut b, "<start_of_turn>");
                    self.push_text(&mut b, role, &m.content);
                    self.push_special(&mut b, "<end_of_turn>");
                    self.push_text(&mut b, "\n", "");
                }
                self.push_special(&mut b, "<start_of_turn>");
                self.push_text(&mut b, "model\n", "");
            }
        }
        b
    }

    /// next user turn in console mode; the first turn (pos 0) starts with BOS, later ones close the previous reply
    pub fn encode_turn(&self, msg: &str, pos: usize) -> Vec<i32> {
        let one = [Msg { role: "user".into(), content: msg.into() }];
        self.encode_chat(&one, pos == 0 && self.add_bos, pos > 0)
    }

    /// a non-printing control token? (token_type CONTROL or the special-token shape)
    fn is_special(&self, id: i32) -> bool {
        if self.is_control(id) {
            return true;
        }
        let w = &self.tokens[id as usize];
        let n = w.len();
        if self.is_bpe {
            n >= 4 && w[0] == b'<' && w[1] == b'|' && w[n - 2] == b'|' && w[n - 1] == b'>'
        } else {
            n >= 2 && w[0] == b'<' && w[n - 1] == b'>'
        }
    }

    /// the bytes a token stands for (empty for control tokens)
    pub fn token_bytes(&self, id: i32) -> Vec<u8> {
        if id < 0 || id as usize >= self.tokens.len() {
            return Vec::new();
        }
        let w = &self.tokens[id as usize];
        if !self.is_bpe {
            if let Some(b) = parse_byte_token(w) {
                return vec![b];
            }
        }
        if self.is_special(id) {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(w.len());
        if self.is_bpe {
            // every mapped code point goes back to its original byte
            let mut i = 0;
            while i < w.len() {
                let (cp, l) = utf8_decode(&w[i..]);
                if cp < 512 && self.cp_byte[cp as usize] >= 0 {
                    out.push(self.cp_byte[cp as usize] as u8);
                } else {
                    out.extend_from_slice(&w[i..i + l]);
                }
                i += l;
            }
            return out;
        }
        let mut i = 0;
        while i < w.len() {
            // U+2581 (E2 96 81) → space
            if i + 2 < w.len() && w[i] == 0xE2 && w[i + 1] == 0x96 && w[i + 2] == 0x81 {
                out.push(b' ');
                i += 3;
            } else {
                out.push(w[i]);
                i += 1;
            }
        }
        out
    }
}

/// Streams token bytes to stdout. Byte tokens (and BPE tokens) can split one character (e.g.
/// Arabic) across several tokens, so an incomplete UTF-8 sequence is held back until it is whole.
pub struct Utf8Out {
    pend: Vec<u8>,
    need: usize,
}

impl Utf8Out {
    pub fn new() -> Self {
        Utf8Out { pend: Vec::with_capacity(4), need: 0 }
    }

    /// bytes ready to print after adding these
    pub fn push(&mut self, bytes: &[u8], out: &mut Vec<u8>) {
        for &c in bytes {
            if self.need > 0 {
                if c & 0xC0 == 0x80 {
                    self.pend.push(c);
                    if self.pend.len() == self.need {
                        out.append(&mut self.pend);
                        self.need = 0;
                    }
                    continue;
                }
                // broken sequence: print it as it is and go on
                out.append(&mut self.pend);
                self.need = 0;
            }
            let need = if c & 0xE0 == 0xC0 {
                2
            } else if c & 0xF0 == 0xE0 {
                3
            } else if c & 0xF8 == 0xF0 {
                4
            } else {
                0
            };
            if need > 0 {
                self.pend.push(c);
                self.need = need;
            } else {
                out.push(c);
            }
        }
    }

    pub fn flush(&mut self, out: &mut Vec<u8>) {
        out.append(&mut self.pend);
        self.need = 0;
    }
}

impl Default for Utf8Out {
    fn default() -> Self {
        Self::new()
    }
}
