// Tokenizer self-test. Without a model: llama.cpp's Unicode classes, the pre-tokenizer splits of
// a few texts, and the merge order on a tiny vocabulary. With a model (`fastgguf selftest
// model.gguf`): a few fixed texts must give the token ids llama.cpp gives (taken from bitnet.cpp's
// llama-completion --verbose-prompt for Llama 3.2, Qwen2.5 and BitNet b1.58 2B-4T).

use crate::gguf::Gguf;
use crate::selftest::report;
use crate::tokenizer::{pre_split, ucd_class, Pre, Tokenizer};
use std::path::Path;
use std::time::Instant;

/// the words of a text after the pre-tokenizer
fn words(pre: Pre, text: &str) -> Vec<String> {
    let cp: Vec<u32> = text.chars().map(|c| c as u32).collect();
    let k: Vec<u8> = cp.iter().map(|&c| ucd_class(c)).collect();
    let mut s = 0;
    pre_split(pre, &cp, &k)
        .into_iter()
        .map(|e| {
            let w: String = text.chars().skip(s).take(e - s).collect();
            s = e;
            w
        })
        .collect()
}

pub fn test_pretok(fails: &mut i32) {
    // classes: 1 letter, 2 number, 4 punctuation, 8 whitespace
    let cls = [
        ('a', 1u8), ('Z', 1), ('5', 2), (' ', 8), ('\t', 8), ('\n', 8), ('!', 4), ('\'', 4), ('_', 4), ('$', 0), ('`', 0),
        ('+', 0), ('\u{a0}', 8), ('\u{3000}', 8), ('\u{e9}', 1), ('\u{4e2d}', 1), ('\u{b2}', 2), ('\u{662}', 2), ('\u{2014}', 4),
        ('\u{201c}', 4), ('\u{20ac}', 0), ('\u{1f642}', 0), ('\u{301}', 0), ('\u{10ffff}', 0),
    ];
    let bad: Vec<String> = cls.iter().filter(|(c, k)| ucd_class(*c as u32) != *k).map(|(c, _)| format!("U+{:04X}", *c as u32)).collect();
    report("unicode classes", bad.is_empty(), format!("{} code points, wrong: {}", cls.len(), bad.join(" ")), fails);

    let text = "I'M sure  we'll\n\n 123456 x\u{b2}!!\t";
    let cases: [(Pre, &str, &[&str]); 5] = [
        (Pre::Llama3, text, &["I", "'M", " sure", " ", " we", "'ll", "\n\n", " ", "123", "456", " x", "\u{b2}", "!!", "\t"]),
        (Pre::Qwen2, text, &["I", "'M", " sure", " ", " we", "'ll", "\n\n", " ", "1", "2", "3", "4", "5", "6", " x", "\u{b2}", "!!", "\t"]),
        (Pre::Gpt2, text, &["I", "'", "M", " sure", " ", " we", "'ll", "\n\n", " 123456", " x", "\u{b2}", "!!", "\t"]),
        (
            Pre::Default,
            text,
            &["I", "'", "M", " sure", " ", " we", "'", "ll", "\n\n", " ", "123", "456", " x", "\u{b2}", "!!", "\t"],
        ),
        (Pre::Llama3, "a \r\n  b   ", &["a", " \r\n", " ", " b", "   "]),
    ];
    for (pre, t, want) in cases {
        let got = words(pre, t);
        let ok = got == want;
        let detail = if ok { format!("{} words", got.len()) } else { format!("got {got:?}") };
        report(&format!("pre-tokenizer {}", pre.name()), ok, detail, fails);
    }
}

/// merges on a vocabulary of a few letters: the lowest rank first, then the leftmost pair
pub fn test_bpe_merges(fails: &mut i32) {
    let v = |s: &[&str]| s.iter().map(|t| t.as_bytes().to_vec()).collect::<Vec<_>>();
    let vocab = v(&["a", "b", "c", "ab", "bc", "abc", "aa", "aaa", "abcd", "d"]);
    // "b c" before "a b": a + bc, then "a bc"
    let t = Tokenizer::from_vocab(vocab.clone(), &v(&["b c", "a b", "a bc"]), Pre::Gpt2, false);
    let r1 = t.encode("abc", false);
    // "a b" first: ab + c, and no "ab c" merge
    let t = Tokenizer::from_vocab(vocab.clone(), &v(&["a b", "b c", "a bc"]), Pre::Gpt2, false);
    let r2 = t.encode("abc", false);
    // equal ranks: the leftmost pair first → aa + a
    let t = Tokenizer::from_vocab(vocab.clone(), &v(&["a a"]), Pre::Gpt2, false);
    let r3 = t.encode("aaa", false);
    // a whole word that is a token skips the merges only where llama.cpp ignores them (Llama 3)
    let r4 = Tokenizer::from_vocab(vocab.clone(), &v(&["a b"]), Pre::Llama3, true).encode("abcd", false);
    let r5 = Tokenizer::from_vocab(vocab, &v(&["a b"]), Pre::Llama3, false).encode("abcd", false);
    let ok = r1 == [5] && r2 == [3, 2] && r3 == [6, 0] && r4 == [8] && r5 == [3, 2, 9];
    report("BPE merge order", ok, format!("{r1:?} {r2:?} {r3:?} {r4:?} {r5:?}"), fails);
}

/// fixed texts → llama.cpp's ids, for the vocabularies they were taken from
struct RefSet {
    name: &'static str,
    pre: Pre,
    probe: [(i32, &'static [u8]); 2], // tokens that tell the vocabulary apart
    ids: &'static [&'static [i32]; 5],
}

const SETS: [RefSet; 3] = [
    RefSet { name: "Llama 3", pre: Pre::Llama3, probe: [(1380, b" trans"), (3246, b"Trans")], ids: &LLAMA3 },
    RefSet { name: "Qwen2", pre: Pre::Qwen2, probe: [(3167, b"Trans"), (151657, b"<tool_call>")], ids: &QWEN2 },
    // BitNet b1.58 2B-4T: the Llama 3 vocabulary without tokenizer.ggml.pre
    RefSet { name: "BitNet", pre: Pre::Default, probe: [(1380, b" trans"), (3246, b"Trans")], ids: &BITNET },
];

pub fn test_model(path: &Path, fails: &mut i32) {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let tk = match Gguf::open(path).and_then(|g| Tokenizer::load(&g)) {
        Ok(t) => t,
        Err(e) => {
            report(&format!("tokenizer {name}"), false, e, fails);
            return;
        }
    };
    let set = SETS.iter().find(|s| {
        tk.pre() == Some(s.pre) && s.probe.iter().all(|&(id, b)| (id as usize) < tk.tokens.len() && tk.token_bytes(id) == b)
    });
    let Some(set) = set else {
        println!("tokenizer {name}: no reference ids for this vocabulary (pre-tokenizer {:?})", tk.pre().map(|p| p.name()));
        return;
    };
    let labels = ["prose", "code", "numbers", "unicode", "spaces"];
    for (i, text) in TEXTS.iter().enumerate() {
        let got = tk.encode(text, false);
        let want = set.ids[i];
        let ok = got == want;
        let detail = if ok {
            format!("{} tokens = llama.cpp", got.len())
        } else {
            let at = got.iter().zip(want.iter()).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
            format!("{} tokens, llama.cpp {}; first difference at {at}", got.len(), want.len())
        };
        report(&format!("tokens {} {}", set.name, labels[i]), ok, detail, fails);
    }
    // speed: all the texts 30 times over (~4000 tokens)
    let long = TEXTS.join(" ").repeat(30);
    let t0 = Instant::now();
    let n = tk.encode(&long, false).len();
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    report(&format!("tokenize speed {}", set.name), ms < 200.0, format!("{n} tokens in {ms:.1} ms"), fails);
}

/// the fixed texts
pub const TEXTS: [&str; 5] = [
    "Transistors aren't magic: they're switches. I'M sure we'll see 3 of them\u{2014}maybe more! \"Don't\" panic, it's FINE'S end.", // prose
    "fn main() {\n    let x = vec![1, 2, 3]; // <tool_call> here\n\tif x.len() >= 2 && y != \"a\\n\" { return Ok(()); }\n    x.iter().map(|v| v * 2).sum::<i32>()\n}", // code
    "In 2024, 1234567 people paid $3.14 (or 12,345.678\u{20ac}) each; call 555-0199 at 10:30pm. 0.5% of 1e-9 is 3x less than v2.0.1", // numbers
    "Caf\u{e9} na\u{ef}ve \u{2014} \u{201c}quotes\u{201d} \u{2026} \u{65e5}\u{672c}\u{8a9e}\u{306e}\u{30c6}\u{30ad}\u{30b9}\u{30c8}, \u{4e2d}\u{6587}, \u{d55c}\u{ad6d}\u{c5b4}, \u{41f}\u{440}\u{438}\u{432}\u{435}\u{442} \u{43c}\u{438}\u{440}! \u{645}\u{631}\u{62d}\u{628}\u{627} \u{1f642}\u{1f44d}\u{1f3fd} x\u{b2} \u{bd} \u{662}\u{660}\u{662}\u{664} \u{a0}nbsp", // unicode
    "a  b   c\t\td\n\n\ne  \n  f   \r\n g     \n\n   end   ", // spaces
];

const LLAMA3: [&[i32]; 5] = [
    &[ // prose
        3246, 380, 1105, 7784, 956, 11204, 25, 814, 2351, 32267, 13, 358, 28703, 2771, 584, 3358,
        1518, 220, 18, 315, 1124, 2345, 37860, 810, 0, 330, 8161, 956, 1, 22743, 11, 433,
        596, 435, 4069, 13575, 842, 13,
    ],
    &[ // code
        8998, 1925, 368, 341, 262, 1095, 865, 284, 7638, 21362, 16, 11, 220, 17, 11, 220,
        18, 5378, 443, 366, 14506, 13735, 29, 1618, 198, 748, 865, 19970, 368, 2669, 220, 17,
        1024, 379, 976, 330, 64, 1734, 1, 314, 471, 7777, 5175, 1237, 457, 262, 865, 20036,
        1020, 2235, 23236, 85, 91, 348, 353, 220, 17, 570, 1264, 28738, 72, 843, 19485, 92,
    ],
    &[ // numbers
        644, 220, 2366, 19, 11, 220, 4513, 10961, 22, 1274, 7318, 400, 18, 13, 975, 320,
        269, 220, 717, 11, 12901, 13, 17458, 15406, 8, 1855, 26, 1650, 220, 14148, 12, 18089,
        24, 520, 220, 605, 25, 966, 5298, 13, 220, 15, 13, 20, 4, 315, 220, 16,
        68, 12, 24, 374, 220, 18, 87, 2753, 1109, 348, 17, 13, 15, 13, 16,
    ],
    &[ // unicode
        34, 2642, 978, 95980, 588, 2001, 1054, 54382, 863, 4696, 105180, 102158, 16144, 57933, 62903, 71634,
        11, 73958, 17161, 11, 104008, 32179, 11, 80584, 28089, 8341, 115388, 0, 111895, 103645, 28584, 9468,
        239, 235, 9468, 237, 121, 865, 30556, 220, 27154, 220, 110546, 109321, 110546, 124079, 220, 4194,
        5792,
    ],
    &[ // spaces
        64, 220, 293, 256, 272, 197, 2765, 1432, 68, 2355, 220, 282, 20959, 342, 75625, 256,
        842, 262,
    ],
];

const QWEN2: [&[i32]; 5] = [
    &[ // prose
        3167, 380, 1087, 7629, 944, 10963, 25, 807, 2299, 31167, 13, 358, 27603, 2704, 582, 3278,
        1490, 220, 18, 315, 1105, 2293, 36760, 803, 0, 330, 8002, 944, 1, 21975, 11, 432,
        594, 434, 3981, 13272, 835, 13,
    ],
    &[ // code
        8822, 1887, 368, 341, 262, 1077, 856, 284, 7486, 20703, 16, 11, 220, 17, 11, 220,
        18, 5265, 442, 220, 151657, 1588, 198, 743, 856, 19406, 368, 2604, 220, 17, 1009, 379,
        961, 330, 64, 1699, 1, 314, 470, 7622, 5065, 1215, 456, 262, 856, 19471, 1005, 2186,
        22428, 85, 91, 348, 353, 220, 17, 568, 1242, 27638, 72, 18, 17, 18949, 92,
    ],
    &[ // numbers
        641, 220, 17, 15, 17, 19, 11, 220, 16, 17, 18, 19, 20, 21, 22, 1251,
        7171, 400, 18, 13, 16, 19, 320, 269, 220, 16, 17, 11, 18, 19, 20, 13,
        21, 22, 23, 15056, 8, 1817, 26, 1618, 220, 20, 20, 20, 12, 15, 16, 24,
        24, 518, 220, 16, 15, 25, 18, 15, 5187, 13, 220, 15, 13, 20, 4, 315,
        220, 16, 68, 12, 24, 374, 220, 18, 87, 2686, 1091, 348, 17, 13, 15, 13,
        16,
    ],
    &[ // unicode
        34, 2577, 963, 94880, 586, 1959, 1036, 53282, 854, 4593, 75402, 21894, 102819, 15767, 56833, 61803,
        70534, 11, 72858, 16744, 11, 130092, 31079, 11, 79484, 26991, 8178, 137144, 0, 23364, 126860, 124671,
        27484, 144349, 145375, 856, 29456, 220, 26062, 220, 149, 95, 149, 254, 149, 95, 149, 97,
        220, 4102, 5674,
    ],
    &[ // spaces
        64, 220, 293, 256, 272, 197, 2698, 1406, 68, 2303, 220, 282, 20338, 342, 74525, 256,
        835, 262,
    ],
];

const BITNET: [&[i32]; 5] = [
    &[ // prose
        3246, 380, 1105, 7784, 6, 83, 11204, 25, 814, 6, 265, 32267, 13, 358, 6, 44,
        2771, 584, 6, 657, 1518, 220, 18, 315, 1124, 2345, 37860, 810, 0, 220, 1, 8161,
        6, 83, 1, 22743, 11, 433, 6, 82, 435, 4069, 6, 50, 842, 13,
    ],
    &[ // code
        8998, 1925, 368, 220, 90, 198, 262, 1095, 865, 220, 28, 7638, 21362, 16, 11, 220,
        17, 11, 220, 18, 5378, 220, 322, 220, 27, 14506, 62, 6797, 29, 1618, 198, 197,
        333, 865, 13, 2963, 368, 220, 10123, 220, 17, 220, 7827, 379, 220, 5947, 220, 1,
        64, 59, 77, 1, 220, 90, 471, 7777, 5175, 1237, 220, 92, 198, 262, 865, 13,
        2058, 1020, 2235, 23236, 85, 91, 348, 220, 9, 220, 17, 570, 1264, 28738, 72, 843,
        13867, 198, 92,
    ],
    &[ // numbers
        644, 220, 2366, 19, 11, 220, 4513, 10961, 22, 1274, 7318, 220, 3, 18, 13, 975,
        220, 7, 269, 220, 717, 11, 12901, 13, 17458, 15406, 8, 1855, 26, 1650, 220, 14148,
        12, 18089, 24, 520, 220, 605, 25, 966, 5298, 13, 220, 15, 13, 20, 4, 315,
        220, 16, 68, 12, 24, 374, 220, 18, 87, 2753, 1109, 348, 17, 13, 15, 13,
        16,
    ],
    &[ // unicode
        34, 2642, 978, 95980, 588, 220, 2345, 220, 2118, 54382, 863, 220, 1981, 105180, 102158, 16144,
        57933, 62903, 71634, 11, 73958, 17161, 11, 104008, 32179, 11, 80584, 28089, 8341, 115388, 0, 111895,
        103645, 28584, 9468, 239, 235, 9468, 237, 121, 865, 30556, 220, 27154, 220, 110546, 109321, 110546,
        124079, 220, 4194, 5792,
    ],
    &[ // spaces
        64, 220, 293, 256, 272, 197, 197, 67, 271, 198, 68, 2355, 220, 282, 20959, 342,
        75625, 256, 842, 262,
    ],
];
