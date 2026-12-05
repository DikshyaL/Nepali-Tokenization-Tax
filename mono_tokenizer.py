"""Monolingual tokenizers for the Nepali Tokenization Tax project (Experiment 2).

Experiment 1 trained ONE multilingual tokenizer (English + Hindi + Nepali) and varied the
Nepali share. Experiment 2 asks the opposite question: what if the whole vocabulary belongs
to Nepali? We train a Nepali-only tokenizer and compare it with:
  * the Experiment 1 multilingual tokenizers (same Nepali text, shared vocabulary), and
  * a monolingual English and Hindi tokenizer trained the same way.

Design choices (kept identical across languages so the comparison is fair):
  * byte-level BPE, same vocabulary size, same pre-tokenization rule, NFC normalisation;
  * the same number of training CHARACTERS per language (default 6M, which equals the amount
    of Nepali text in the 30% Nepali tokenizer of Experiment 1: 0.30 x 20M);
  * evaluation on the same 2,009 FLORES-200 sentences.

Parity (tokens for language / tokens for English) cannot be computed with a Nepali-only
tokenizer, because it cannot encode English well. So we report language-internal measures
(tokens per character, tokens per word, whole-word tokens) and, as a cross-language number,
"mono parity": Nepali tokens under the Nepali tokenizer divided by English tokens under the
English tokenizer.

Everything here is pure Python and does not touch the network; data loading lives in the notebook.
"""
import random
import re
import unicodedata

import numpy as np
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

# Same rules as experiment1_data_share.ipynb.
PATTERNS = {
    "keep_marks": r" ?[\p{L}\p{M}]+| ?\p{N}+| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+",
    "gpt2_style": r" ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
}
MAIN_PATTERN = "keep_marks"
DEVA = re.compile(r"[ऀ-ॿ]")


def clean(text):
    """NFC-normalise and collapse blank lines, as in Experiment 1."""
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\n{2,}", "\n", text).strip()


def sample_chars(pool, n_chars, seed):
    """Draw whole documents (the last one cut) from `pool` until `n_chars` characters.

    Returns (docs, total_chars). If the pool is smaller than n_chars, returns everything
    and total_chars < n_chars, so callers can detect the shortfall.
    """
    rng = np.random.default_rng(seed)
    out, total = [], 0
    for i in rng.permutation(len(pool)):
        if total >= n_chars:
            break
        t = pool[i][: n_chars - total]
        out.append(t)
        total += len(t)
    random.Random(seed).shuffle(out)
    return out, total


def utf8_len(text):
    """Number of UTF-8 bytes in `text` (1 per English letter, 3 per Devanagari character)."""
    return len(text.encode("utf-8"))


def sample_bytes(pool, n_bytes, seed):
    """Like sample_chars, but measures the text in UTF-8 BYTES instead of characters.

    Uses the same random order of documents as sample_chars for the same seed. The last
    document is cut at a character boundary (never inside a 3-byte Devanagari character), so
    total_bytes can be up to 3 bytes under n_bytes but never over.
    Returns (docs, total_bytes).
    """
    rng = np.random.default_rng(seed)
    out, total = [], 0
    for i in rng.permutation(len(pool)):
        room = n_bytes - total
        if room <= 0:
            break
        doc = pool[i]
        size = utf8_len(doc)
        if size <= room:
            out.append(doc)
            total += size
        else:
            cut = doc.encode("utf-8")[:room].decode("utf-8", errors="ignore")
            out.append(cut)
            total += utf8_len(cut)
            break
    random.Random(seed).shuffle(out)
    return out, total


UNITS = {"chars": (len, sample_chars), "bytes": (utf8_len, sample_bytes)}


def train_bpe(docs, vocab_size, pattern_name=MAIN_PATTERN):
    """Byte-level BPE, the same family as GPT-4o and Llama 3 tokenizers (as in Experiment 1)."""
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(PATTERNS[pattern_name]), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=2, show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(docs, trainer=trainer, length=len(docs))
    return tok


def whole_word_stats(tok, sentences, max_sentences=400):
    """For space-separated words (edge punctuation stripped): the share that become exactly
    ONE token, and the average number of tokens per word (fertility).

    Each word is encoded WITH a leading space, because that is how most words appear inside a
    sentence and byte-level tokenizers learn " word" and "word" as different tokens.

    The Devanagari full stops (danda "।" and double danda "॥") are stripped too. They sit inside
    the Devanagari Unicode block, so without the explicit [।॥] they would stay attached to the
    last word of most Nepali sentences and unfairly lower Nepali's whole-word share."""
    edge = re.compile(r"^(?:[^\wऀ-ॿ]|[।॥])+|(?:[^\wऀ-ॿ]|[।॥])+$")
    one = total = n_tokens = 0
    for s in sentences[:max_sentences]:
        for w in s.split():
            w = edge.sub("", w)
            if not w:
                continue
            k = len(tok.encode(" " + w).ids)
            total += 1
            n_tokens += k
            one += k == 1
    if total == 0:
        return float("nan"), float("nan")
    return one / total, n_tokens / total


def evaluate_language(tok, sentences):
    """Language-internal cost measures of one tokenizer on one list of sentences."""
    tokens = sum(len(e.ids) for e in tok.encode_batch(sentences))
    chars = sum(len(s) for s in sentences)
    words = sum(len(s.split()) for s in sentences)
    one_token_words, fertility = whole_word_stats(tok, sentences)
    return {
        "tokens": tokens,
        "tokens_per_char": tokens / chars,
        "chars_per_token": chars / tokens,
        "tokens_per_word": tokens / words,
        "words_as_one_token": one_token_words,
        "word_fertility": fertility,
    }


def devanagari_vocab_size(tok):
    """How many vocabulary entries contain a Devanagari character (any character in the
    Devanagari block, including digits and the danda). Same definition as Experiment 1."""
    pieces = tok.decode_batch([[i] for i in range(tok.get_vocab_size())])
    return sum(bool(DEVA.search(p)) for p in pieces)


def _is_devanagari_letter_or_mark(ch):
    return "ऀ" <= ch <= "ॿ" and unicodedata.category(ch)[0] in "LM"


def devanagari_letter_vocab_size(tok):
    """Like devanagari_vocab_size, but counts only entries with a Devanagari LETTER or MARK
    (vowel sign, virama, ...). Entries made only of Devanagari digits or dandas are left out,
    so this measures vocabulary spent on actual words."""
    pieces = tok.decode_batch([[i] for i in range(tok.get_vocab_size())])
    return sum(any(_is_devanagari_letter_or_mark(c) for c in p) for p in pieces)


def contamination_count(pool, sentences, min_len=40):
    """How many evaluation sentences (longer than `min_len` characters) appear word for word
    in the training pool. Same check as Experiment 1: if many FLORES sentences were in the
    training text, the tokenizer would look better than it really is."""
    big = "\n".join(pool)
    return sum(1 for s in sentences if len(s) > min_len and s in big)


def roundtrip_ok(tok, sentences, n=200):
    """Byte-level BPE must decode back to the NFC-normalised input. Returns the failure count."""
    bad = 0
    for s in sentences[:n]:
        s = unicodedata.normalize("NFC", s)
        if tok.decode(tok.encode(s).ids) != s:
            bad += 1
    return bad


def mono_parity(ne_tokens, en_tokens):
    """Nepali tokens (Nepali tokenizer) / English tokens (English tokenizer) on parallel text."""
    return ne_tokens / en_tokens


def upgrade_results(done):
    """Results CSVs written before byte matching existed have no `match_unit` / `train_target`
    columns; those runs were all matched by characters. Add the columns so old and new rows can
    be filtered the same way. Returns a new DataFrame."""
    done = done.copy()
    if done.empty:
        return done
    if "match_unit" not in done.columns:
        done["match_unit"] = "chars"
    if "train_target" not in done.columns:
        done["train_target"] = done["train_chars"]
    done["match_unit"] = done["match_unit"].fillna("chars")
    done["train_target"] = done["train_target"].fillna(done["train_chars"])
    return done


def load_results(csv_path):
    """Read a results CSV written by run_mono (old or new format)."""
    import pandas as pd

    return upgrade_results(pd.read_csv(csv_path))


def run_mono(pools, eval_sents, vocab_sizes, seeds, n_train, csv_path, tok_dir=None,
             patterns=(MAIN_PATTERN,), langs=("ne", "en", "hi"), unit="chars"):
    """Train one monolingual tokenizer per (language, vocab size, seed, pattern) and evaluate it
    on that language's FLORES sentences. Finished runs are read back from `csv_path` and skipped,
    so a disconnected Colab session can simply be re-run.

    pools:      {"ne": [docs], "en": [docs], "hi": [docs]}
    eval_sents: {"ne": [sentences], "en": [...], "hi": [...]}
    n_train:    amount of training text per language, identical for every language, measured
                in `unit`. If a pool is smaller the run stops with ValueError instead of silently
                using less text.
    unit:       "chars" (same number of characters per language) or "bytes" (same number of
                UTF-8 bytes; a Devanagari character is 3 bytes, so Nepali gets fewer characters).
    """
    import os
    import time

    import pandas as pd

    if unit not in UNITS:
        raise ValueError(f"unit must be one of {sorted(UNITS)}, not {unit!r}")
    measure, sampler = UNITS[unit]
    done = load_results(csv_path) if os.path.exists(csv_path) else pd.DataFrame()
    if tok_dir:
        os.makedirs(tok_dir, exist_ok=True)
    for lang in langs:
        have = sum(measure(d) for d in pools[lang])
        if have < n_train:
            raise ValueError(f"Not enough {lang} text: have {have:,} {unit}, need {n_train:,}. "
                             f"Lower n_train.")

    def finished(lang, vocab, seed, pattern):
        if done.empty:
            return False
        m = ((done["lang"] == lang) & (done["vocab_size"] == vocab) & (done["seed"] == seed)
             & (done["pattern"] == pattern) & (done["match_unit"] == unit)
             & (done["train_target"] == n_train))
        return bool(m.any())

    suffix = "" if unit == "chars" else f"_{unit}"
    for pattern in patterns:
        for vocab in vocab_sizes:
            for seed in seeds:
                for lang in langs:
                    if finished(lang, vocab, seed, pattern):
                        continue
                    start = time.time()
                    docs, _ = sampler(pools[lang], n_train, seed)
                    tok = train_bpe(docs, vocab, pattern)
                    row = {"lang": lang, "vocab_size": vocab, "seed": seed, "pattern": pattern,
                           "match_unit": unit, "train_target": n_train,
                           "train_chars": sum(len(d) for d in docs),
                           "train_bytes": sum(utf8_len(d) for d in docs),
                           **evaluate_language(tok, eval_sents[lang]),
                           "devanagari_vocab": devanagari_vocab_size(tok),
                           "devanagari_letter_vocab": devanagari_letter_vocab_size(tok),
                           "roundtrip_failures": roundtrip_ok(tok, eval_sents[lang]),
                           "train_seconds": round(time.time() - start)}
                    if tok_dir and seed == seeds[0]:
                        tok.save(os.path.join(tok_dir, f"mono_{lang}_{pattern}_v{vocab}{suffix}.json"))
                    done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
                    done.to_csv(csv_path, index=False)
                    print(f"{lang} v{vocab} seed {seed} [{pattern}, {unit}]: "
                          f"{row['tokens_per_char']:.3f} tokens/char, "
                          f"{row['words_as_one_token']:.0%} words as 1 token ({row['train_seconds']}s)")
    return done


def summarise(done, n_train, pattern=MAIN_PATTERN, unit="chars"):
    """Mean and std over seeds per (language, vocab size), plus mono parity for Nepali vs English,
    for the runs matched by `unit` at `n_train`."""
    import pandas as pd

    done = upgrade_results(done)
    if done.empty:
        return pd.DataFrame(), pd.Series(dtype=float)
    d = done[(done["pattern"] == pattern) & (done["match_unit"] == unit)
             & (done["train_target"] == n_train)]
    cols = ["tokens", "tokens_per_char", "tokens_per_word", "words_as_one_token",
            "word_fertility", "devanagari_vocab", "devanagari_letter_vocab"]
    cols = [c for c in cols if c in d.columns]   # older CSVs lack devanagari_letter_vocab
    agg = d.groupby(["lang", "vocab_size"])[cols].agg(["mean", "std"])
    out = pd.DataFrame(index=agg.index)
    for c in cols:
        out[c] = [f"{m:.3f} ± {0 if s != s else s:.3f}" for m, s in agg[c].values]
    means = d.groupby(["lang", "vocab_size"])["tokens"].mean().unstack(0)
    if {"ne", "en"} <= set(means.columns):
        out_parity = (means["ne"] / means["en"]).round(3)
        out_parity.name = "mono_parity_ne_over_en"
        return out, out_parity
    return out, pd.Series(dtype=float)
