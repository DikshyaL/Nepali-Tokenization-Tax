"""Unit tests for mono_tokenizer.py. They use small synthetic text, so they need no network.

Run from the repository root:  python -m pytest tests -q
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import mono_tokenizer as mt  # noqa: E402

NE_SENTENCES = [
    "नेपालमा बस्ने मानिसहरू धेरै मिलनसार छन्",
    "काठमाडौं नेपालको राजधानी हो",
    "हामी विद्यालयमा पढ्न जान्छौं",
    "उनीहरूले किताब किनेर घर लगे",
] * 60
EN_SENTENCES = [
    "The people who live in Nepal are very friendly",
    "Kathmandu is the capital of Nepal",
    "We go to school to study every day",
] * 60


def test_clean_normalises_and_collapses_blank_lines():
    out = mt.clean("  a\n\n\n\nb \n")
    assert out == "a\nb"
    # NFC: "e" + combining acute becomes one precomposed character
    assert mt.clean("é") == "é"


def test_sample_chars_hits_target_and_is_seeded():
    pool = ["x" * 100, "y" * 100, "z" * 100]
    docs, total = mt.sample_chars(pool, 250, seed=1)
    assert total == 250 and sum(map(len, docs)) == 250
    docs2, _ = mt.sample_chars(pool, 250, seed=1)
    assert docs == docs2                       # same seed, same draw
    docs3, _ = mt.sample_chars(pool, 250, seed=2)
    assert sorted(docs3) != sorted(docs) or docs3 != docs  # different seed can differ


def test_sample_chars_reports_shortfall_when_pool_is_too_small():
    docs, total = mt.sample_chars(["abc", "de"], 1000, seed=0)
    assert total == 5 and sum(map(len, docs)) == 5


def test_keep_marks_keeps_devanagari_words_whole_but_gpt2_style_does_not():
    from tokenizers import Regex, pre_tokenizers
    word = "नेपालमा"
    keep = pre_tokenizers.Split(Regex(mt.PATTERNS["keep_marks"]), behavior="isolated")
    gpt2 = pre_tokenizers.Split(Regex(mt.PATTERNS["gpt2_style"]), behavior="isolated")
    assert [p for p, _ in keep.pre_tokenize_str(word)] == [word]
    assert len([p for p, _ in gpt2.pre_tokenize_str(word)]) > 1   # cut at vowel signs


def test_train_bpe_roundtrips_and_respects_vocab_limit():
    tok = mt.train_bpe(NE_SENTENCES, vocab_size=400)
    assert tok.get_vocab_size() <= 400
    assert mt.roundtrip_ok(tok, NE_SENTENCES) == 0
    # unseen text still round-trips because the model is byte-level (no unknown token)
    assert mt.roundtrip_ok(tok, ["बिल्कुल नयाँ वाक्य 123 !"]) == 0


def test_nepali_tokenizer_is_cheaper_on_nepali_than_english_tokenizer_is_on_nepali():
    ne_tok = mt.train_bpe(NE_SENTENCES, vocab_size=400)
    en_tok = mt.train_bpe(EN_SENTENCES, vocab_size=400)
    ne_on_ne = mt.evaluate_language(ne_tok, NE_SENTENCES)
    en_on_ne = mt.evaluate_language(en_tok, NE_SENTENCES)
    assert ne_on_ne["tokens"] < en_on_ne["tokens"]
    assert ne_on_ne["tokens_per_char"] < en_on_ne["tokens_per_char"]


def test_evaluate_language_fields_are_consistent():
    tok = mt.train_bpe(NE_SENTENCES, vocab_size=400)
    r = mt.evaluate_language(tok, NE_SENTENCES)
    assert r["tokens_per_char"] == pytest.approx(1 / r["chars_per_token"])
    assert 0.0 <= r["words_as_one_token"] <= 1.0
    assert r["word_fertility"] >= 1.0


def test_whole_word_stats_on_known_vocabulary():
    # With plenty of merges, frequent whole words should become single tokens.
    text = " ".join(["नेपाल", "काठमाडौं"] * 20)
    tok = mt.train_bpe([text] * 30, vocab_size=300)
    share, fertility = mt.whole_word_stats(tok, ["नेपाल काठमाडौं"])
    assert share == 1.0 and fertility == 1.0
    # empty input does not crash
    share, fertility = mt.whole_word_stats(tok, [])
    assert share != share and fertility != fertility   # both NaN


def test_whole_word_stats_strips_danda_like_english_full_stop():
    # "।" (danda) ends Nepali sentences, like "." in English. It must be stripped from the
    # last word, otherwise Nepali words look less whole than they are.
    text = " ".join(["नेपाल", "काठमाडौं"] * 20)
    tok = mt.train_bpe([text] * 30, vocab_size=300)
    assert mt.whole_word_stats(tok, ["नेपाल काठमाडौं।"]) == (1.0, 1.0)
    assert mt.whole_word_stats(tok, ["नेपाल काठमाडौं॥"]) == (1.0, 1.0)
    # a danda on its own is punctuation only, so it is skipped, not counted as a word
    assert mt.whole_word_stats(tok, ["नेपाल काठमाडौं ।"]) == (1.0, 1.0)


def test_devanagari_vocab_size_counts_only_devanagari_entries():
    ne_tok = mt.train_bpe(NE_SENTENCES, vocab_size=400)
    en_tok = mt.train_bpe(EN_SENTENCES, vocab_size=400)
    assert mt.devanagari_vocab_size(ne_tok) > mt.devanagari_vocab_size(en_tok)


def test_devanagari_letter_vocab_size_leaves_out_digits_and_danda():
    # Training text where Devanagari digits and the danda are frequent, so BPE gives them
    # their own vocabulary entries.
    text = " ".join(["१२३४", "।", "५६७८", "॥", "नेपाल"] * 50)
    tok = mt.train_bpe([text] * 20, vocab_size=300)
    pieces = tok.decode_batch([[i] for i in range(tok.get_vocab_size())])
    assert any(p.strip() in ("१२३४", "।") for p in pieces)       # the digits/danda entries exist
    letters = mt.devanagari_letter_vocab_size(tok)
    assert 0 < letters < mt.devanagari_vocab_size(tok)          # ...and are left out of the count
    # an English tokenizer has no Devanagari letters at all
    assert mt.devanagari_letter_vocab_size(mt.train_bpe(EN_SENTENCES, vocab_size=300)) == 0


def test_contamination_count_finds_only_long_verbatim_sentences():
    pool = ["Some article. Kathmandu is the capital of Nepal and its largest city by far. More text."]
    sents = [
        "Kathmandu is the capital of Nepal and its largest city by far.",   # in pool, long
        "Pokhara is a lake city in western Nepal with views of the mountains.",  # not in pool
        "Some article.",                                                    # in pool, too short
    ]
    assert mt.contamination_count(pool, sents) == 1


def test_mono_parity_is_a_plain_ratio():
    assert mt.mono_parity(150, 100) == pytest.approx(1.5)


def test_run_mono_end_to_end_resumes_and_summarises(tmp_path):
    pools = {"ne": NE_SENTENCES, "en": EN_SENTENCES, "hi": NE_SENTENCES}
    evals = {"ne": NE_SENTENCES, "en": EN_SENTENCES, "hi": NE_SENTENCES}
    csv = str(tmp_path / "r.csv")
    n_chars = 1500
    done = mt.run_mono(pools, evals, [300], [0, 1], n_chars, csv, tok_dir=str(tmp_path / "tok"))
    assert len(done) == 2 * 3                                  # 1 vocab x 2 seeds x 3 languages
    assert (done["roundtrip_failures"] == 0).all()
    assert (tmp_path / "tok" / "mono_ne_keep_marks_v300.json").exists()
    # second call changes nothing (all runs found in the CSV)
    done2 = mt.run_mono(pools, evals, [300], [0, 1], n_chars, csv)
    assert len(done2) == len(done)
    table, parity = mt.summarise(done2, n_chars)
    assert ("ne", 300) in table.index and parity.loc[300] > 0


def test_sample_bytes_hits_target_without_splitting_characters():
    pool = ["नेपाल " * 50, "काठमाडौं " * 50, "पोखरा " * 50]
    for seed in (0, 1, 2):
        docs, total = mt.sample_bytes(pool, 1000, seed=seed)
        assert total == sum(mt.utf8_len(d) for d in docs)
        assert 997 <= total <= 1000                    # at most one 3-byte character short
        assert all("�" not in d for d in docs)    # no character cut in half
    assert mt.sample_bytes(pool, 1000, seed=4) == mt.sample_bytes(pool, 1000, seed=4)


def test_byte_matching_gives_devanagari_fewer_characters_than_english():
    ne, _ = mt.sample_bytes(NE_SENTENCES, 3000, seed=0)
    en, _ = mt.sample_bytes(EN_SENTENCES, 3000, seed=0)
    ne_chars, en_chars = sum(map(len, ne)), sum(map(len, en))
    assert en_chars > 2 * ne_chars        # same bytes, but Devanagari is ~3 bytes per character


def test_run_mono_keeps_byte_and_char_runs_apart(tmp_path):
    pools = {"ne": NE_SENTENCES, "en": EN_SENTENCES}
    csv = str(tmp_path / "r.csv")
    tok_dir = tmp_path / "tok"
    chars = mt.run_mono(pools, pools, [300], [0], 1500, csv, tok_dir=str(tok_dir), langs=("ne", "en"))
    both = mt.run_mono(pools, pools, [300], [0], 1500, csv, tok_dir=str(tok_dir), langs=("ne", "en"),
                       unit="bytes")
    assert len(chars) == 2 and len(both) == 4               # byte runs are new, not "already done"
    b = both[both["match_unit"] == "bytes"].set_index("lang")
    assert (b["train_bytes"] <= 1500).all() and (b["train_bytes"] >= 1497).all()
    assert b.loc["en", "train_chars"] > 2 * b.loc["ne", "train_chars"]
    # separate tokenizer files, so the byte run does not overwrite the character run
    assert (tok_dir / "mono_ne_keep_marks_v300.json").exists()
    assert (tok_dir / "mono_ne_keep_marks_v300_bytes.json").exists()
    # summarise picks the right runs for each unit
    t_chars, _ = mt.summarise(both, 1500, unit="chars")
    t_bytes, _ = mt.summarise(both, 1500, unit="bytes")
    assert len(t_chars) == 2 and len(t_bytes) == 2
    with pytest.raises(ValueError, match="unit must be"):
        mt.run_mono(pools, pools, [300], [0], 1500, csv, unit="words")


def test_results_written_before_byte_matching_still_load(tmp_path):
    import pandas as pd
    old = pd.DataFrame([{"lang": "ne", "vocab_size": 300, "seed": 0, "pattern": "keep_marks",
                         "train_chars": 1500, "tokens": 10}])
    csv = tmp_path / "old.csv"
    old.to_csv(csv, index=False)
    done = mt.load_results(str(csv))
    assert done.loc[0, "match_unit"] == "chars" and done.loc[0, "train_target"] == 1500
    # an old character run is recognised as finished, so it is not trained again
    pools = {"ne": NE_SENTENCES}
    again = mt.run_mono(pools, pools, [300], [0], 1500, str(csv), langs=("ne",))
    assert len(again) == 1


def test_run_mono_refuses_to_train_on_less_text_than_requested(tmp_path):
    pools = {"ne": ["अ" * 10], "en": ["a" * 10], "hi": ["अ" * 10]}
    with pytest.raises(ValueError, match="Not enough"):
        mt.run_mono(pools, pools, [300], [0], 1000, str(tmp_path / "r.csv"))
