"""Unit tests for show_tokens.py (synthetic text, no network)."""
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import mono_tokenizer as mt  # noqa: E402
import show_tokens as st  # noqa: E402

TEXT = " ".join(["नेपाल", "काठमाडौं"] * 20)


def test_readable_pieces_rebuild_the_text():
    tok = mt.train_bpe([TEXT] * 30, vocab_size=300)
    # "।" never appears in the training text, so it is stored as several byte tokens
    # (2 or 3, depending on which byte pairs were merged for other characters)
    pieces = st.readable_pieces(tok, "नेपाल काठमाडौं।")
    rebuilt = re.sub(r"⟨\d+⟩", "", "".join(pieces)).replace("␣", " ")
    assert rebuilt == "नेपाल काठमाडौं।"                      # nothing lost
    assert re.fullmatch(r"।⟨[23]⟩", pieces[-1])               # unseen character joined and marked
    assert all("�" not in p and "à" not in p for p in pieces)   # no "�" or raw-byte gibberish


def test_learned_tokens_returns_the_last_n_entries():
    tok = mt.train_bpe([TEXT] * 30, vocab_size=300)
    last = st.learned_tokens(tok, 5)
    assert len(last) == 5
    assert st.learned_tokens(tok, 10**6) == st.learned_tokens(tok, tok.get_vocab_size())
