"""Show how a trained tokenizer splits text, in readable form.

The tokenizer .json files store tokens as raw bytes (they look like "à¤¨à¥ĩ"), so they are
hard to read directly. This script decodes them back into normal text.

Examples (run from the project folder, with the virtual environment active):

    python show_tokens.py                                   # compare the main tokenizers
    python show_tokens.py --text "काठमाडौं नेपालको राजधानी हो।"
    python show_tokens.py exp2_outputs/tokenizers/mono_hi_keep_marks_v32000.json --text "भारत की राजधानी दिल्ली है।"
    python show_tokens.py exp2_outputs/tokenizers/mono_ne_keep_marks_v32000.json --vocab 40
"""
import argparse
import os

from tokenizers import Tokenizer

DEFAULT_TEXT = "नेपालमा बस्ने मानिसहरू धेरै मिलनसार छन्।"
DEFAULT_FILES = [
    "exp1_outputs/tokenizers/bpe_keep_marks_ne00.json",
    "exp1_outputs/tokenizers/bpe_keep_marks_ne30.json",
    "exp2_outputs/tokenizers/mono_ne_keep_marks_v8000.json",
    "exp2_outputs/tokenizers/mono_ne_keep_marks_v32000.json",
    "exp2_outputs/tokenizers/mono_ne_gpt2_style_v32000.json",
]


def readable_pieces(tok, text):
    """The tokens of `text`, each decoded back to normal text (a leading space shown as '␣').

    A character the tokenizer never learned is stored as several byte tokens (a Devanagari
    character is 3 bytes); decoded one by one they would show as "�". Such tokens are joined
    back into the character and marked with how many tokens it took, for example "।⟨3⟩"."""
    ids = tok.encode(text).ids
    pieces, group = [], []
    for i in ids:
        group.append(i)
        piece = tok.decode(group)
        if "�" in piece and len(group) < 4:     # incomplete UTF-8 character: keep collecting
            continue
        piece = piece.replace(" ", "␣")
        pieces.append(piece if len(group) == 1 else f"{piece}⟨{len(group)}⟩")
        group = []
    if group:
        pieces.append(f"{tok.decode(group).replace(' ', '␣')}⟨{len(group)}⟩")
    return pieces


def learned_tokens(tok, n):
    """The last `n` tokens the tokenizer learned (highest ids = merges learned last, usually
    the longest pieces), decoded to readable text."""
    size = tok.get_vocab_size()
    return [tok.decode([i]).replace(" ", "␣") for i in range(max(0, size - n), size)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="tokenizer .json files (default: a set of Exp 1 and Exp 2 tokenizers)")
    ap.add_argument("--text", default=DEFAULT_TEXT, help="sentence to split")
    ap.add_argument("--vocab", type=int, default=0, metavar="N",
                    help="also list the last N vocabulary entries the tokenizer learned")
    args = ap.parse_args()

    files = args.files or DEFAULT_FILES
    print(f"Text: {args.text}\n")
    for f in files:
        if not os.path.exists(f):
            print(f"(missing) {f} - run the notebook that creates it first\n")
            continue
        tok = Tokenizer.from_file(f)
        pieces = readable_pieces(tok, args.text)
        print(f"{os.path.basename(f)}  ->  {len(tok.encode(args.text).ids)} tokens")
        print("   " + " | ".join(pieces))
        if args.vocab:
            print(f"   last {args.vocab} learned tokens: " + "  ".join(learned_tokens(tok, args.vocab)))
        print()


if __name__ == "__main__":
    main()
