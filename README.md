# Nepali Tokenization Tax

**Why does it cost more to use AI in Nepali than in English, and what causes it?**

Large language models read text as *tokens*, and they are billed, limited and slowed down by token count. The same sentence often needs far more tokens in some languages than in English. This extra cost is called the **tokenization tax**.

This project does two things:

1. **Measures** the tokenization tax for Nepali across 11 modern LLM tokenizers and 12 languages.
2. **Explains** it, separating three causes and testing them: the UTF-8 encoding, the tokenizer's splitting rule, and how little Nepali data tokenizers are trained on.

The central question: Nepali and Hindi share the Devanagari script and almost the same UTF-8 length, so what makes Nepali cost more?

---

## Main findings

**1. Nepali pays a tax in every tokenizer tested.** On the same 2,009 sentences, Nepali needs **1.53× to 4.77×** as many tokens as English, depending on the tokenizer.

**2. UTF-8 sets a starting gap, and the tokenizer decides how much of it is paid.** Each Devanagari character takes 3 bytes in UTF-8 and each English letter takes 1. The Nepali *byte premium* (bytes needed relative to English for the same content) is **2.57**, the same as Hindi's 2.56. For identical text and bytes, Nepali's token ratio ranges from 1.53 to 4.77 across tokenizers, so the tokenizer, not the encoding alone, drives the difference. Measured in bytes, Gemma 3, GPT-4o, Llama 4 and Mistral beat the byte premium; measured in **characters**, no tokenizer does, because a Devanagari character takes three bytes but is not three times the information.

**3. Mechanism 1, the splitting rule.** Before learning their vocabulary, tokenizers cut text into chunks with a fixed rule (pre-tokenization). Some rules keep only Unicode *letters* together, but Devanagari vowel signs (matras such as ा and े) are Unicode *marks*, so these rules cut words at their vowel signs. In GPT-4 (cl100k), Llama 3.2, GLM-4.5 and Qwen3, only **8.5% to 9.6%** of Nepali words reach the tokenizer whole, against **89.5% to 97.6%** in the other seven. In those four, Nepali and Hindi cost the same (ratio 0.997 to 1.023). The rule caps what merges can learn, while the vocabulary decides the level: Llama 3.2 costs 2.59 for Nepali against 4.77 for GPT-4. This confirms earlier work by Regmi et al. (2026) and Chaudhary (2026) and is not a new result (see Related work).

**4. Mechanism 2, data share.** The splitting rule sets a floor on the cost, and once words stay whole, data share sets the level (as Regmi et al., 2026, also found): a language's cost then depends on how much of it the tokenizer saw during training. In a controlled experiment, increasing Nepali's share of the training data **caused** its token count to fall by **37%**, with the first 1% of data alone removing **19%**.

**5. With equal data, Nepali is cheaper than Hindi.** Given the same amount of training data, Nepali needs fewer tokens than Hindi (ratio 0.88). In the seven production tokenizers that keep words whole, Nepali costs about 2% to 19% more than Hindi, which is consistent with how little Nepali they were trained on. The script sets the floor through the splitting rule; data share sets the level above it.

---

## Part 1: Observational study (11 tokenizers)

Parity = tokens needed for a language ÷ tokens needed for the same text in English (1.00 = same cost as English). "Words kept whole" is the share of Nepali words that reach the tokenizer as one chunk after pre-tokenization (first 400 sentences).

| Tokenizer | Vocab | Splitting rule | Hindi parity | Nepali parity | Nepali / Hindi | Nepali words kept whole |
|---|---:|---|---:|---:|---:|---:|
| Gemma 3 | 262k | Keeps words whole | 1.31 | 1.53 | 1.17 | 89.5% |
| GPT-4o (o200k) | 200k | Keeps words whole | 1.58 | 1.62 | 1.03 | 97.4% |
| Llama 4 | 201k | Keeps words whole | 1.65 | 1.83 | 1.11 | 97.4% |
| Mistral Nemo | 131k | Keeps words whole | 1.80 | 2.14 | 1.19 | 96.3% |
| Mistral Small 3.1 | 131k | Keeps words whole | 1.80 | 2.14 | 1.19 | 96.3% |
| Kimi K2 | 163k | Keeps words whole | 2.75 | 2.80 | 1.02 | 97.4% |
| DeepSeek-V3 | 128k | Keeps words whole | 2.81 | 2.98 | 1.06 | 97.6% |
| Llama 3.2 | 128k | Breaks words | 2.53 | 2.59 | 1.02 | 9.6% |
| Qwen3 | 151k | Breaks words | 4.43 | 4.42 | 1.00 | 8.5% |
| GPT-4 (cl100k) | 100k | Breaks words | 4.78 | 4.77 | 1.00 | 9.6% |
| GLM-4.5 | 151k | Breaks words | 4.77 | 4.77 | 1.00 | 9.6% |

![Tokenization tax across languages and tokenizers](images/heatmap.png)

**What the table shows:**

- **Tokenizers that break words** have Nepali/Hindi between **0.997 and 1.023**. For GPT-4, GLM-4.5 and Qwen3 the 95% confidence interval includes 1.00, so Nepali and Hindi cost the same; for Llama 3.2 the ratio is 1.023 with an interval of [1.017, 1.030], a small but real difference.
- **Tokenizers that keep words whole** have Nepali/Hindi between **1.016 and 1.19**, and every 95% interval excludes 1.00. Keeping words whole is *necessary* for a large gap, but not *sufficient*: the gap also depends on how much Devanagari vocabulary the tokenizer learned.
- **Per character, the gap is larger.** After adjusting for text length (tokens per character), all 11 tokenizers charge Nepali 3% to 23% more than Hindi, including the three at 1.00.
- **Vocabulary size is not destiny.** Similar-sized vocabularies give very different results; what a vocabulary is spent on matters more than its size.

The splitting-rule difference, in one example:

```python
import regex
word = "नेपालमा"   # "in Nepal"
regex.findall(r"\p{L}+|\p{N}+|[^\s\p{L}\p{N}]+", word)              # old rule
# ['न', 'े', 'प', 'ा', 'लम', 'ा']
regex.findall(r"[\p{L}\p{M}]+|\p{N}+|[^\s\p{L}\p{M}\p{N}]+", word)  # keeps marks
# ['नेपालमा']
```

*(Simplified versions of the real pre-tokenization rules, showing the key difference.)*

![Word integrity versus Nepali cost](images/word_integrity_vs_parity.png)

---

## Part 1b: How much of the cost is UTF-8?

A **premium** is how much longer a language's text is than English for the same content.

| Language | Byte premium | Character premium | Word premium |
|---|---:|---:|---:|
| Hindi | 2.56 | 1.00 | 1.17 |
| Marathi | 2.69 | 1.01 | 0.87 |
| Nepali | 2.57 | 0.96 | 0.85 |
| Maithili | 2.54 | 0.98 | 1.12 |
| Bhojpuri | 2.48 | 0.97 | 1.17 |
| Sanskrit | 2.64 | 0.98 | 0.79 |
| Bengali | 2.62 | 0.98 | 0.89 |
| Tamil | 3.19 | 1.17 | 0.77 |
| Urdu | 1.76 | 0.99 | 1.27 |
| Chinese | 0.92 | 0.33 | 0.10 |
| Spanish | 1.21 | 1.19 | 1.19 |

A tokenizer that used one token per byte would have a parity equal to the byte premium (2.57 for Nepali). The **excess** is Nepali parity divided by the premium: above 1, the tokenizer adds cost beyond the length difference; below 1, it has learned merges that recover part of it.

| Tokenizer | Nepali parity | Excess over bytes | Excess over characters | Excess over words |
|---|---:|---:|---:|---:|
| Gemma 3 | 1.53 | 0.60 | 1.59 | 1.80 |
| GPT-4o (o200k) | 1.62 | 0.63 | 1.69 | 1.91 |
| Llama 4 | 1.83 | 0.71 | 1.91 | 2.15 |
| Mistral Nemo | 2.14 | 0.83 | 2.23 | 2.52 |
| Mistral Small 3.1 | 2.14 | 0.83 | 2.23 | 2.52 |
| Llama 3.2 | 2.59 | 1.01 | 2.70 | 3.05 |
| Kimi K2 | 2.80 | 1.09 | 2.92 | 3.29 |
| DeepSeek-V3 | 2.98 | 1.16 | 3.10 | 3.51 |
| Qwen3 | 4.42 | 1.72 | 4.60 | 5.20 |
| GPT-4 (cl100k) | 4.77 | 1.86 | 4.97 | 5.61 |
| GLM-4.5 | 4.77 | 1.86 | 4.97 | 5.61 |

Because the premium is a constant, dividing by it does not change the tokenizer ranking; what changes is the reference line. In bytes, Gemma 3, GPT-4o, Llama 4 and Mistral fall below it. In characters and words, none do, so even the best tokenizer here charges Nepali more per character than English.

![Nepali cost against the byte premium](images/nepali_vs_byte_premium.png)

---

## Part 2: Experiment 1, does data share cause the tax?

The observational study suggests data scarcity drives the gap, but real tokenizers differ in many ways at once. To test causation, I trained byte-level BPE tokenizers myself and changed **only one thing**: Nepali's share of the training data.

**Setup:**

- Training text: Wikipedia in English, Hindi and Nepali, 20M characters in total
- Hindi fixed at 20%; Nepali varied from 0% to 30%
- Algorithm: byte-level BPE, 32k vocabulary
- 7 Nepali shares × 3 random seeds = 21 tokenizers, plus 2 ablation tokenizers (23 in total)
- Evaluation: FLORES-200 (2,009 parallel sentences), never seen in training

**Results** (averages over 3 seeds; variation between seeds was ±0.001–0.008):

| Nepali share | Nepali parity | Hindi parity | Nepali / Hindi | Devanagari tokens in vocab |
|---:|---:|---:|---:|---:|
| 0% | 1.708 | 1.279 | 1.336 | 8,254 |
| 1% | 1.378 | 1.275 | 1.080 | 8,628 |
| 2% | 1.314 | 1.271 | 1.034 | 8,973 |
| 5% | 1.229 | 1.261 | 0.974 | 9,880 |
| 10% | 1.148 | 1.247 | 0.921 | 11,245 |
| 20% | 1.073 | 1.221 | 0.879 | 13,514 |
| 30% | 1.025 | 1.196 | 0.857 | 15,600 |

**What it shows:**

- **Data share causes the tax.** Nepali's token count falls by **37%** from 0% to 30% share, and it falls at every single step (Spearman ρ = −1.0 across the seven settings). Hindi's token count, whose data never changed, moves only about 2%.
- **The first data matters most.** Going from 0% to just 1% Nepali cuts Nepali's tokens by **19%**; going from 1% all the way to 30% saves only about 18 points more. Even a small, deliberate amount of a language in tokenizer training removes most of its tax.
- **Nepali catches up with Hindi on much less data.** Nepali/Hindi crosses 1.00 between 2% and 5% Nepali, while Hindi has 20%.
- **Spillover.** Marathi, never in the training data, becomes about 6% cheaper as Nepali's share rises: related Devanagari languages share many pieces.

**Ablation: the splitting rule.** I repeated two settings with the word-breaking (GPT-2 style) splitting rule:

| Splitting rule | Nepali tokens, 5% → 20% share | Nepali / Hindi |
|---|---|---|
| Keeps words whole | 70,091 → 62,731 (**−10.5%**) | 0.97 → 0.88 |
| Breaks words | 173,595 → 172,540 (**−0.6%**) | 1.04 → 1.04 |

With the word-breaking rule, quadrupling Nepali's data barely helps, matching what GPT-4, Qwen3 and GLM-4.5 show in Part 1. The observational study and the controlled experiment agree.

*A note on the numbers: parity is a ratio to English, and English's share of the training data shrinks as Nepali's grows, which slightly raises English token counts. Causal claims above therefore use raw token counts, which measure each language directly.*

---

## Experiment 2: what if Nepali gets the whole vocabulary?

Experiment 1 shared one vocabulary between three languages. Here each language gets a tokenizer of its own, so no other language competes for vocabulary slots.

**Setup:**

- Training text: Wikipedia, the same amount for Nepali, English and Hindi. Main run: **6M characters per language** (the amount of Nepali in Experiment 1's 30% tokenizer). Check: **6M UTF-8 bytes per language** (see below).
- Algorithm: byte-level BPE with the words-whole splitting rule, as in Experiment 1
- Vocabulary sizes 8k, 16k and 32k, 3 seeds each: 27 tokenizers matched by characters, 27 matched by bytes, plus one splitting-rule ablation
- Evaluation: the same 2,009 FLORES-200 sentences; none of them appear word for word in the training text
- Code: `mono_tokenizer.py` (unit-tested in `tests/`) and `experiment2_monolingual.ipynb`; results in `results/exp2/`

**Results, matched by characters** (averages over 3 seeds). Each language is measured with **its own** tokenizer, so the ratios compare two different tokenizers and are not the same as the parity numbers above.

| Vocabulary | Nepali tokens per character | Hindi tokens per character | English tokens per character | Nepali ÷ English tokens | Nepali ÷ Hindi tokens | Nepali words as one token |
|---:|---:|---:|---:|---:|---:|---:|
| 8k | 0.278 | 0.289 | 0.258 | 1.038 | 0.929 | 56.0% |
| 16k | 0.246 | 0.263 | 0.231 | 1.024 | 0.902 | 65.5% |
| 32k | 0.224 | 0.247 | 0.216 | 1.000 | 0.876 | 72.9% |

**Byte-matched check.** Matching by characters gives the Nepali tokenizer about 2.7 times as many UTF-8 bytes as the English one, because each Devanagari character takes 3 bytes. To test whether the result depends on that choice, every tokenizer was trained again on the same number of **bytes** (6M per language). Nepali then gets 2.28M characters and Hindi 2.37M, against 5.98M for English.

| Vocabulary | Nepali tokens per character | Hindi tokens per character | English tokens per character | Nepali ÷ English tokens | Nepali ÷ Hindi tokens | Nepali words as one token |
|---:|---:|---:|---:|---:|---:|---:|
| 8k | 0.283 | 0.291 | 0.258 | 1.055 | 0.937 | 55.1% |
| 16k | 0.250 | 0.266 | 0.232 | 1.041 | 0.909 | 64.1% |
| 32k | 0.229 | 0.251 | 0.216 | 1.024 | 0.883 | 70.8% |

With 62% fewer characters of training text, Nepali needs only 2.3% more tokens at 32k (56,812 against 55,517), and every comparison keeps the same direction.

**Splitting-rule ablation** (Nepali, 32k, seed 0, matched by characters): the words-whole rule needs 55,515 tokens; the word-breaking rule needs 172,175 and keeps only 8.2% of words whole.

![Experiment 2: tokens per Nepali character by vocabulary size](images/exp2_tokens_per_char.png)

**What it shows:**

- **With its own vocabulary, Nepali costs about the same as English.** At 32k, Nepali ÷ English tokens is 1.00 to 1.02: 1.000 matched by characters and 1.024 matched by bytes. This suggests that, once words stay whole, much of the tax in production tokenizers comes from how they are trained rather than from the language itself.
- **Nepali stays cheaper than Hindi** at every vocabulary size: 0.876 to 0.929 matched by characters and 0.883 to 0.937 matched by bytes, in line with Experiment 1's equal-data result (0.879).
- **A Nepali-only 16k vocabulary costs about the same as the shared 32k one.** A Nepali-only 16k tokenizer costs about the same as Experiment 1's shared 32k tokenizer with 30% Nepali: 0.246 vs 0.245 tokens per Nepali character, matched by characters (0.250 by bytes).
- **The splitting rule still matters with a whole vocabulary:** breaking words at vowel signs costs about three times as many tokens, consistent with Regmi et al. (2026).

---

## Limitations

- **Narrow controlled setup:** one algorithm (byte-level BPE), one vocabulary size (32k), and a 20M-character training corpus, much smaller than production tokenizers use.
- **Domain mismatch:** tokenizers were trained on Wikipedia but evaluated on FLORES news text. This affects all languages, and conclusions rely on comparisons between languages.
- **Hindi fixed at 20%:** Hindi's share was never varied.
- **Seed variation is understated:** each language's text pool holds only 1.3 times the text a run needs, so different seeds draw largely the same articles (in the largest runs, each seed uses about 77% of the pool). The ± values therefore show how much the random draw matters within one pool, not how much results would change with fresh text, and the real uncertainty is larger. Experiment 2's seeds also draw overlapping text, so its standard deviations understate real variation too.
- **Experiment 2's main results match training text by characters:** every monolingual tokenizer is trained on 6M characters. Characters are the closest unit to equal content here: Nepali's character premium is 0.96, against 2.57 for bytes and 0.85 for words (Part 1b). Because each Devanagari character takes 3 bytes in UTF-8, the Nepali tokenizer sees about 2.7 times as many bytes as the English one. A byte-matched run (6M bytes per language) checks this choice and gives the same direction for every comparison, with Nepali ÷ English at 32k moving from 1.000 to 1.024. Matching by words was not tested.
- **Bytes are not information:** the byte premium overstates how long Nepali is, which is why the byte, character and word views are reported together.
- **Word integrity is an approximate check:** it uses the first 400 sentences per language, and some tokenizers (for example Gemma 3, which also splits some English words) do not separate words cleanly.
- **Untested explanation:** why Nepali is cheaper than Hindi with equal data is not yet established. One hypothesis is grammar: Hindi writes postpositions such as में and को as separate words, while Nepali attaches them (मा, को), letting them merge into words.
- **Cost, not quality:** these results measure how many tokens text needs, not how well models understand or translate it.
- **Formal text only:** FLORES-200 is professionally translated, formal text.
- **Closed tokenizers excluded:** tokenizers that are not publicly available could not be tested.

---

## Next steps

- A small morphological-alignment check on the Nepali UD treebank (UD_Nepali-BK has only 69 sentences, so this would be exploratory).
- Robustness checks: a larger vocabulary (64k) and a different Hindi share.
- **Experiment 3:** extend an existing LLM tokenizer with Nepali-specific tokens and measure how much the tax drops.
- Test whether a higher tokenization tax goes along with lower translation quality, and which evaluation metrics are reliable for Nepali.
- Romanized Nepali and Nepali–English code-mixed text.

---

## Repository layout

| Path | What it holds |
|---|---|
| `nepali_tokenization_tax.ipynb` | Part 1: the 11-tokenizer study and the byte, character and word premiums |
| `experiment1_data_share.ipynb` | Part 2, Experiment 1: data share |
| `experiment2_monolingual.ipynb` | Experiment 2: monolingual tokenizers |
| `mono_tokenizer.py` | Code for Experiment 2, imported by its notebook |
| `tests/` | Unit tests for `mono_tokenizer.py` (`python -m pytest tests -q`) |
| `results/part1/` | Part 1 result tables (see below) |
| `results/exp1/` | Experiment 1 result tables |
| `results/exp2/` | Experiment 2 result tables |
| `images/` | All charts |
| `SETUP.md`, `requirements.txt` | How to run everything locally, with exact package versions |

### Results files

**Part 1** (`results/part1/`, produced by `nepali_tokenization_tax.ipynb`):

- `token_tax_results.csv`: parity, tokens per word, characters per token and bytes per token for every tokenizer and language
- `nepali_hindi_ci.csv`: Nepali/Hindi ratio with 95% bootstrap intervals and a length-adjusted ratio
- `pretokenizer_check.csv`: how each tokenizer splits a short Nepali phrase before merging
- `word_integrity.csv`: share of words that stay whole after pre-tokenization
- `unit_premiums.csv` and `excess_over_units.csv`: byte, character and word premiums, and each tokenizer's excess over them

**Experiment 1** (`results/exp1/`, produced by `experiment1_data_share.ipynb`): `exp1_results.csv`, `exp1_summary.csv`, `exp1_ablation.csv`.

**Experiment 2** (`results/exp2/`):

- `exp2_results.csv`: one row per tokenizer (language, vocabulary size, seed, splitting rule, matching unit)
- `exp2_summary.csv` and `exp2_summary_bytes.csv`: mean ± std over 3 seeds per language and vocabulary size, matched by characters and by bytes
- `exp2_mono_parity.csv` and `exp2_mono_parity_bytes.csv`: Nepali tokens under the Nepali tokenizer ÷ English tokens under the English tokenizer, matched by characters and by bytes
- `exp2_chars_vs_bytes.csv`: the two Experiment 2 tables side by side
- `exp1_nepali_reference.csv`: the Experiment 1 tokenizers (seed 0) measured the same way, for comparison
- `exp2_ablation.csv`: `keep_marks` against `gpt2_style` splitting for Nepali at 32k
- `exp2_contamination.csv`: FLORES sentences found word for word in each training pool

---

## Running it yourself

Everything runs in [Google Colab](https://colab.research.google.com/) for free, with no Hugging Face login needed.

1. Open `nepali_tokenization_tax.ipynb` in Colab (File → Upload notebook, or use the badge at the top of the notebook).
2. Run all cells. The observational study takes a few minutes; Experiment 1 takes longer because it trains 23 tokenizers.
3. Training text and trained tokenizers are not stored in this repository because of their size. The Experiment 1 notebook downloads and rebuilds them.

---

## Related work and what this project adds

Several 2026 preprints studied the same problem while this project was in progress. I found them after my own measurements were done. My Finding 3 (the splitting rule) confirms theirs and is not a new result.

**Pre-tokenization and Devanagari.**

- Regmi, Pudasaini and Pun (2026, arXiv:2608.26449, preprint) show that the GPT-2 word pattern `\p{L}+` splits words in abugida scripts (scripts that write vowels as marks on consonants) at every vowel sign. They prove a training-free lower bound on tokens per word, and test 26 languages. For Nepali they train matched tokenizers from scratch that differ only in this rule: 4.78 versus 1.58 tokens per word. They also sweep the Nepali share of the training data from 5% to 95%. Under the letters-only rule, Nepali fertility barely moves (4.84 to 4.76). Under the mark-aware rule it falls (1.97 to 1.47). Their setup is bilingual (English plus one language).
- Chaudhary (2026, arXiv:2610.33016, preprint) audits 24 distinct released tokenizers, shows that for Llama-3 and Qwen3 no number of added merges brings Nepali below about 2.2 times English, and tests a regex repair in continued pretraining of Llama-3.2-1B and Qwen3-0.6B. In his setting the original tokenizer still gave the lowest held-out Nepali bits per byte.
- Velayuthan and Sarveswaran (COLING 2025) found earlier that pre-tokenization breaks Tamil, Sinhala and Hindi.

**Cost, fairness and what compression means.**

- Petrov et al. (NeurIPS 2023) and Ahia et al. (EMNLP 2023) quantified how much more some languages pay per token.
- Arnett et al. (NeurIPS 2025, "Explaining and Mitigating Crosslingual Tokenizer Inequities") study the causes across many languages.
- Schmidt et al. (EMNLP 2024) and Zouhar et al. (ACL 2023) argue that fewer tokens does not by itself mean a better model. This project therefore reports **cost** (tokens, and so price, context length and speed) and makes no claim about model quality.

**Agreement with earlier measurements.** My premiums match Chaudhary's audit to about 0.01 for the tokenizers we share. Examples: Gemma 3 1.53, Llama 4 1.83, Qwen 4.42. He uses FLORES-200 devtest only (1,012 sentences); I use dev and devtest together (2,009).

**What this project adds.** These points were not covered in the papers above as far as I could find. I have not searched exhaustively.

- A data-share experiment with realistic low shares (0% to 30% Nepali), a fixed Hindi share, three seeds per setting, and an unseen-language control (Marathi). Regmi et al. state that their 50/50 setups are optimistic for realistic mixtures.
- A direct Nepali-versus-Hindi comparison, including the equal-data case.
- A breakdown of the cost gap into the byte, character and word premiums, with the excess beyond each, for every tokenizer.
- The share of words that survive pre-tokenization whole, for each tokenizer.

**Limits that matter for these comparisons.** My training runs are small (20M characters per tokenizer, 32k vocabulary) and my seeds draw overlapping text, so the error bars understate sampling variation. I did not train language models, so nothing here shows better quality.

---

## References

- Petrov, A., La Malfa, E., Torr, P. H. S., & Bibi, A. (2023). *Language Model Tokenizers Introduce Unfairness Between Languages.* NeurIPS 2023.
- Ahia, O., Kumar, S., Gonen, H., Kasai, J., Mortensen, D. R., Smith, N. A., & Tsvetkov, Y. (2023). *Do All Languages Cost the Same? Tokenization in the Era of Commercial Language Models.* EMNLP 2023.
- Arnett, C., Chang, T. A., Biderman, S., & Bergen, B. K. (2025). *Explaining and Mitigating Crosslingual Tokenizer Inequities.* NeurIPS 2025. (Defines the byte premium.)
- Arnett, C., Hudspeth, M., & O'Connor, B. (2025). *Evaluating Morphological Alignment of Tokenizers in 70 Languages.* ICML 2025 Tokenization Workshop.
- Hudspeth, M., Burns, P. J., & O'Connor, B. (2026). *Contextual morphologically-guided tokenization for Latin encoder models.* EACL 2026.
- Regmi, Pudasaini, & Pun (2026). *Vowel Signs Are Not Letters: A Pre-tokenization Ceiling on Multilingual Tokenizer Fertility.* arXiv:2608.26449. **Preprint.**
- Chaudhary, A. (2026). *Merge-Based Vocabulary Extension Stalls at the Pre-Tokenizer: An English-Preserving Repair for Nepali, Tested in Continued Pretraining.* arXiv:2610.33016. **Preprint.**
- Velayuthan, M., & Sarveswaran, K. (2025). *Egalitarian Language Representation in Language Models: It All Begins with Tokenizers.* COLING 2025.
- Schmidt, C. W., Reddy, V., Zhang, H., Alameddine, A., Uzan, O., Pinter, Y., & Tanner, C. (2024). *Tokenization Is More Than Compression.* EMNLP 2024.
- Zouhar, V., Meister, C., Gastaldi, J. L., Du, L., Sachan, M., & Cotterell, R. (2023). *Tokenization and the Noiseless Channel.* ACL 2023.
- Rust, P., Pfeiffer, J., Vulić, I., Ruder, S., & Gurevych, I. (2021). *How Good is Your Tokenizer? On the Monolingual Performance of Multilingual Language Models.* ACL 2021.
- NLLB Team (2022). *No Language Left Behind: Scaling Human-Centered Machine Translation.* (Source of FLORES-200.)

---

## License

Code: MIT License. FLORES-200 data is released by Meta under CC BY-SA 4.0; see the [FLORES repository](https://github.com/facebookresearch/flores). Wikipedia text is available under CC BY-SA.

## Author

**Dikshya Lamichhane** — Computer Engineering, Kathmandu University
[GitHub](https://github.com/DikshyaL) · [LinkedIn](https://www.linkedin.com/in/dikshya-lamichhane) · lamichhaned001@gmail.com

Feedback and collaboration on Nepali and low-resource language NLP are very welcome.
