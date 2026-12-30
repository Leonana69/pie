# Tokenizers pie ships

A release that is one file of weights (a single-file checkpoint) holds no
tokenizer. An importer names the files here for it, after the release's own:

```python
b.read_tokenizer(s.tokenizer, ["tokenizer/vocab.json+tokenizer/merges.txt", "shipped:clip/vocab.json+clip/merges.txt"])
```

Only the vocabulary is here, or the `tokenizer.json` that holds it. What frames a prompt (its added tokens, its
padding) is the model's statement of its tokenizer (`models/lib/text_tokenizers.poem`).

| Folder | Vocabulary | From | License |
| --- | --- | --- | --- |
| `clip` | CLIP's byte-pair encoding: 49,408 tokens, 48,894 merges | [openai/CLIP](https://github.com/openai/CLIP) `clip/bpe_simple_vocab_16e6.txt.gz`, in the `vocab.json` and `merges.txt` its diffusers pipelines ship | MIT, Copyright (c) 2021 OpenAI (`clip/LICENSE`) |
| `qwen3` | Qwen 3's byte-pair encoding: 151,643 tokens, 151,387 merges, and its 26 added tokens | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) `tokenizer.json`, its spaces taken out | Apache 2.0 (`qwen3/LICENSE`) |
| `qwen35` | Qwen 3.5's byte-pair encoding: 248,044 tokens, 247,587 merges, and its 33 added tokens | [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) `tokenizer/tokenizer.json`, its spaces taken out | Apache 2.0 (its text is `qwen3/LICENSE`'s) |
| `t5` | T5's SentencePiece unigram: 32,000 pieces and 100 sentinels | [google-t5/t5-small](https://huggingface.co/google-t5/t5-small) `tokenizer.json` | Apache 2.0 (its text is `qwen3/LICENSE`'s) |
