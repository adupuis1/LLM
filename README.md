# LLM from Scratch

My implementation of a GPT style large language model in PyTorch, built chapter by chapter while working through *Build a Large Language Model (From Scratch)* by Sebastian Raschka (Manning, 2024).

## Progress

* Chapter 2: Working with text data (tokenizers, dataloader, embeddings)
* Chapter 3: Coding attention mechanisms (in progress)

## Layout

```
src/llm/
  data/        downloading text, GPT dataset and dataloader
  tokenizers/  simple tokenizers and the BPE (tiktoken) wrapper
  model/       embeddings, and later attention and the GPT model
  scripts/     one runnable script per chapter
```

## Running it

Requires [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run ch02
uv run ch03
```

## Why the notes aren't here

Markers like `'''note ch03.03'''` in the code point to my study notes, which I keep locally in a `notes/` folder that is excluded by `.gitignore`. Those notes contain passages from the book, which is copyrighted, so they stay private. Everything committed here is code.

## Credit

Based on the book's official code at [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch), licensed under Apache 2.0.
