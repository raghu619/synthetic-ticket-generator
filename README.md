# Synthetic Support Ticket Generator

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/raghu619/synthetic-ticket-generator/blob/main/synthetic_ticket_generator.ipynb)

Generate synthetic customer support tickets using two models side by side: a frontier model (OpenAI GPT-4o-mini) and an open model (Llama 3.2 3B Instruct, 4-bit quantized). Built with a Gradio UI on Google Colab (free T4).

## Why synthetic data

Real support tickets contain customer PII and confidential detail, so teams often cannot use them to train or test classifiers and routing systems. Synthetic tickets are a safe, shareable stand-in.

## What it does

- Generates tickets with a schema: category, priority, message, sentiment
- Runs the same prompt through a frontier and an open model for comparison
- Rotates seed scenarios per batch to avoid repetitive output
- Exports to JSON and CSV
- Side-by-side Gradio UI

## Key finding

Testing both models on the same task revealed a non-obvious lesson:

- At small batches (5 tickets), both models produced valid, varied JSON.
- At 15 tickets, the open model returned 0 parseable rows, not from poor quality, but because the output hit the `max_new_tokens=600` cap and truncated mid-array. One incomplete row broke the entire JSON batch.
- Raising the budget to 1500 tokens fixed it: the open model then matched the frontier model.

Two takeaways: token budgets constrain open models harder as batch size grows, and strict JSON parsing is fragile, so generating in smaller chunks keeps failures cheap.

## Tech stack

- transformers, accelerate, bitsandbytes (4-bit quantization)
- openai (frontier API)
- gradio (UI)
- Google Colab, T4 GPU

## The structured vs diverse tension

Synthetic data generation has a core tradeoff: low temperature gives valid but repetitive rows, high temperature gives variety but breaks format. This project uses temperature 0.9 plus rotating prompts to balance both.
