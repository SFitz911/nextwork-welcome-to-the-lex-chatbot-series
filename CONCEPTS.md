# How a chatbot works (notes from the series intro)

| Component | What it does | In Amazon Lex | In this repo |
|---|---|---|---|
| **1. Natural Language Processing (NLU)** | Turns free text/speech into an *intent* (what the user wants) and *slots* (the details) | ML models trained from your sample utterances; confidence threshold | `simulator/lexsim.py` → `Bot.classify()` (template + similarity matching) |
| **2. Dialog management** | Decides the next turn: ask for a missing slot, confirm, fall back, or close | Slot prompts, confirmation, FallbackIntent, contexts | `Bot.send()` / `_continue()` state machine |
| **3. Integration** | Connects to real systems to actually *do* the thing | Lambda code hooks, other AWS services | `lambda_function.py` hook interface |

**AI vs. rules:** a rules-based bot matches exact phrases. An AI bot generalises from examples ("hey there" ≈ "hello").
The confidence threshold decides when the bot is unsure and should fall back instead of guessing.

The series builds **BankerBot** in five parts: greet → check balances with slots → Lambda fulfillment → remember the user → transfer money.
