#!/usr/bin/env python3
"""See NLU -> dialog -> response in action, including the confidence threshold."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "simulator"))
from lexsim import Bot
bot = Bot(json.load(open(os.path.join(os.path.dirname(__file__), "bot", "bankerbot.json"))), seed=1)
for text in ["Hello", "hey there can you help", "good mornin", "order me a pizza"]:
    intent, score, _ = bot.classify(text)
    print(f"{text!r:28} -> intent={intent:15} confidence={score:.2f}  reply: {bot.send(text)}")
assert bot.classify("Hello")[0] == "WelcomeIntent" and bot.classify("order me a pizza")[0] == "FallbackIntent"
print("PASS: greeting recognised, unrelated request falls back")
