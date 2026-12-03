"""A small local stand-in for the Amazon Lex V2 runtime, so the bot's design can be tested offline.

Features: intent classification from sample utterances (slot-template regex + fuzzy similarity), slot types
with synonyms, slot elicitation with prompts, retries and failure responses, confirmation prompts, output/input
contexts (context carryover), message variations, FallbackIntent, and a Lambda code hook that receives the
real Lex V2 event shape and returns the Lex V2 response shape.
"""
import difflib
import random
import re


def _norm(s):
    return re.sub(r"[^a-z0-9{} ]+", " ", s.lower().replace("\u2019", "'").replace("'", "")).split()


class Bot:
    def __init__(self, definition, code_hook=None, seed=0, threshold=0.62):
        self.d = definition
        self.hook = code_hook
        self.rng = random.Random(seed)
        self.threshold = threshold
        self.session = {"intent": None, "slots": {}, "state": None, "elicit": None, "retries": 0, "contexts": {}, "attrs": {}}

    # ---------- NLU ----------
    def _slot_values(self, slot_type):
        if slot_type == "AMAZON.Date":
            return None
        if slot_type == "AMAZON.Number":
            return None
        st = self.d["slotTypes"][slot_type]
        vals = {}
        for v in st["values"]:
            for syn in [v["value"]] + v.get("synonyms", []):
                vals[syn.lower()] = v["value"]
        return vals

    def resolve(self, slot_type, text):
        t = text.strip().lower()
        if slot_type == "AMAZON.Date":
            m = re.search(r"(\d{4})-(\d{2})-(\d{2})", t)
            if m:
                return m.group(0)
            m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{4})", t)
            return f"{m.group(3)}-{int(m.group(1)):02d}-{int(m.group(2)):02d}" if m else None
        if slot_type == "AMAZON.Number":
            m = re.search(r"\$?(\d+(?:\.\d+)?)", t)
            return m.group(1) if m else None
        vals = self._slot_values(slot_type)
        for syn in sorted(vals, key=len, reverse=True):
            if re.search(rf"\b{re.escape(syn)}\b", t):
                return vals[syn]
        return None

    def classify(self, text):
        words = " ".join(_norm(text))
        best, best_score, best_slots = None, 0.0, {}
        active = {c for c, ttl in self.session["contexts"].items() if ttl > 0}
        for name, intent in self.d["intents"].items():
            if name == "FallbackIntent":
                continue
            need = intent.get("inputContexts", [])
            if need and not set(need) <= active:
                continue
            for u in intent.get("utterances", []):
                tmpl = " ".join(_norm(u))
                pattern = re.escape(tmpl)
                for slot in re.findall(r"\\\{(\w+)\\\}", pattern):
                    pattern = pattern.replace(r"\{" + slot + r"\}", rf"(?P<{slot}>.+?)", 1)
                m = re.fullmatch(pattern, words)
                if m:
                    slots = {}
                    for k, v in m.groupdict().items():
                        st = intent["slots"][k]["type"]
                        r = self.resolve(st, v)
                        if r:
                            slots[k] = r
                    return name, 1.0, slots
                plain = re.sub(r"\{\w+\}", "", tmpl)
                score = difflib.SequenceMatcher(None, plain.split(), words.split()).ratio()
                if score > best_score:
                    best, best_score = name, score
        if best and best_score >= self.threshold:
            slots = {}
            for k, s in self.d["intents"][best].get("slots", {}).items():
                r = self.resolve(s["type"], text)
                if r and s["type"] not in ("AMAZON.Number",):
                    slots[k] = r
            return best, best_score, slots
        return "FallbackIntent", best_score, {}

    # ---------- dialog ----------
    def _say(self, msgs):
        return self.rng.choice(msgs) if isinstance(msgs, list) else msgs

    def _event(self, intent_name, slots, invocation):
        return {
            "messageVersion": "1.0", "invocationSource": invocation, "inputTranscript": self._last,
            "sessionState": {
                "intent": {"name": intent_name, "state": "InProgress", "confirmationState": self.session.get("confirm", "None"),
                           "slots": {k: ({"value": {"interpretedValue": v, "originalValue": v, "resolvedValues": [v]}} if v else None) for k, v in slots.items()}},
                "activeContexts": [{"name": c, "timeToLive": {"turnsToLive": t}, "contextAttributes": self.session["attrs"].get(c, {})}
                                   for c, t in self.session["contexts"].items() if t > 0],
                "sessionAttributes": {},
            },
        }

    def _apply_hook(self, resp):
        st = resp["sessionState"]
        for c in st.get("activeContexts", []):
            self.session["contexts"][c["name"]] = c["timeToLive"]["turnsToLive"]
            self.session["attrs"][c["name"]] = c.get("contextAttributes", {})
        msg = " ".join(m["content"] for m in resp.get("messages", []))
        return st["intent"].get("state"), msg

    def _next_missing(self, intent):
        for k, s in intent.get("slots", {}).items():
            if s.get("required", True) and not self.session["slots"].get(k):
                return k
        return None

    def _fulfil(self, name):
        intent = self.d["intents"][name]
        for c, ttl in intent.get("outputContexts", {}).items():
            self.session["contexts"][c] = ttl
            self.session["attrs"][c] = dict(self.session["slots"])
        if intent.get("fulfillmentCodeHook") and self.hook:
            state, msg = self._apply_hook(self.hook(self._event(name, self.session["slots"], "FulfillmentCodeHook"), None))
        else:
            state, msg = "Fulfilled", self._say(intent.get("closingResponse", f"Intent {name} fulfilled"))
        self.session.update(intent=None, slots={}, elicit=None, state=None, retries=0, confirm="None")
        return msg

    def _continue(self, name):
        intent = self.d["intents"][name]
        missing = self._next_missing(intent)
        if missing:
            self.session["elicit"] = missing
            return self._say(intent["slots"][missing]["prompt"]).format(**self.session["slots"])
        if intent.get("confirmationPrompt") and self.session.get("confirm", "None") == "None":
            self.session["state"] = "confirm"
            return self._say(intent["confirmationPrompt"]).format(**self.session["slots"])
        return self._fulfil(name)

    def send(self, text):
        self._last = text
        for c in list(self.session["contexts"]):
            self.session["contexts"][c] -= 1 if self.session["intent"] is None else 0
        s = self.session
        if s["intent"] and s["state"] == "confirm":
            yes = re.search(r"\b(yes|yeah|yep|sure|confirm|ok|okay)\b", text.lower())
            no = re.search(r"\b(no|nope|cancel|stop)\b", text.lower())
            name = s["intent"]
            if yes:
                s["confirm"] = "Confirmed"; s["state"] = None
                return self._fulfil(name)
            if no:
                msg = self._say(self.d["intents"][name].get("declinationResponse", "Okay, cancelled."))
                s.update(intent=None, slots={}, state=None, confirm="None")
                return msg
            return "Please answer yes or no."
        if s["intent"] and s["elicit"]:
            intent = self.d["intents"][s["intent"]]
            slot = intent["slots"][s["elicit"]]
            val = self.resolve(slot["type"], text)
            if val is None:
                s["retries"] += 1
                if s["retries"] > slot.get("maxRetries", 2):
                    msg = self._say(slot.get("failureResponse", "Sorry, I couldn't get that. Let's start over."))
                    s.update(intent=None, slots={}, elicit=None, retries=0)
                    return msg
                return self._say(slot.get("retryPrompt", slot["prompt"])).format(**s["slots"])
            s["slots"][s["elicit"]] = val
            s["elicit"], s["retries"] = None, 0
            return self._continue(s["intent"])
        name, score, slots = self.classify(text)
        if name == "FallbackIntent":
            return self._say(self.d["intents"]["FallbackIntent"]["closingResponse"])
        intent = self.d["intents"][name]
        s["intent"], s["slots"] = name, slots
        for slot_name, ctx in intent.get("slotDefaultsFromContext", {}).items():
            if not s["slots"].get(slot_name) and self.session["contexts"].get(ctx, 0) > 0:
                v = self.session["attrs"].get(ctx, {}).get(slot_name)
                if v:
                    s["slots"][slot_name] = v
        if intent.get("initialResponse") and not intent.get("slots"):
            pass
        return self._continue(name)
