"""Rule-based query understanding: people, time window, source hints, topic terms, intent.

Deliberately transparent so its mistakes are easy to see in the eval; an LLM parser can replace it
behind the same ParsedQuery contract.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta

from .contracts import Identity, ParsedQuery, PersonMention, TimeWindow

FIRST_PERSON = {"i", "me", "my", "we", "us", "our", "myself"}
STOP = set("""
a an the and or of to for in on at by with about from into over is are was were be been do did does done
what which who whom whose when where why how that this these those it its it's there their them they he she
his her you your yours any some all can could would should will just get got give gave tell told say said
talk talked mention mentioned decide decided decision agree agreed pick picked choose chose go went settle
settled final finally ever up off out last first originally initially original earliest latest most recent
thread conversation message messages email emailed emails mail slack text texted texts imessage dm dms
""".split())
SOURCE_WORDS = {"slack": "slack", "slacked": "slack", "email": "gmail", "emailed": "gmail", "emails": "gmail",
                "gmail": "gmail", "mail": "gmail", "mailed": "gmail", "text": "imessage", "texted": "imessage",
                "texts": "imessage", "imessage": "imessage", "imessaged": "imessage"}
MONTHS = {m: i + 1 for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"])}
MONTHS.update({"jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9,
               "oct": 10, "nov": 11, "dec": 12})
AMBIGUOUS_MONTHS = {"may", "march", "mar", "jan", "jun", "dec", "oct", "nov", "aug", "sep", "apr", "feb", "jul"}
ORDINAL_Q = {"first": "q1", "second": "q2", "third": "q3", "fourth": "q4"}
# words that name the type of answer wanted, not something the messages will say
ANSWER_TYPE = {"number": "what_value", "figure": "what_value", "amount": "what_value", "value": "what_value",
               "count": "what_value", "price": "what_value", "color": "what_value", "colour": "what_value",
               "date": "when", "day": "when", "time": "when"}
WORD = re.compile(r"[a-z0-9][a-z0-9.$']*")


def month_window(year: int, month: int) -> TimeWindow:
    start = datetime(year, month, 1)
    end = datetime(year + (month == 12), month % 12 + 1, 1)
    return TimeWindow(start, end)


class QueryParser:
    def __init__(self, people: dict[str, Identity], now: datetime):
        self.people = people
        self.now = now
        self.alias: dict[str, set[str]] = {}
        for p in people.values():
            names = [p.display_name.lower(), *p.display_name.lower().split(), *(a.lower() for a in p.aliases)]
            for n in names:
                self.alias.setdefault(n, set()).add(p.person_id)

    def parse(self, raw: str, asker: str) -> ParsedQuery:
        text = raw.lower().replace("’", "'")
        toks = [t.rstrip(".?!,").removesuffix("'s") for t in WORD.findall(text)]
        used: set[int] = set()
        pq = ParsedQuery(raw=raw, asker=asker)

        # people: longest alias match first (full names before first names)
        i = 0
        while i < len(toks):
            for span in (3, 2, 1):
                phrase = " ".join(toks[i:i + span])
                if len(toks[i:i + span]) == span and phrase in self.alias:
                    cands = sorted(self.alias[phrase] - {asker}) or sorted(self.alias[phrase])
                    if cands != [asker]:
                        m = PersonMention(phrase, cands)
                        if len(cands) == 1:
                            m.resolved, m.how = cands[0], "unique"
                        if all(x.surface != phrase for x in pq.mentions):
                            pq.mentions.append(m)
                    used.update(range(i, i + span))
                    i += span - 1
                    break
            i += 1

        # time window
        for j, t in enumerate(toks):
            nxt = toks[j + 1] if j + 1 < len(toks) else ""
            prv = toks[j - 1] if j else ""
            if t == "last" and nxt == "month":
                y, mth = (self.now.year, self.now.month - 1) if self.now.month > 1 else (self.now.year - 1, 12)
                pq.window = month_window(y, mth)
                used.update({j, j + 1})
            elif t == "this" and nxt == "month":
                pq.window = month_window(self.now.year, self.now.month)
                used.update({j, j + 1})
            elif t == "last" and nxt == "week":
                monday = (self.now - timedelta(days=self.now.weekday())).replace(hour=0, minute=0)
                pq.window = TimeWindow(monday - timedelta(days=7), monday)
                used.update({j, j + 1})
            elif t == "yesterday":
                day = self.now.replace(hour=0, minute=0) - timedelta(days=1)
                pq.window = TimeWindow(day, day + timedelta(days=1))
                used.add(j)
            elif t in MONTHS and (t not in AMBIGUOUS_MONTHS or prv in {"in", "during", "since", "from"}):
                mth = MONTHS[t]
                year = self.now.year if mth <= self.now.month else self.now.year - 1
                pq.window = month_window(year, mth)
                used.add(j)

        # sources
        for j, t in enumerate(toks):
            if t in SOURCE_WORDS:
                if SOURCE_WORDS[t] not in pq.sources:
                    pq.sources.append(SOURCE_WORDS[t])
                used.add(j)

        # intent
        if re.search(r"\b(first|originally|initially|original|earliest)\b", text):
            pq.intent = "earliest"
        elif text.startswith("when") or "what date" in text:
            pq.intent = "when"
        elif re.search(r"\bhow (many|much)\b|\btarget\b|\bgoal\b", text):
            pq.intent = "what_value"
        elif text.startswith("who"):
            pq.intent = "who"
        else:
            pq.intent = next((ANSWER_TYPE[t] for t in toks if t in ANSWER_TYPE), "find")

        # topic terms, with ordinal quarters normalized ("fourth quarter" -> q4)
        terms = []
        for j, t in enumerate(toks):
            if j in used:
                continue
            if t in ORDINAL_Q and j + 1 < len(toks) and toks[j + 1] == "quarter":
                terms.append(ORDINAL_Q[t])
                used.add(j + 1)
                continue
            if t in FIRST_PERSON or t in STOP or t in ANSWER_TYPE or (len(t) < 2 and not t.isdigit()):
                continue
            terms.append(t)
        pq.topic_terms = list(dict.fromkeys(terms))
        return pq
