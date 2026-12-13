"""Resolve equivalent monetary expressions and recover malformed spans."""

import re
from features import clean
from prices import mentions
from refine import similar

COMPOUND = re.compile(
    r"(?<!\d)\d{1,2}[., ]*(?:м|млн|милл?|миль|лям)[., ]*\d{2,3}\s*(?:т(?:ыс)?|к)\b", re.I
)
STATED = re.compile(
    r"(?:\bбюджет|мой предел|на руках|располагаю|у меня только|собрал|насобирал|могу дать|предлагаю|моя цена|максимум|потолок|наличными)(?: до| всего| сейчас| у меня| это| примерно)?$"
)
DEAL = re.compile(
    r"^(?:и по рукам|если готовы|давайте договоримся|и договорились|я готов купить|это предел|это мой бюджет|это потолок|это все что есть|это максимум)"
)


def context(c, messages):
    m = messages[c.turn]["text"]
    return clean(m[: c.start]).rstrip(" ,!:.-?")[-100:], clean(m[c.end :]).lstrip(" ,!:.-?")[:100]


def correction(a, b, msgs):
    # Consecutive near-identical messages with an added or deleted zero.
    if b.turn != a.turn + 1 or not a.number or b.number / a.number not in (0.1, 10):
        return False
    x = context(a, msgs)
    return len("".join(x)) >= 7 and context(b, msgs) == x and len(a.raw) != len(b.raw)


def literal(row, base):
    if base == "NONE":
        return base
    msgs = row["payload"]
    cs = mentions(msgs)
    matches = [c for c in cs if c.raw == base]
    if not matches:
        return base
    a = matches[0]
    line = msgs[a.turn]["text"]
    if row["vertical"] in ("Realty", "Transport"):
        for m in COMPOUND.finditer(line):
            if (
                m.start() <= a.start
                and a.end <= m.end()
                and m.group() != base
                and not re.search(r"метр|размер|ширин|высот|квадрат", clean(line))
            ):
                return m.group()
        if re.fullmatch(r"\d+(?:[,.]\d+)? +млн\.руб\.", base, re.I):
            return base[:-1]
        if re.search(r"\b(?:тысяч|миллион\w*) +руб/месяц$", base, re.I):
            return base.split("/")[0]
    for b in cs:
        if b.turn <= a.turn or b.raw == a.raw:
            continue
        if correction(a, b, msgs):
            return b.raw
        if not re.search(r"\d", b.raw) or not re.search(r"\d", a.raw):
            continue
        if abs(similar(b, a) - 1) > 1e-8:
            continue
        left, right = context(b, msgs)
        if re.search(
            r"\b(?:доплат\w*|доставк\w*|комисси\w*|другой|других|покупал|предлагали|не могу|скидк\w*)\b",
            left,
        ):
            continue
        if re.match(
            r"^(?:мало|час|дней|метр|предложили|не |минут|километр|доставк|тысяч дешевле|км\b|лет\b|штук)",
            right,
        ):
            continue
        if re.sub(r"\s+", "", a.raw.lower()) == re.sub(r"\s+", "", b.raw.lower()):
            continue
        if STATED.search(context(a, msgs)[0]) and len(a.raw) > len(b.raw):
            continue
        if re.match(r"миллион|тыс|тыщ|руб", right):
            continue
        if (STATED.search(left) and (not right or re.match("если|это", right))) or DEAL.search(
            right
        ):
            a = b
        elif (
            not left
            and not right
            and len(base) > len(b.raw)
            and re.search(
                r"заберу|приеду|заеду",
                " ".join(clean(m["text"]) for m in msgs[b.turn + 1 : b.turn + 3] if not m["side"]),
            )
        ):
            a = b
    return a.raw


def wording(rows, answers):
    return [literal(r, p) for r, p in zip(rows, answers, strict=True)]
