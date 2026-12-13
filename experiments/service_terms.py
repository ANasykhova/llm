"""Separate purchase terms from descriptions and fees in service conversations."""

import re

from features import clean, nearest
from prices import mentions
from wording import context

BUYBACK = re.compile(
    r"выкуп|скуп|готовы купить|забер[еу] (?:у вас|за)|готовы забрать|за данную цену|готовы приобрести"
)
DISCOUNT = re.compile(r"скидк|снижени|скинуть|доплат|аванс|задаток|доставк")
HARD_LIMIT = re.compile(
    r"(?:\bжелаемая(?: цена| сумма| стоимость)?|\bне меньше|в максиме|в идеале хочу)$"
)
DIRECT = re.compile(r"^хочу\b|^отдал[аи]? бы|^я бы отдал|^можно так\b|^не меньше\b|^все включено")
WANT_SERVICE = re.compile(
    r"хотел[аи]? бы|закажу|давайте|бюджет|укладыва|могу отдать|готов[аы]?|рассчитыва|у меня есть|ищу|записаться|запишите|за эти деньги|куплю|сделаете"
)


def reconsider(row, old, pred, scores):
    if row["vertical"] != "Services":
        return pred
    msgs = [dict(m, clean=clean(m["text"])) for m in row["payload"]]
    cs = mentions(msgs)
    if len(cs) != len(scores):
        raise ValueError("Inconsistent number of scores")
    matches = [i for i, c in enumerate(cs) if c.raw == pred]
    if matches:

        def unrelated(i):
            c = cs[i]
            left, right = context(c, msgs)
            phrase = left + " # " + right
            if re.search(
                r"\b(?:за |в )?минут за #|# (?:это )?за что|# цена за что|# какая скорость|# что будет|что я получаю за #|# не уложусь|# реально перегиб|# я лучше нов|вы указали цен|# стоит этот|за # делают|в другом объявлении за #|разве не #|(?:нашли|нашел|нашла)(?: ровно| равно)? за #|не выйдет дороже #|вы мне # (?:предлага|даете)|# черных и белых",
                phrase,
            ):
                return True
            # A bare question about a listed fee does not commit the customer.
            if (
                scores[i] < 0.1
                and re.search(r"\b(?:цена|стоимость|тариф)$", left)
                and not right
                and "?" in msgs[c.turn]["clean"]
                and not any(WANT_SERVICE.search(m["clean"]) for m in msgs if not m["side"])
            ):
                return True
            if re.match(r"^(?:г|года|год)\b", right) and 1980 <= c.number < 2030:
                return True
            if (
                re.search(
                    r"\b(?:киа|kia|форд|лада|ford|ваз) ?(?:рио|фокус|rio|focus|гранта|приора)?$",
                    left,
                )
                and c.number < 10
                and c.scale == 1
            ):
                return True
            if re.search(r"до$", left) and re.match("00 дать ответ", right) and c.number < 24:
                return True
            return False

        if all(unrelated(i) for i in matches):
            return "NONE"
        return pred
    if pred != "NONE":
        return pred
    offers = []
    for i, c in enumerate(cs):
        left, right = context(c, msgs)
        if not re.search(r"\d", c.raw) or c.value < 3 or DISCOUNT.search(left[-20:]):
            continue
        prev = nearest(msgs, c.turn, -1, True)[-155:]
        later = " ".join(m["clean"] for m in msgs[c.turn + 1 :] if m["side"])[:400]
        score = scores[i]
        # Keep a first message when the parties explicitly negotiate a buyback.
        if (
            old == c.raw
            and score >= 0.15
            and (
                (
                    BUYBACK.search(later)
                    and re.search(
                        r"интересует|торг уместен|прода[её]м|продам|продаю", msgs[c.turn]["clean"]
                    )
                )
                or (
                    score >= 0.6
                    and re.search(r"отдам за$", left)
                    and re.match("интересен|интересует", right)
                )
            )
        ):
            offers.append(i)
        if (
            old == c.raw
            and BUYBACK.search(prev)
            and re.search(r"(?:к сожалению |увы )?нет.*предложили за$", left)
            and not right
        ):
            offers.append(i)
        if (
            score >= 0.12
            and (HARD_LIMIT.search(left) or DIRECT.search(right))
            and not re.search(
                r"минут|час|дн[яе]|метр|сотк|кг|процент|литр|достав", left[-20:] + right[:25]
            )
        ):
            offers.append(i)
    return cs[max(offers, key=lambda i: (scores[i], cs[i].turn))].raw if offers else pred


def adjust(rows, original, current, frame, raw, offset):
    scores = {}
    for chat, p in zip(frame.chat, raw, strict=True):
        scores.setdefault(chat - offset, []).append(p)
    return [
        reconsider(row, a, b, scores.get(i, []))
        for i, (row, a, b) in enumerate(zip(rows, original, current, strict=True))
    ]
