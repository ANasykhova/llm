"""A second pass over ambiguous decisions. No identifiers or labels are used."""

import re
from collections import defaultdict

from dialogue import veto
from features import clean, nearest
from negotiation import classify
from prices import mentions
from wording import context

BUDGET = re.compile(
    r"(?:наш|мой|весь|какой|предельный)?\s*бюджет(?: на \w+)?(?: до| около| примерно)?$|"
    r"\b(?:желаемая(?: цена| сумма| стоимость)?|цена покупки|в максиме|в идеале хочу|"
    r"у меня только|ориентируюсь на|бюджет позволяет|предлагаю стоимость|рассчитывали на)$"
)
BID_END = re.compile(
    r"^(?:хочу\b|отдал[аи]? бы|я бы отдал|не меньше\b|вполне адекватн|"
    r"была бы идеальн|наличкой|устроит|если интересно|договоримся|вечером я приеду)"
)
NON_PRICE = re.compile(
    r"\b(?:доплат\w*|аванс|задаток|скидк\w*|оплатить доставку|взнос|с залогом|кредит|"
    r"предоплат\w*|стоимость доставки|размер\w*|выставлял\w*|пробег)\b"
)
MEASURE = re.compile(
    r"^(?:см|мм|м2|кв|км|кг|дней|сотк\w*|куб\w*|штук\w*|шт|месяц\w*|года?|"
    r"час\w*|минут\w*|лет|гигабайт\w*|гб|gb|метр\w*|дюйм\w*|тонн\w*|чел\w*)\b"
)
TRADE = re.compile(r"обмен|меняю на|с доплатой|доплатит|доплачу")
ASK = re.compile(
    r"сколько хот|сколько прос|ваша цена|желаем\w* (?:цен|сумм)|какой бюджет|"
    r"сколько готовы|на сколько рассчиты|цен[ау] за|какая цена|в какую сумму"
)
WANTS = re.compile(
    r"хотел[аи]? бы|закажу|давайте|бюджет|укладыва|могу отдать|готов[аы]?|рассчитыва|"
    r"у меня есть|ищу|записаться|запишите|за эти деньги|куплю|сделаете|по рукам|соглас[еан]"
)
NO_PRICE_QUESTION = re.compile(
    r"^(?:это )?за что|^цена за что|^что будет|^что входит|^все предлагают|^стоит этот|"
    r"^не уложусь|^я лучше нов|^реально перегиб|^разве не|^(?:черных|белых|красных|синих|зеленых) и (?:черных|белых|красных|синих|зеленых)|^какая скорость"
)
RATE = re.compile(r"/(?:кг|час|ч|м[²2]|кв\.?\s*м|шт|сутки|смена|рейс)\b", re.I)


def reject(c, messages, category, confidence, p, window, buyer):
    left, right = context(c, messages)
    tail = messages[c.turn]["text"][c.end :]
    if category == "Transport" and re.fullmatch(r"[\d .,]+", c.raw):
        if re.match(r"^(?:км )?(?:запас хода|пробег[а]?(?: у| на)?\b)", right):
            if not re.search(r"\b(?:за|предлагаю|куплю|даю|дам|бюджет)$", left):
                return "mileage"
    # A partial up-front payment does not determine the full transaction price.
    if re.match(r"^(?:могу|отдам|дам|внесу|заплачу|есть|плачу|готов дать) сразу\b", right):
        if re.search(
            r"\b(?:остаток|остальн\w*)\b.{0,34}(?:рассрочк|потом|частями|позже|в месяц)", right
        ):
            return "deposit"
    if category != "Services" or confidence > 0.36:
        return None
    if NO_PRICE_QUESTION.search(right) or re.search(
        r"что (?:я )?получаю за$|в другом объявлении за$|не выйдет дороже$|"
        r"все за$|говорят$|вы указали цен\w*$|времени до$|вы мне$",
        left,
    ):
        return "comparison"
    if (
        re.search(r"\b(?:цена|стоимость|тариф)$", left)
        and not right
        and "?" in tail
        and max(p, window) < 0.20
        and not WANTS.search(buyer)
    ):
        return "tariff_question"
    if 1960 <= c.number <= 2035 and re.match(r"^г(?:од[ау]?)?\b", right):
        return "year"
    if (
        re.search(
            r"\b(?:kia|киа|ford|форд|лада|ваз|nikon|canon|самсунг|айфон)"
            r"(?: [а-яa-z]+)?$",
            left,
        )
        and c.number < 1000
        and c.scale == 1
    ):
        return "model"
    if c.number <= 24 and (
        re.match(r"[.: ]+00\b", tail) or (re.search("до$", left) and re.match("00 дать", right))
    ):
        return "hour"
    if (
        p < 0.25
        and window < 0.25
        and not left
        and re.match("^(?:сутки|смена|час)$", right)
        and "?" in tail
    ):
        return "tariff_question"
    return None


def evidence(c, messages, owner, category, confidence, p, window, old, buyer, merchant):
    if not re.search(r"\d", c.raw) or not c.value or ":" in c.raw:
        return None
    left, right = context(c, messages)
    text = messages[c.turn]["clean"]
    prev = nearest(messages, c.turn, -1, True)[-165:]
    reply = nearest(messages, c.turn, 1, True)[:125]
    if (
        MEASURE.match(right)
        or NON_PRICE.search(left[-26:])
        or re.search(
            r"^(?:дорог|много|скид|торг на|не готов|не смо|не потян|это дорого|мало|слишком)", right
        )
    ):
        return None
    if re.search(r"в кредит|в счет обмен|с вашей доплатой", text):
        return None

    # Verify a price that survived the earlier pass but was lost after a veto.
    if (
        old
        and confidence > 0.60
        and re.fullmatch(r"(?:(?:здравствуйте|добрый день|доброе утро)[.,! ]*)?за", left)
        and not right
    ):
        if (
            "?" in text
            and re.search(r"\bнет\b|мало|не сдам|не продам", reply)
            and not TRADE.search(buyer)
        ):
            return "short_bid"
    if (
        category == "Realty"
        and old
        and re.search(r"за$", left)
        and re.match(r"(?:арендовать|снять|заселиться)\b", right)
    ):
        if re.search(r"\bможно\b|можем ли", left) and p > 0.22:
            return "rent_request"
    if (
        category == "Goods"
        and old
        and p > 0.16
        and re.search(r"(?:взять|забрать|заказать) за$", left)
    ):
        if not right and re.search(r"лучше|пожалуй|тогда|решил", left):
            return "choice"
    if category == "Services":
        if (
            confidence > 0.12
            and p > 0.08
            and re.search(
                r"(?:оплата|по оплате|предлагаю стоимость|платим|думали за|смотрели за|думал за)$",
                left,
            )
            and not re.search(r"доставк|аванс|предопл|взнос|счет|кредит", text)
        ):
            if (
                re.match(r"^(?:по времени|за все|за работу|за заказ|сможете|за час)", right)
                or not right
            ):
                return "requested_cost"
        if (
            confidence > 0.12
            and p > 0.09
            and re.match(r"^(?:я готов|можно так|но давайте|но не \d)", right)
            and not re.search("отказ|дорого для меня", text)
        ):
            return "conditional"
        if (
            confidence > 0.15
            and p > 0.09
            and re.search("предложили|озвучили|нашла|нашел", text)
            and re.search(
                "буду делать|уже заплатил|я лучше с ними|другая скупка|если вы согласны", buyer
            )
        ):
            if not re.search(r"доставк|скидк|за материал", text) and not re.match(
                "^(?:дорого|много)", right
            ):
                return "accepted_alternative"
        # A request to perform the work within the upper end of a proposed interval.
        if (
            old
            and confidence > 0.36
            and re.search(r"\d+\s*[-–—]\s*$", messages[c.turn]["text"][: c.start])
        ):
            if re.search(
                r"(?:можно|реально|получится) (?:сделать|уложиться|выполнить)|"
                r"можно (?:ли )?будет сделать|сможете (?:сделать|выполнить)",
                right,
            ):
                return "range"
        if (
            old
            and confidence > 0.32
            and re.search(r"за$", left)
            and re.search(
                r"(?:внес|внесла|внесли|внесен\w*|перевел\w*|сделал\w*) (?:уже )?(?:предоплат|аванс)|уже (?:заказал|оплатил)",
                buyer,
            )
            and not right
        ):
            return "committed_budget"
        # Buyback services often negotiate the client's asking price.
        # Distinguish an explicit bargain from a cold advertisement.
        if old and confidence >= 0.85 and not TRADE.search(buyer):
            if (
                re.search(r"(?:отдам|отдать|продам|уступлю) за$", left)
                and p >= 0.55
                and window > 0.4
                and re.search(r"интерес|забер|возьм|готов", right)
                and re.search(r"нет|дорого|много|цена|не интерес", reply)
            ):
                return "buyback_offer"
            if (
                re.search(r"торг уместен|готов уступить|возможен торг", buyer)
                and re.search(r"выкупить|готовы купить|заберем|скупаем", merchant)
                and p > 0.12
            ):
                return "negotiated_buyback"
    block = classify(c, messages, owner, category) or veto(c, messages, category)
    if block or TRADE.search(text) or NON_PRICE.search(right[:18]):
        return None
    if (confidence > 0.32 or p > 0.14) and (BUDGET.search(left) or BID_END.search(right)):
        if not re.search(
            r"(?:что входит|рассчита[йт]|меньше чем|раньше|уже был|не могу|был запуск)", text
        ):
            return "limit"
    if confidence < 0.56 or max(p, window) < 0.30 or (p < 0.22 and not right and left):
        return None
    if re.search(
        r"доставк[ауи]|курьер|пересылк|в другом месте|подвинулись|покупал|предлагают|заказывал",
        buyer,
    ):
        return None
    if re.search(
        r"купил(?:а|и)? (?!б)|выставлю|продам|не готов|не буду|не интересно", right
    ) or re.search(r"цена была|раньше|уже купил|покупал|со скидкой", left):
        return None
    if (
        not left
        and not right
        and window > 0.40
        and (
            ASK.search(prev)
            or re.search("желаемая|по цене|за сколько|сколько стоит|предложите", buyer)
        )
    ):
        return "reply"
    if re.search(r"\b(?:за|предлагаю|могу дать|дам|до)$", left):
        if re.match(
            r"^(?:договор|хотя бы|хотябы|отда[дш]|готов|купил[аи]? б|могу приехать|заберу|хочу|сниму)",
            right,
        ):
            return "offer"
        if (
            not right
            and window > 0.34
            and not re.search(r"в объявлении|покупал|предлагают|наш[её]л|продал", left)
            and re.search(r"забрать|рассмотрите|готов купить|пожалуйста|заберу|торг есть", buyer)
        ):
            return "offer"
    if window > 0.43 and re.search(
        r"(?:торг есть|сделаете|приеду заберу|на руки|хочу купить|могу предложить)", buyer
    ):
        if re.search(r"^мб|^за |^вечером|^приеду", right):
            return "offer"
    return None


def revisit_limit(cs, chosen, messages, buyer, confidence):
    """Distinguish a hard limit on the item from the total with other costs."""
    if len(cs) < 2 or confidence < 0.45:
        return None
    for j in chosen:
        c = cs[j]
        if not c.number:
            continue
        for other in cs:
            if other.raw == c.raw or not other.number or not re.search(r"\d", other.raw):
                continue
            ratio = other.value / c.value
            factor = min((0.000001, 0.001, 1, 1000, 1000000), key=lambda k: abs(ratio * k - 1))
            if not 0.65 <= ratio * factor < 1:
                continue
            left, right = context(other, messages)
            if re.match(r"^край могу предложить", right):
                if other.turn > c.turn or re.search(r"с учетом доставки|вместе с доставкой", buyer):
                    return other.raw
            if re.search(r"(?:край|максимум|предел)$", left):
                if re.match(r"^рас+читывал", right) and re.search(
                    r"позволить не мог|не потяну|больше нет", buyer
                ):
                    return other.raw
                if re.search(r"у меня.{1,24}на руках", right) and re.search(
                    "дорог[ау]|бензин|расход", buyer
                ):
                    return other.raw
            if re.search(r"(?:могу купить|беру|куплю) за$", left) and re.search(
                r"вся сумма|наличн", right
            ):
                if other.turn < c.turn and re.search(r"кредит.{0,30}одобр|если одобрят", buyer):
                    return other.raw
    return None


def clarified(cs, chosen, messages, current):
    """A later concrete instruction can supply an unambiguous unit for a bare number."""
    if not re.fullmatch(r"[\d .,]+", current):
        return None
    initial = cs[chosen[0]]
    for c in reversed(cs):
        if c.turn <= initial.turn or c.value != initial.value or c.raw == current:
            continue
        if not re.search(r"₽|руб|млн|миллион|тыс", c.raw, re.I):
            continue
        left, right = context(c, messages)
        if not (left or right) or re.match(
            r"^(?:я )?(?:у вас )?(?:заберу|закажу|оплачу|оформлю)", right
        ):
            if not re.search(r"купил|взял|раньше|мне предлагали", left):
                return c.raw
    return None


# Separated punctuation may be part of a price. Stop before a sentence
# boundary, so an abbreviation like "т.к." cannot turn into a currency.
SEPARATED_UNIT = re.compile(
    r"[ \t]*[.,][ \t]+(?:тыс(?:яч)?|т|млн?|мил|миллион(?:а|ов)?)"
    r"(?:\.?[ \t]*(?:₽|р(?:уб(?:лей)?)?))?(?=[ \t]*(?:$|[!?]|\.(?:\s|$)))",
    re.I,
)


def extend(c, text, category):
    tail = text[c.end :]
    if category == "Realty" and re.search("руб|тыс|₽|т[.]?р|млн", c.raw, re.I):
        rate = re.match(r"/(?:м[²2]|кв\.?\s*м)\b", tail, re.I)
        if rate:
            return text[c.start : c.end + rate.end()]
    if re.fullmatch(r"[\d .,]+", c.raw):
        unit = SEPARATED_UNIT.match(tail)
        if unit:
            return text[c.start : c.end + unit.end()]
    return None


def one(row, current, previous, confidence, scores, local):
    category = row["vertical"]
    messages = [dict(m, clean=clean(m["text"])) for m in row["payload"]]
    cs = mentions(messages)
    if len(cs) != len(scores) or len(cs) != len(local):
        raise ValueError("Span order mismatch")
    buyer = " ".join(m["clean"] for m in messages if not m["side"])
    merchant = " ".join(m["clean"] for m in messages if m["side"])
    if current != "NONE":
        chosen = [j for j, c in enumerate(cs) if c.raw == current]
        if not chosen:
            return current, "keep"
        reasons = [
            reject(cs[j], messages, category, confidence, scores[j], local[j], buyer)
            for j in chosen
        ]
        if all(reasons):
            return "NONE", reasons[0]
        limit = revisit_limit(cs, chosen, messages, buyer, confidence)
        if limit:
            return limit, "item_limit"
        with_unit = clarified(cs, chosen, messages, current)
        if with_unit:
            return with_unit, "clarify"
        for j in chosen:
            c = cs[j]
            extended = extend(c, messages[c.turn]["text"], category)
            if extended:
                return extended, "separated_unit"
        if category == "Services":
            for j in chosen:
                c = cs[j]
                text = messages[c.turn]["text"]
                rate = RATE.match(text[c.end :])
                if rate and re.search(
                    r"бюджет|рас+чит|уложи|предлагаю|готов платить|ставк", buyer + " " + merchant
                ):
                    return text[c.start : c.end + rate.end()], "rate"
                if (
                    re.match(r"ка\b", text[c.end :], re.I)
                    and re.search(r"\bза\s*$", text[: c.start], re.I)
                    and re.search(r"договор|отдад|забер|уступ|купл", text[c.end :], re.I)
                ):
                    return text[c.start : c.end + 2], "slang"
        return current, "keep"
    if not cs:
        return current, "keep"
    owner = mentions([dict(m, side=not m["side"]) for m in messages])
    alternatives = []
    for j, c in enumerate(cs):
        why = evidence(
            c,
            messages,
            owner,
            category,
            confidence,
            scores[j],
            local[j],
            c.raw == previous,
            buyer,
            merchant,
        )
        if why:
            alternatives.append((scores[j] + local[j], c.turn, c.raw, why))
    if alternatives:
        _, _, answer, reason = max(alternatives)
        return answer, reason
    return current, "keep"


def verify(rows, frame, offset, current, previous, gate, scores, spans):
    indices = defaultdict(list)
    for j, chat in enumerate(frame.chat):
        indices[chat - offset].append(j)
    answers, reasons = [], []
    for i, r in enumerate(rows):
        if not indices[i]:
            answer, reason = current[i], "keep"
        else:
            answer, reason = one(
                r, current[i], previous[i], gate[i], scores[indices[i]], spans[indices[i]]
            )
        answers.append(answer)
        reasons.append(reason)
    return answers, reasons
