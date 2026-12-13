"""Trace who introduced a price, and whether it is part of the negotiation."""

import re
from collections import defaultdict
from features import nearest, clean
from prices import mentions
from refine import similar
from dialogue import veto
from wording import context

CASH_BID = re.compile(
    r"наличн|наличк|возьму|заберу|дам за|заплачу|на руках|куплю|готов купить|готов платить|сниму|мой бюджет|максимум за|дает за"
)
ASKING = re.compile(
    r"^(?:(?:это|ваша|ваш|самая|у вас|уже|и|все же|таки) )*(?:край(?:няя)?|окончательная|последняя|минимальная|за оба или|за все или|за одну или|за штуку или|за комплект или|цена за все|вместе с|с доставкой или)"
)
TRADE = re.compile(r"обмен|бартер|доплат|поменя|меняетесь|поменяться")
DEFINITIVE = re.compile(
    r"могу предложить|могу отдать|даю|могу купить|договорились|приеду|взял бы|закажу|в наличии|заберу|все вместе|сегодня возьму"
)


def classify(c, msgs, owner, vertical):
    """Return a reason for excluding a quote, or an empty string."""
    left, right = context(c, msgs)
    text = msgs[c.turn]["clean"]
    prev = nearest(msgs, c.turn, -1, True)[-185:]
    before = " ".join(m["clean"] for m in msgs[: c.turn] if not m["side"])[-275:]
    sellers = " ".join(m["clean"] for m in msgs[: c.turn] if m["side"])[-175:]
    later = " ".join(m["clean"] for m in msgs[c.turn + 1 :] if not m["side"])[:240]
    echoed = any(s.turn < c.turn and abs(similar(s, c) - 1) < 1e-8 for s in owner)
    if vertical == "Realty":
        # A quoted split between mortgage and cash is a fraction, not a budget.
        if (
            re.search(r"ипотек|наличн|взнос", text)
            and re.search(r"\b\d{1,2} */ *\d{1,2}\b", text)
            and (re.search(r"\d{1,2} */$", left) or re.match(r"^/ *\d{1,2}\b", right))
        ):
            return "payment split"
    if re.search(
        r"поэтому (?:и )?(?:спросил|уточнил)|просто (?:спрашиваю|уточняю)", text + " " + later
    ):
        if re.search(
            r"у вас (?:стоял|был|висел)|раньше (?:был|стоял)|цена была", text + " " + later
        ):
            if not CASH_BID.search(text + " " + later) and (
                "?" in text or re.search(r"стоял[ао]?|был[ао]?", left)
            ):
                return "checking the previous listing price"
    if vertical == "Transport":
        # A previous sale or the seller's proceeds are not the buyer's funds.
        if re.search(r"как (?:же )?вы|у вас", left) and re.search(
            r"на руках.{0,30}после продажи|погасить долг|закрыть долг", right
        ):
            return "seller proceeds"
        if re.search(r"(?<!не )\bпродали\b|уже продан[ао]?\b", sellers) and left in (
            "за",
            "а за",
            "за сколько",
        ):
            if not right and "?" in text and not CASH_BID.search(later):
                return "question about a completed sale"
        # Exclude instalments only when the number belongs to the payment
        # schedule. An explicit offer for the car itself may include financing.
        history = before + " " + text
        monthly = re.search(r"(?:в|каждый|за) мес|ежемесяч|помесяч", history)
        if not re.search(r"аренд|прокат|под выкуп.{0,30}каждый месяц", history):
            if (
                re.search(r"если до$", left)
                and re.match("не заберут|не купят", right)
                and c.number <= 31
            ):
                return "deadline"
            if monthly and (
                re.search(r"\bпо(?: \d+[-–])?$", left)
                or re.match(r"^(?:в месяц|ежемесяч|каждый месяц|сразу могу дать)", right)
                or re.search(r"в месяц (?:могу (?:дать|давать|платить)|плачу)(?: около)?$", left)
            ):
                return "monthly instalment or deposit"
            if (
                monthly
                and re.match(r"^(?:сразу дам и по|могу дать сразу)", right)
                and not CASH_BID.search(left)
            ):
                return "deposit in instalment plan"
            if (
                re.match(
                    r"^(?:наличк\w* |сразу |отдам |наличк\w* отдам |в конце \w+[, ]+)?(?:а )?ост[ао]льн(?:ое|ые|ую)",
                    right,
                )
                and re.search(r"в рассроч|в мес|месяц|ост[ао]льные до|частями", right)
                and re.search(r"наличк|отдам|в конце|до \w+|по \d|месяц|частями", right)
                and not re.search(r"предлагаю|на руках|бюджет|заберу за|куплю за", left)
            ):
                return "first payment only"
    if echoed and not CASH_BID.search(text):
        if (
            ASKING.search(right)
            and ("?" in text or re.search(r"ваша|ваш|или", right))
            and not re.search("готов|устраив|забер|возьму|приеду|куплю|давайте", later)
        ):
            return "checking the seller's quote"
        if re.search(
            r"(?:я думал[аи]?|подумал[аи]?|я так понимаю|мне показалось).{0,30}за$", left
        ) and not re.search("если|готов|купить|можно", left):
            return "assumption about the listing"
        if re.search(r"дорого|не выезжаю|не поеду|не устраивает", later[:65]) and re.search(
            r"^это (?:край|цена)|^будет окончат", right
        ):
            return "declined quotation"
    if re.search(
        r"в какой валюте|в рублях или|это в российских|речь о рублях",
        before + " " + text + " " + later,
    ) and not CASH_BID.search(text):
        return "clarification of currency"
    if (
        re.search(r"чем (?:аргументирована|обоснована)|откуда такая цена|почему так дорого", before)
        and not left
        and not right
        and re.search("удив|офиг|афиг|дорог|за такие", later)
    ):
        return "price challenge"
    if re.search(
        r"^(?:это |я |точно |уже )?(?:не дам\b|не заплачу|никто не даст|не собираюсь платить|не буду покупать)",
        right,
    ):
        return "not willing to pay"
    if re.search(
        r"я не предлагаю (?:покупать|продавать)|я вам ничего не предлагаю|просто оцениваю", later
    ) and not CASH_BID.search(text):
        return "explicit disclaimer"
    if TRADE.search(before + " " + left + " " + sellers) and not CASH_BID.search(text):
        # The default subject remains the additional payment until an outright
        # purchase is proposed. A later short counteroffer can omit "доплата".
        if re.search(
            r"\bобмен|\bбартер|с доплатой|готовы доплатить", before + " " + sellers
        ) and re.search(r"доплат", before[-135:] + " " + sellers):
            if re.search(
                r"давайте(?: хотя бы| тогда)?$|максимум$|согласен на$|добавлю$|доплачу$|тогда$|могу дать$",
                left,
            ) and not re.search("отдад|заберу|куплю|налич|продад", right):
                return "continuing trade negotiation"
        if re.search(r"доплат", sellers[-90:]) and re.search(
            r"многовато|можно подумать|могу добавить|с меня", text
        ):
            return "trade difference"
        if (
            re.search(r"доплат|обмен", before)
            and re.search(r"(?:19[89]|20[012])\d\b", before[-32:])
            and not left
            and not right
            and re.search(r"цен[ау]|какой год", sellers)
        ):
            return "value of a traded car"
    if (
        re.search(r"^(?:меня )?интересует за$", left)
        and re.match(r"(?:а )?(?:есть ли торг|торг есть|возможен торг)", right)
        and re.search(r"какой|который|какая|которую", prev)
    ):
        return "identifying the listed item"
    if (
        re.search(r"готовы отдать за$", left)
        and re.search("как и ваш", right)
        and re.search("имею предложение|мне предложили|есть предложение", later)
    ):
        return "comparison with another item"
    if (
        re.search(r"^(?:это |и )?(?:с учетом|вместе с) доставк", right)
        or re.search(r"(?:с учетом|вместе с|с) доставк(?:и|ой).{0,10}$", left)
        and re.search("выйдет|выходит|получается", right)
    ):
        return "including shipping"
    if vertical == "Services":
        # Separate unprompted ads for products or work from a customer's order.
        if not prev and not re.search(
            r"бюджет|выкупите|примете|я хочу заказать|куплю|мне нужен|заплачу", text
        ):
            if (
                re.search(
                    r"^(?:здравствуйте[.,! ]*|добрый день[.,! ]*)?(?:вам )?не интересует ", text
                )
                and re.search(r"gb|гб|гц|мгц|ssd|hdd|телефон|ноутбук|диск", left)
                and not right
            ):
                return "unsolicited equipment offer"
            if re.search(
                r"пробег|состоянии|(?:19[89]|20[012])\d ?г|двигатель|дизель|без дтп",
                before + " " + text,
            ) and (
                left.endswith("за")
                and re.match(r"интересен|интересует|интересно", right)
                or re.search(r"по низу рынка|по низу рыночной цены", left)
                and re.search("продавал|выставлял", left)
            ):
                return "unsolicited vehicle listing"
            if re.search(
                r"продаю|продам|услуга будет стоить|могу вам предложить|могу отдать за", left
            ) and re.match(r"интересует|заберете|заинтересует", right):
                return "outbound sales pitch"
        if (
            re.search(
                r"(?:нашел|нашла) (?:более выгодное предложение|дешевле|подешевле)|уже (?:договорил[аи]?сь|заказал[аи]?)",
                before,
            )
            and left in ("", "за", "по")
            and not right
            and not re.search(r"бюджет|сделаете|хочу|заплачу|договоримся", later)
        ):
            return "separate transaction"
        if (
            re.search(r"сколько хотите скидк|на какую скидку|скидку какую|сколько скинуть", prev)
            and not left
        ):
            return "discount amount"
        if re.search(
            r"(?:в нескольких|другие|мне в другом|они мне|в другом месте).{0,18}(?:предложили|дают|сказали) за$",
            left,
        ) and not re.search(r"готов|соглас|уступ|хочу|договор|устроит", text):
            return "someone else's bid"
        if (
            not left
            and not right
            and re.search(
                r"готовы (?:вы )?продать|рассмотрите продажу|сами (?:за сколько )?продаете", prev
            )
            and not re.search("хочу купить|заказать|бюджет", before)
            and not re.search(r"не меньше|забирать|забирайте|отдам|готов отдать", later)
        ):
            return "requested selling price"
        if (
            not left
            and not right
            and re.search(r"интересно\?|интересует\?|нуж(?:но|ен)\?", before)
            and re.search(r"сколько хотите", prev)
            and re.search(r"на ходу|идеальном состоянии|без пробега|на запчасти", before)
        ):
            return "selling a vehicle"
    return ""


def new_bid(c, msgs, v):
    """Look for a commitment after a question or a change of terms."""
    left, right = context(c, msgs)
    if not re.search(r"\d", c.raw):
        return False
    prev = nearest(msgs, c.turn, -1, True)[-180:]
    after = nearest(msgs, c.turn, 1, False)[:200]
    response = nearest(msgs, c.turn, 1, True)[:130]
    if re.search(r"(?:\bпо|\bза|\bдо)$", left) and re.match(
        r"(?:меня |нас |мне )?(?:устраивает|подойдет|подходит|было бы нормально)\b", right
    ):
        if (
            not re.search("залог|аванс|доставк|доплат|оплатить част|комисси|взнос", left)
            and c.number >= 2
            and not re.search(r"с \d+ (?:по|до)$", left)
        ):
            return True
    if (
        v == "Realty"
        and re.match(r"^(?:это )?окончательно|^это край", right)
        and re.search(r"(?:мы |я )?(?:снимем|сниму|берем|заселимся|готовы заехать)", after)
        and not re.search(r"доплат|залог|комисси|аванс", left)
    ):
        return True
    if (
        v == "Realty"
        and re.search(r"(?:за месяц|месячная плата|стоимость аренды)(?: вперед)?$", left)
        and c.scale >= 1000
    ):
        future = " ".join(m["clean"] for m in msgs[c.turn + 1 :] if not m["side"])
        if re.search("без залога", future) and re.search(
            r"(?:оплатить|платить|привезти деньги|заплатить).{0,32}(?:сегодня|сейчас|через час)",
            future,
        ):
            return True
    if v == "Realty":
        # The tenant proposes paying the rent now and the deposit later.
        if (
            re.match(r"^сразу[?.,! ]+а? ?залог (?:через|в конце|потом|позже|в начале)", right)
            and re.search(
                "проживан|аренд", " ".join(m["clean"] for m in msgs[: c.turn] if m["side"])
            )
            and re.search("если|могу|предлагаю|давайте", left)
        ):
            return True
    if v == "Transport":
        if (
            re.search(
                r"^(?:с номерами|с резиной|с дисками|на литье|на зимней резине|без резины|с колесами|за все вместе|за весь комплект)$",
                left,
            )
            and not right
            and c.number > 1
            and re.search(r"не готов|мало|ниже|не продам|дороже|не отдам", response)
        ):
            return True
        if (
            re.fullmatch(r"\d(?:[.,]\d+)? *[мМ]", c.raw)
            and re.match(r"(?:устроит|устоит|наличка|предлагаю)", right)
            and re.search(
                "торг|налич|цена", " ".join(m["clean"] for m in msgs[: c.turn] if not m["side"])
            )
        ):
            return True
    if v == "Services":
        # A customer who confirms both price and booking date expresses agreement.
        if (
            re.search(r"^(?:хорошо|договорились|согласен|согласна|подходит|согласны)\b", left)
            and re.search(
                r"январ|феврал|март|апрел|мая|июн|июл|август|сентябр|октябр|ноябр|декабр", left
            )
            and re.search("тыс|руб|₽", c.raw, re.I)
            and re.search(r"\d[\d ]* ?(?:тр|тыс|р\b|руб|₽)", prev)
        ):
            return True
    return False


def resolve(row, ans, weights):
    v = row["vertical"]
    msgs = [dict(m, clean=clean(m["text"])) for m in row["payload"]]
    cs = mentions(msgs)
    if not cs:
        return ans
    if len(cs) != len(weights):
        raise ValueError("Inconsistent candidate scores")
    if ans != "NONE" and all(c.raw != ans for c in cs):
        return ans
    if ans == "NONE":
        for c in reversed(cs):
            if new_bid(c, msgs, v):
                return c.raw
        return ans
    owner = mentions([dict(m, side=not m["side"]) for m in msgs])
    keep = [i for i, c in enumerate(cs) if c.raw == ans]
    if all(classify(cs[i], msgs, owner, v) or veto(cs[i], msgs, v) for i in keep):
        for i in keep:
            c = cs[i]
            if classify(c, msgs, owner, v) == "not willing to pay":
                # A rejected old offer followed by a revised range and "край".
                for b in cs[i + 1 :]:
                    if re.search(r"\d\s*[-–—]\s*$", msgs[b.turn]["text"][: b.start]) and nearest(
                        msgs, b.turn, 1, False
                    ) in {"край", "максимум", "это максимум"}:
                        return b.raw
        eligible = []
        for i, c in enumerate(cs):
            if c.raw == ans or classify(c, msgs, owner, v) or veto(c, msgs, v):
                continue
            left, right = context(c, msgs)
            if (
                v == "Transport"
                and re.search("могу заплатить$|готов заплатить$", left)
                and re.search(r"^а [\d ]+ по .{1,20}в месяц", right)
            ):
                return c.raw
            if weights[i] > 0.48 or (
                weights[i] > 0.16
                and (
                    re.match(r"^(?:обсуждаем|реально|в наличные|устроит|можно обсудить)", right)
                    or DEFINITIVE.search(right)
                )
            ):
                eligible.append(i)
        if not eligible:
            return "NONE"
        return cs[max(eligible, key=weights.__getitem__)].raw
    return ans


def negotiate(rows, frame, offset, answers):
    scores = defaultdict(list)
    for chat, score in zip(frame.chat, frame.score, strict=True):
        scores[chat - offset].append(score)
    return [
        resolve(r, p, scores[i]) if i in scores else p
        for i, (r, p) in enumerate(zip(rows, answers, strict=True))
    ]
