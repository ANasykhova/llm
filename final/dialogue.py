"""Reconcile competing offers using the attribution and terms of each mention."""

import re
from collections import defaultdict
from features import nearest, clean
from prices import mentions
from refine import similar, complete

BUDGET_QUESTION = re.compile(
    r"бюджет|на какую сумму|в какую сумму|на что рас+читыва|"
    r"сколько планируете потратить|за сколько готовы|в какую цену ищете|какая сумма у вас|какую сумму готов"
)
BOOKING = re.compile(
    r"время|приехать|смотреть|подъехать|просмотр|во сколько|записаться|часов|утра|вечера"
)
MONEY = re.compile(r"тыс|тыщ|[₽$€]|руб|млн|миллион|лям|[ктр]$", re.I)
NUMBERED_UNITS = re.compile(
    r"км\b|м2|кв\b|кг\b|минут|час|досок|дня|дней|соток|эт[ау]|размер|процент|шт\b|штук|"
    r"сантим|лет\b|метров|недел|суток|взросл|чел|январ|февра|март|апрел|мая|июн|июл|август|сентябр|октябр|ноябр|декабр"
)
EXTRA = re.compile(
    r"доплат|залог|перв(?:ый|оначальн\w*) взнос|скидк|комисси[июя]|предоплат|задаток|доставк[уа]|аванс"
)


def strip(s):
    return s.strip(" \n!?.,:—+()…")


def words(msgs, c):
    text = msgs[c.turn]["text"]
    left = strip(clean(text[: c.start]))[-115:]
    right = strip(clean(text[c.end :]))[:115]
    return left, right


def veto(c, msgs, vertical):
    """Distinguish a quote or a non-price number from a buyer bid."""
    left, right = words(msgs, c)
    prev = nearest(msgs, c.turn, -1, True)[-180:]
    earlier = nearest(msgs, c.turn, -1, False)[-135:]
    raw = clean(c.raw)
    statement = f"{left} # {right}".strip()
    if re.match(r"\d{1,2}:\d\d\b", raw):
        return True
    if (
        re.fullmatch(r"(?:[01]?\d|2[0-3])[.][0-5]\d", raw)
        and BOOKING.search(" ".join([prev, left, right, earlier]))
        and vertical != "Transport"
    ):
        if not re.search(r"\bза #|предлагаю #|# (?:заберу|могу дать|готов)", statement):
            return True
    if re.search(
        r"\b(?:оплата|оплатить|плачу) (\d+)\s*/\s*\1\b", msgs[c.turn]["clean"]
    ) and re.search(r"оплата #|оплата \d+/#|оплата \d+/ #", statement):
        return True
    if re.search(
        r"как (?:оплатить|считается)|во сколько обойдется|сколько обойдется", left
    ) and re.fullmatch(r"\d+(?:,\d+){2,}", raw):
        return True
    if re.search(r"^срочно на|^авито оценка|^первый взнос|^первоначальный взнос", right):
        return True
    if raw == "2" and re.search(r"\d\s*м$", left):
        return True
    if re.search(r"\b(?:после|к|на|до) \d{1,2}[-–:]$", left) and raw == "00":
        return True
    if raw in ("тысяч", "тыщи", "тысячи", "тыс", "рублей", "тыс р") and re.fullmatch(
        r"[\d., ]+", earlier
    ):
        return True
    if re.search(
        r"^(?:этажк|января|февраля|марта|апреля|июня|июля|августа|сентября|октября|ноября|декабря|за что\b|не продашь\b|не продать\b|никто не купит|вообще никто не|неберут|в цене уступить|зачем|кто будет брать)",
        right,
    ):
        return True
    if re.search(
        r"(?:\bпочему за|\bза что там|\bза что|\bстрого|написано|написана цена|не прошу(?: \w+){0,2} за|(?:первый|первоначальный) взнос(?: до)?|ремонт.{0,21}максимум|с доплатой|цена была ближе к|в объявлении цена|на самом деле цена была|новый дом за|мотор)$",
        left,
    ):
        return True
    if re.search(
        r"обычно (?:максимум|стоит|в районе)|(?:был[аио]? бы|если бы) (?:\w+ ){0,4}(?:не бит[аояы]*|без дефектов|нов[ыоа]\w*|цел[ойаы]\w*)",
        left,
    ):
        return True
    if re.match(
        r"(?:я )?не смогу (?:купить|отдать|забрать)|(?:это )?очень дорого|это дорого|это слишком дорого|не продашь|не стоит таких денег|зачем вы|непродешевите|не берут за|возмут непродешевите",
        right,
    ):
        return True
    if re.search(
        r"^(?:в месяц )?это (?:с |вместе с |включая )|^за весь (?:дом|объект) или", right
    ) and not re.search(r"готов|хочу|забер|возьм|предлож|даю", left):
        return True
    if re.search(
        r"реально за # можно купить|почему.{0,14}за # отдаете|(?:какая|правильная) цена.{0,22} #",
        statement,
    ) and re.search(r"фейк|обман|почему|подвох|указано", statement):
        return True
    if re.search(r"не менее #", statement) and re.search(
        "комисси|вознагражден|агент по недвижимости|процент от стоимости|% от стоимости",
        earlier + " " + left,
    ):
        return True
    if re.search(
        r"оплата # / ?\d+|получается за (?:\d+[-–])+#|(?:за|на) # (?:я )?сам (?:продам|купил)",
        statement,
    ):
        return True
    if re.search(
        r"приехал[аи]? за # готов[ыа]? был|за # (?:забрали|забрал[аи]? вчера)|за # сам купил\b|за # продают такие|вчера за # купил",
        statement,
    ):
        return True
    if re.search(r"^(?:\d+\s*)?(?:кв|квадрат|квадр\w*|м²)\s*(?:за)?$", left) and (
        "взнос" in nearest(msgs, c.turn, 1, True) or "правильная цена" in earlier
    ):
        return True
    if re.search(
        r"(?:не могу продать|не получится продать|сам продам|могу перепродать) (?:потом |даже )?за$",
        left,
    ):
        return True
    if vertical == "Realty" and re.search(
        r"(?:квадратов|кв м|м²|метров) (?:получается|выходит) за$", left
    ):
        if re.search(r"\bне \d+ (?:метр|кв|квадрат)", nearest(msgs, c.turn, 1, True)):
            return True
    if vertical == "Services":
        if (
            re.search(
                r"\b(?:какой вес|какой метраж|сколько (?:метров|километров|литров|квадратов|секций|вам лет|дней)|какой возраст|какой объем|какой рост|какой пробег)\b",
                prev,
            )
            and not left
            and not MONEY.search(raw)
            and not right
        ):
            return True
        if (
            re.search(r"бабушк[ае]$|дедушк[ае]$|маме$|папе$|возраст$", left)
            and c.number <= 100
            and not right
        ):
            return True
        if re.search(
            r"в прошлом году|в прошлый раз|покупал[аи]? за|выставлял[аи]? на продажу за", left
        ) and not re.search("бюджет|готов|низкая|хочу", left):
            return True
        if re.search(
            r"мастер предложил|один мастер сказал|не согласен|сумма доставк|я делал[аи]? за|средний чек",
            left,
        ):
            return True
        if re.search(
            r"получается за .{0,26}#|\bмодель за #|сколько стоит.{0,15}за #|стоимость от # актуальна|# (?:цена )?актуальна",
            statement,
        ) and not re.search(r"запишите|записаться|хочу|можно к вам", statement):
            return True
        if re.search(r"продам за #|отдам за #", statement) and re.search(
            r"уже забрали|уже продал", nearest(msgs, c.turn, 1, False)
        ):
            return True
        if re.search(
            r"средний чек|средняя выручка|проводите|сколько платежей|какой оборот|оборот в месяц",
            left + " " + prev,
        ) and not BUDGET_QUESTION.search(prev):
            return True
    if (
        re.search(r"созвон|позвон|звонить|встрети|покажете", left)
        and c.number <= 24
        and not MONEY.search(raw)
    ):
        return True
    if (
        re.match(r"\d{1,2}\s*[.]\s*00$", raw)
        and vertical == "Realty"
        and re.search(r"утро|вечер|до скольки|встреч|во сколько|завтра", left + " " + right)
    ):
        return True
    return False


def priority(c, msgs, vertical):
    """Rate evidence in explicit budget answers and replies with modified terms."""
    left, right = words(msgs, c)
    prev = nearest(msgs, c.turn, -1, True)[-210:]
    earlier = nearest(msgs, c.turn, -1, False)[-150:]
    statement = f"{left} # {right}".strip()
    raw = clean(c.raw)
    if (
        vertical == "Goods"
        and re.match(r"# (?:шт|за штуку|за шт|за единицу|за каждый)", statement)
        and MONEY.search(raw)
        and re.search("приобрести|купить|возьму", earlier)
    ):
        return 2
    if not re.search(r"\d", raw) or NUMBERED_UNITS.match(right) or re.match(r"[-–]\s*\d", right):
        return 0
    if (
        EXTRA.search(left[-26:])
        or EXTRA.match(right)
        or re.search(r"по времени|высот|размер|площад|через|человек|пробег", left[-24:])
    ):
        return 0
    if BUDGET_QUESTION.search(prev) and re.fullmatch(
        r"(?:(?:в идеале|в районе|ну|до|примерно|порядка|где то|где-то|у меня|ориентир|максимум|хотелось бы|около|я думаю|не больше|желательно|по цене|выходит|в пределах|наверное|рассчитываю|могу|на) ?)*",
        left,
    ):
        if (
            not re.search(r"обходится|обходиться|мне стоил|номер заказа|какой срок", right)
            and (c.number > 1 or c.scale > 1)
            and not re.search(
                r"метр|человек|год[ау]|дата|(?:сколько|какой) (?:возраст|метраж|площадь|объем)|какое число",
                prev[-52:],
            )
            and not re.match(
                r"не потяну|много|очень дорого|дорого|это цена|не смогу|за что|только доставка",
                right,
            )
        ):
            return 3
    if re.search(
        r"что (?:получится|сможете (?:предложить|собрать)) за #|какие (?:есть )?варианты до #",
        statement,
    ) and re.search(r"бюджет|дорог|попробую|стоимост|дешев", statement + " " + earlier):
        return 3
    if re.search(
        r"больше # не готов[ыа]? (?:платить|дать|отдать)|# (?:я )?могу заплатить|# (?:готов[ыа]? )?сразу могу дать|на руках только #|(?:отдать|предложить) могу максимум #",
        statement,
    ):
        return 3
    if re.search(
        r"^# (?:вам |тебе )?отдать (?:а )?оста|есть вариант # (?:вам |тебе )?отдать|(?:есть|собрал|смогу) # на руках",
        statement,
    ):
        return 2
    if re.search(r"край (?:это )?# (?:так же|также|верно|правильно)", statement) and re.search(
        r"уступ|торг|отдад|все таки|приед", earlier + " " + nearest(msgs, c.turn, 1, False)
    ):
        return 2
    if (
        re.search(
            r"(?:как вариант|в идеале|я бы смог|готов купить|могу взять|вполне могу|смогу|готов заплатить) (?:до |за )?#",
            statement,
        )
        and (c.scale > 1 or c.number >= 100)
        and re.search(r"цену|сумму|готов|купить|дорого|дешевле|бюджет", prev)
    ):
        return 2

    if re.search(
        r"(?:с номерами|с резиной|с дисками|без колес|за все сразу|за оба) #$", statement
    ) and re.search(r"цена|за сколько|сколько|готов|предлож|деньг", prev):
        return 2
    if vertical == "Services":
        if re.search(
            r"хотел[аи]? бы #$|по срочному #|отда[лм] бы за #|# приезжай(?:те)? забира(?:й|йте)|^# приеду$|если бы хотя бы стоило #|надеял[асься]* на [\d.,]+[-–]#$|(?:продаю за|оплата за работу|готовы оплатить|бюджет до|надеялся на|уже договорились на|договорились за|договорились на|сторговались на) #",
            statement,
        ) and (c.scale > 1 or c.number >= 50):
            return 2
        if re.search(
            r"на (?:карту|руки) #|# (?:бы дал|бы заплатил)|на # (?:не )?сойдемся|# (?:с нас|с вас инструмент)|по стоимости (?:максимум|хотелось бы) #",
            statement,
        ):
            return 2
        if (
            re.match(
                r"в(?:ы)? (?:за сколько|сколько хотите)|^какая ваша цена|на какую цену|по цене что",
                prev,
            )
            and raw
            and not left
            and not right
            and c.number >= 50
        ):
            return 2
        if (
            re.match(r"хотел[аи]? бы|хочу\b|если интересно|в идеале|приеду|за весь комплект", right)
            and MONEY.search(raw)
            and not left
        ):
            return 2
    return 0


def adjudicate(row, base, weights):
    msgs = [dict(m, clean=clean(m["text"])) for m in row["payload"]]
    bids = mentions(msgs)
    vertical = row["vertical"]
    if not bids:
        return base
    if len(bids) != len(weights):
        raise ValueError("Inconsistent candidate scores")
    if vertical == "Services":
        # Separate unsolicited sales advertisements from service orders.
        buyer = " ".join(m["clean"] for m in msgs if not m["side"])
        if re.search(r"\bраспродаю\b", buyer) or (
            re.search(r"\bпрода[её]м\b|\bпродам\b", buyer) and "торг уместен" in buyer
        ):
            if not re.search(r"могу (?:купить|заплатить)|бюджет|хочу заказать|отдадите", buyer):
                return "NONE"
    # An explicit combined budget can be split into two funding sources.
    if vertical == "Realty":
        for j, msg in enumerate(msgs):
            if msg["side"] or EXTRA.search(msg["clean"]):
                continue
            combo = re.search(
                r"\b(?:максимум|бюджет|есть только) (\d+(?:[.,]\d+)?(?: ?млн)? *\+ *\d{5,8})(?!\d)",
                msg["text"],
                re.I,
            )
            if combo and any(
                c.raw == base and c.turn == j and combo.start(1) <= c.start < combo.end(1)
                for c in bids
            ):
                return combo[1]
    if vertical == "Goods":
        # In a list of model–price pairs, the first number is an identifier.
        for j, msg in enumerate(msgs):
            if msg["side"] or not re.search(
                r"предложить|предлагаю|могу дать|готов купить|куплю", msg["clean"]
            ):
                continue
            starts = {
                m.end() for m in re.finditer(r"\bза +\d{3,5} +(?=\d{4,}\b)", msg["text"], re.I)
            }
            paired = [c for c in bids if c.turn == j and c.start in starts]
            if len(paired) >= 2 and len({c.turn for c in bids}) == 1:
                return max(paired, key=lambda c: c.value).raw
    allowed = [not veto(c, msgs, vertical) for c in bids]
    levels = [priority(c, msgs, vertical) if a else 0 for c, a in zip(bids, allowed, strict=True)]
    choices = [i for i, c in enumerate(bids) if allowed[i] and c.raw == base]
    if not choices and base != "NONE" and not any(c.raw == base for c in bids):
        return base
    if choices:
        best = max(choices, key=weights.__getitem__)
    else:
        active = [
            i
            for i in range(len(bids))
            if allowed[i] and (levels[i] >= 2 or (base != "NONE" and weights[i] > 0.18))
        ]
        if not active:
            return "NONE"
        best = max(active, key=lambda i: (levels[i], weights[i]))
    for i, c in enumerate(bids):
        if not allowed[i] or i == best:
            continue
        ref = bids[best]
        left, right = words(msgs, c)
        ratio = similar(c, ref)
        if (
            c.turn > ref.turn
            and c.scale >= 1000
            and 0.6 < ratio < 1
            and re.search(r"\bу меня (?:щас|сейчас|только|с собой|всего)$", left)
        ):
            if any(
                x.turn < ref.turn and similar(c, x) == 1 and weights[k] > 0.40
                for k, x in enumerate(bids)
            ):
                best = i
        elif (
            vertical == "Services"
            and c.turn > ref.turn
            and 0.5 < ratio < 1
            and re.search(
                r"за # (?:отдам|могу отдать)|# приезжай(?:те)? забира(?:й|йте)", f"{left} # {right}"
            )
            and re.search(r"дешевле|не продам|не отдам|меньше|минимум", msgs[ref.turn]["clean"])
        ):
            best = i
        elif (
            c.turn >= ref.turn
            and 1.001 < ratio <= 1.65
            and (
                levels[i] >= 2
                or re.search(
                    r"^(?:подкоплю|поднакоплю|под\w{3,9} немного|приеду|завтра приеду|сегодня приеду)",
                    right,
                )
            )
        ):
            best = i
        elif (
            c.turn > ref.turn
            and ratio == 1
            and (len(c.raw) >= len(ref.raw) or (right == "готов" and not left))
            and re.search(
                r"^(?:сегодня |завтра |сейчас )?(?:приедем|приеду|готов$|забираю$|сразу оформлю|есть$)",
                right,
            )
            and weights[i] > 0.2
        ):
            best = i
        elif (
            c.turn > ref.turn
            and ratio == 1
            and c.scale > ref.scale
            and re.search(r"^(?:у меня|налич|подумайте|могу дать|есть\b)", right)
            and not re.search(r"другие|такой|на авито|дальше|далеко", right)
        ):
            best = i
    chosen = bids[best]
    return complete(chosen, msgs)


def reconcile(rows, candidates, offset, answers):
    scores = defaultdict(list)
    for chat, score in zip(candidates.chat, candidates.score, strict=True):
        scores[chat - offset].append(score)
    return [
        adjudicate(row, ans, scores[i]) if i in scores else ans
        for i, (row, ans) in enumerate(zip(rows, answers, strict=True))
    ]
