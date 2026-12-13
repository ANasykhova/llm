"""Second pass over buyer utterances and the seller's response."""

import re
from collections import defaultdict
from math import log

from features import nearest, clean
from prices import mentions

# The marker @ represents a single candidate or the high end of a range.
STRONG = re.compile(
    r"\b(?:за|до|на|по) @ (?:(?:я|можно|будет|вы|сегодня|на|запас|бы|думал|мы|все|его|сразу|завтра|еще|то|сейчас|его|их|не|хотя|вместе|наверное) ){0,3}(?:бы (?:взял|забрал|купил|взяли|купили)|"
    r"думал взять|хочу взять|сойд[её]м|можем договор|отдод|отда[дштй]|забер|забра|отправи|сможем договор|взяли бы|взял[аи]? бы|купил[аи]? бы|"
    r"решит[еь]|будете согласн|продад|сдадите|уступите|подума[лй]|согласитесь|сделаете|поедете|"
    r"не как|ни как|никак|договоримся|отдадите|сойдет|рас+мотрит|приеду|закажу|беру)|"
    r"\b(?:можно купить|забрал[аи]? бы|сниму|беру|возьму|заберу|куплю|если решите продавать|интерес появится|"
    r"хочу купить|выкуплю|могу предложить|могу дать|давайте договоримся|продадите|договоримся|готовы отдать)"
    r"(?: [а-я]+){0,3} (?:за |по |до |на )@(?: |$)|"
    r"\b(?:готов[аы]? (?:заплатить|платить|отдать|потратить)|я предложил|наскреб|насобирал|наковырял|"
    r"готов предложить|жел[ао]емая цена|смогу предложить|могу только|могу за|"
    r"даю|да[мю] за|предлагаю|моя цена|[ау]ступить до|скидку до|снизить до|можете до|рас+матриваю до|"
    r"на руках есть|есть на руках|в сторону|в бюджет|сейчас есть только|всего есть)"
    r"(?: (?:только|чуть|больше|вам|еще|вот|ну|за|до)){0,2} @|"
    r"@ (?:это |у меня |на сегодня |самый |это самый |вот |я |только |сегодня |рублей |и |если |могу |вы ){0,3}"
    r"(?:максим(?:ум|ально\b)|это норм|норма\b|адекватная цена|на руках|на руки\b|на карте есть|есть пока|наскреб|"
    r"и по рукам|заберу|забираю|беру\b|возьму|предлагаю|могу предложить|могу дать|готов забрать|"
    r"даю\b|взял[аи]? бы|если решите|не сойдемся|устроит вас|не рас+матриваете|в наличии готов|"
    r"сможем договор|отдадите|продадите|забрал бы|купил бы|надумаете|договоримся)"
)
BAD = re.compile(
    r"\b(?:доплат\w*|скидк[ауи]|доставк[аиу]|ремонт|скин[ьу]\w*|комисс\w*|пробег\w*|"
    r"предоплат[ау]|залог|первый взнос|срок\w*|месяц\w*|взнос|сбросить|размер\w*|рассрочку|"
    r"уже купил\w*|продал[аи]?|уже взял[аи]?|докину|аванс|обмен|сверху)(?: [а-я]+){0,3} @|"
    r"@ (?:процент|шт\b|штук|лет\b|доставк|скидк|сверху|доплат|по м|платеж|дешевле|"
    r"сброс|скин[уь]|январ|февра|март|апрел|мая|июн|июл|август|сентябр|октябр|ноябр|декабр|"
    r"год|соток|эт[ау]|года|месяц|мес\b|час|дн|челов|минут|дет|сут|комн|штук|квартир|рублей дешевле|недел|мин\b|пачек|пачк|числ|день\b|кв\b|стул|размер|"
    r"км|квадрат|кв м|м2|метр|килограм|см\b|мм\b|кг\b|шт\b|балл|гб\b|раз\b|пар\b|досок)|"
    r"\b(?:не (?:готов\w*|хочу|могу|буду|смогу|стал|стану|надо|взял)|хоть|если бы у меня|могу купить другой|другой куплю)"
    r"(?: [а-я]+){0,4} @"
)
QUESTION = re.compile(
    r"(?:сколько (?:\w+ )?(?:есть|даете|готовы|предложите|на руках)|"
    r"какой (?:у вас )?бюджет|какая (?:ваша )?цена|ваш[аи] (?:сумма|цена|предложени)|"
    r"на какую сумму|сколько за (?:не[ге]|все)|цену предл|какую сумму|какую цену|"
    r"бюджет (?:у вас|какой)|сколько хотите|назовите цену)"
)
MONEY_TALK = re.compile(
    r"торг|дорогов|дорого|дешевле|предлага|цен[аеыу]|бюджет|уступ|"
    r"скин|договорим|деньг|маловато|наличк|готов забрать|за сколько|окончательн|край\b"
)
BID_REPLY = re.compile(
    r"(?:за (?:эту|такую|данную) (?:сумму|цену)|такая цена|маловато|мало даете|"
    r"дешево|не (?:продам|отдам|устраивает)|мало предлагаете|за такие деньги|такой цены)"
)


def plain(s):
    return re.sub(r"[^\w@]+", " ", s).strip()


def context(c, msgs):
    text = msgs[c.turn]["text"]
    rawleft = clean(text[: c.start])
    left = plain(rawleft)[-85:]
    right = plain(clean(text[c.end :]))[:85]
    interval = re.search(r"\b\d+(?:[.,]\d+)?\s*(?:тыс|т|млн|к)?\s*(?:[-–—]|до)\s*$", rawleft)
    if interval:
        left = plain(rawleft[: interval.start()])[-85:]
    return left, right, bool(interval)


def similar(a, b):
    """Return a ratio, allowing for an omitted thousand or million marker."""
    if not a.value or not b.value:
        return 0
    ratio = a.value / b.value
    if a.scale == 1 or b.scale == 1:
        ratio /= 1000 ** round(log(ratio, 1000))
    return ratio


def strength(c, msgs, v, score):
    """Classify evidence for promoting a bid.

    0 keeps the original score, 1 indicates a possible follow-up, 2 and 3
    indicate contextual and direct evidence, 4 marks an explicit correction.
    A separate filter can veto a mention by assigning -1.
    """
    left, right, interval = context(c, msgs)
    prior = nearest(msgs, c.turn, -1, True)
    reply = nearest(msgs, c.turn, 1, True)
    prev = nearest(msgs, c.turn, -1, False)
    after = nearest(msgs, c.turn, 1, False)
    text = msgs[c.turn]["clean"]
    key = f"{left} @ {right}".strip()
    if not re.search(r"\d", c.raw):
        return 0
    if re.fullmatch(r"миллион \d+", clean(c.raw)) and left.endswith("за"):
        return 2
    tail = msgs[c.turn]["text"][c.end :]
    if re.search(r"\d:\d|^\d+[.]\d\d[.]\d\d$|мл$", c.raw.lower()) or re.match(
        r"\s*(?:%|[²³]|-[йя]\b|[xх]\b|[a-z])", tail
    ):
        return 0
    if re.search(r"[а-яa-z]$", msgs[c.turn]["text"][: c.start].lower()) and not left.endswith("за"):
        return 0
    if (
        v == "Transport"
        and c.scale == 1
        and c.number < 10
        and c.number == int(c.number)
        and left in ("здравствуйте", "привет", "добрый день")
        and right.startswith("не рассматриваете")
        and score < 0.1
    ):
        return 0
    if re.search(
        r"\b(?:часов|оценка|через|в залог|борт|от|пачек|с|утром|после|максимум за|ежемесячно|стоит снять|мотор|продам|новый|год|забрать по|процентов|у соседа|автосалон|доставка|гарантия|на рост|цена была|раньше|уже купил|платеж|платить в месяц|ниже)(?: [а-я]+){0,5} @$",
        key,
    ) and not re.search(r"сейчас|налич|предлаг|готов заплат", left):
        return 0
    if re.search(
        r"справка$|ежемесячно|на рынке|автосалон даст|выставил|пачек$|[а-я]+ часов до$|купить целую|новый без|в залог|хорошую можно|заплатил|выставлен|можно взять|бюджетно|монтажникам|по времени|поднять на|будет выходить",
        key,
    ):
        return 0
    if re.search(
        r"новы[йею] (?:можно|закажу)|можно (?:взять|купить)|никто не|некто не|по рынку|в описании|не берут",
        right,
    ):
        return 0
    if re.search(
        r"\b(?:обмен на|высота|пачек|риелтор|по времени|справка|часов|по графику|что входит|в залог|по ширине|высоту|слышал что|меняю на|ниже|пробег|авито оценка)\b[^0-9]{0,40}$",
        left,
    ):
        return 0
    if re.match(
        r"(?:про макс|вы закупаете|возьму скидку|это максимальный мотор|по цене в объявлении)",
        right,
    ):
        return 0
    if v == "Services" and re.search(
        r"квадратов|часов|средний чек|урока|либо с|время|досок|стуль|температур", left
    ):
        return 0
    if (
        re.search(r"\bна руках @", key)
        and not re.search(r"доплат|первый взнос|первоначальн", key)
        and (c.scale > 1 or c.number >= 100)
    ):
        return 3
    if re.match(r"могу забрать\b", right) and re.search(
        r"не отдам|дешево|не продам|мало\b|не интересно", reply
    ):
        return 3
    if BAD.search(key) and not re.search(r"(?:скидку|скинуть|уступите) до @", key):
        return 0
    if re.match(r"\s*[-–—]\s*\d", msgs[c.turn]["text"][c.end :]):
        return 0
    if re.search(
        r"@ (?:это )?(?:дорого|дороже|не потяну|не готов|не интересно спасибо|перебор)", key
    ):
        return 0
    if re.search(
        r"(?:предлагали|другие|могу купить|продают|уже|написано|написали|брал|покупал|предложили|в объявлении|"
        r"в магазине|когда то|раньше|кто согласится|говорили|мне сказали|у вас на сайте|вчера купил)(?: [а-я]+){0,3} @",
        key,
    ):
        return 0
    # A quantity can precede a separate offer for the whole lot.
    if re.search(
        r"\b(?:можно купить|можно забрать|куплю|хочу купить|продадите) \d+ \w+(?: \w+)? за @", key
    ) and (c.scale > 1 or c.number >= 100):
        return 3
    if re.search(
        r"\b(?:рассмотреть|согласны|предлагаю|могу платить|готов платить) на (?:лето|осень|зиму|весну|сезон) @",
        key,
    ):
        return 3
    if re.search(r"\bза @ хотя (?:бы|б)\b", key):
        return 3
    if (
        re.fullmatch(
            r"(?:здравствуйте |привет |добрый день )?@ (?:интересно|интересует|рассмотрите)", key
        )
        and score >= 0.15
    ):
        return 2
    if (
        v == "Goods"
        and re.match("или ", right)
        and left.endswith("за")
        and re.search(r"за \d+(?:к|тыс| т)? отдам", reply)
    ):
        return 2
    offer = bool(STRONG.search(key))
    neg_q = bool(
        re.match(
            r"(?:(?:вы|вас|вам|случайно) )?не (?:устроит|интересует|рас+мотр|отдадите|продадите|согласны|отдаете|получится)",
            right,
        )
    ) and ("?" in text or left.endswith("за") or not left)
    if re.match(r"(?:я |мне |меня )?не (?:заберу|возьму|буду|куплю|смогу)", right):
        return 0
    if re.search(
        r"(?:\bмакс|\bмаксимум|потолок|не больше|не более|не дороже|бюджет|не выше|предел|не потяну больше)(?: у меня| на покупку)?(?: до| за| в)? @$",
        key,
    ) and (c.scale > 1 or v != "Services" or c.number >= 100):
        offer = True
    if v == "Services" and re.search(
        r"\b(?:оплата|готов платить|сумма оплаты|заплачу|по низу рынка) @", key
    ):
        offer = True
    if re.search(
        r"@ (?:наверное )?взяли бы|@ даже набрали сумму|нам бы до @|хочется что то около @|@ на руки надо",
        key,
    ):
        offer = True
    if interval and re.search(
        r"если решите продавать|готов купить|взяли бы|могу за|готов[аы]? отдать", key
    ):
        offer = True
    if re.match(r"(?:это )?(?:норма|нормальная цена|адекватная цена)", right) and re.search(
        r"думаю|за$|считаю", left
    ):
        offer = True
    if v == "Services" and re.search(r"монтажник|габарит|стуль|ученик|оплатить услугу", key):
        return 0
    if (
        v == "Goods"
        and c.number < 50
        and c.scale == 1
        and score < 0.02
        and not re.search(r"бы взял|думал взять", right)
    ):
        return 0
    if v == "Transport" and re.search(r"@\s+(?:в месяц )?потяну|аренда с выкупом.{0,30}по @", key):
        offer = True
    if c.number <= 5 and c.scale == 1 and not (v in ("Transport", "Realty") or score > 0.05):
        return 0
    if (
        c.number <= 31
        and c.scale == 1
        and re.search(
            r"время|дат[ау]|окошко|с (?:утра|\d+)|во сколько|на какое число|сколько штук", prior
        )
        and not left
    ):
        return 0
    if re.search(
        r"(?:\bза|\bдо) @ (?:я )?закажу|поставить @ я закажу|@ (?:мы )?сможем с вами договор", key
    ):
        offer = True
    if (
        re.search(r"\b(?:ошиб[слаи]\w*|опечатал\w*|правильнее|перепутал\w*) (?:хотел[аи]? )?@", key)
        and score > 0.01
    ):
        return 4
    if re.search(
        r"@ (?:это )?(?:прям |уже |мой )?край(?: могу предложить|$)|@ (?:я )?может найду|"
        r"\b(?:подумайте|деньги наличкой|наличка|вот моя цена|д[ао]ю|отдать сумму|цену до|какие есть варианты на) @|"
        r"\bза @ (?:я )?могу посмотреть|@ можно посмотреть понравится куплю|"
        r"@ (?:это )?что есть наличка|взять за @|больше @ не готов платить",
        key,
    ):
        offer = True
    if (
        v == "Goods"
        and re.search(r"\bза (?:1|один|одну|штуку) @$", key)
        and c.number >= 100
        and "?" in text
    ):
        offer = True
    if (
        v == "Goods"
        and re.search(r"@ (?:памят|сегодня можно забрать)", key)
        and (score > 0.18 or "₽" in c.raw)
    ):
        offer = True
    if (
        v == "Goods"
        and not left
        and not right
        and plain(after) in ("а за", "за")
        and re.search(
            r"отд[ао]дите|продадите",
            " ".join(m["clean"] for m in msgs[c.turn + 1 : c.turn + 4] if not m["side"]),
        )
    ):
        return 2
    if v == "Services":
        if (
            re.search(
                r"(?:\bпо сумме ориентировочно|предлагаю стоимость|по оплате|хочу за|на сумму|по сумме|в идеале|у меня всего|планирую по|бюджет на|хотелось бы за|цена выкупа) @",
                key,
            )
            and not re.search(
                r"контракт|купил|перевод|оплатить услугу|на сумму кредита|платеж|поступлен|размер|чек",
                key,
            )
            and (c.scale > 1 or c.number >= 100)
        ):
            return 2
        if re.search(
            r"@ (?:бы дал|бы дала|хотел бы|хотела бы|хочу за|торг\b|не заберете|не сойдемся|за работу|я готов отдать|с торгом)",
            key,
        ):
            return 2
        if re.search(
            r"край (?:это )?@ (?:так же|также|верно|правильно)", key
        ) and MONEY_TALK.search(prior + " " + prev):
            return 2
        if (
            not right
            and left == "за"
            and c.scale >= 1000
            and not re.search(r"(за что|за сколько (?:купили|взяли|покупали))", prior)
        ):
            return 2
        if re.search(r"@ (?:за )?(?:оба урока|в неделю|каждое занятие)", key) and re.search(
            r"оплата|на месяц", left
        ):
            return 0
    if (
        v == "Services"
        and c.number >= 100
        and not left
        and re.search(r"верно если да можно|если да (?:то )?(?:хочу|можно) запис", right)
    ):
        return 2
    if v == "Services" and left.endswith("цена") and not right and "?" in text and c.number >= 1000:
        if any(
            re.search(r"\d+\s*(?:тыс|руб|₽)", m["clean"])
            for m in msgs[c.turn + 1 : c.turn + 5]
            if m["side"]
        ):
            return 2
    if offer or neg_q:
        return 3
    simple = not right and (
        not left
        or re.fullmatch(
            r"(?:(?:ну|а|за|давайте|тогда|может|хотя бы|ну давайте|ну может|если|здравствуйте|добрый день) ?){1,4}",
            left,
        )
    )
    if simple:
        if (
            (
                v == "Services"
                and re.search(r"по цене что|не плохая цена|неплохая цена", prior + " " + reply)
            )
            or QUESTION.search(prior)
            or re.match(
                r"^(?:а за )?(?:могу забрать|заберу|куплю|готов забрать|закажу|отд[ао]дите|сегодня можно забрать|возьму|и заберу)",
                plain(after),
            )
        ):
            return 2
        if left.endswith("может") and MONEY_TALK.search(prior + " " + prev):
            return 2
        if re.match(r"(?:а )?за$", plain(after)) and BID_REPLY.search(reply + " " + prior):
            return 2
        if BID_REPLY.search(reply) or (
            MONEY_TALK.search(prev) and re.search(r"^нет\b|мало\b|не интерес", reply)
        ):
            return 2
    if (
        simple
        and plain(after) in ("готов", "готова", "готовы")
        and re.search(r"\bтыс|[р₽]\b|\d+к\b", prior)
    ):
        return 2
    if re.search(r"\d", c.raw):
        echo = re.escape(re.search(r"\d+(?:[.,]\d+)?", c.raw)[0])
        if re.search(
            rf"(?<!\d){echo}(?!\d).{{0,9}}(?:маловато|мало\b|дороговато|дешево|не интересно|не продам|не отдам)",
            reply,
        ):
            return 2
    if re.search(
        r"за (?:эту|такую|данную) (?:цену|сумму) нет|такая цена .{0,14}не интерес", reply
    ) and (c.scale != 1 or "₽" in c.raw or c.number > 100):
        return 2
    if simple:
        return 1
    return 0


def disqualify(c, msgs, v):
    """Reject clear non-offers even when the candidate model favors them."""
    left, right, _ = context(c, msgs)
    if re.search(
        r"\b(?:месяц[аев]*|недел[июья]|дня|суток|площадь|макс срок|количество|пробег|размер)$", left
    ):
        return True
    if (
        c.scale == 1
        and not re.search(r"руб|р|₽", c.raw.lower())
        and re.match(
            r"(?:квартир|штук|месяц|суток|мая\b|часа\b|феврал|июля|апрел|лет\b|соток|сантиметр|досок)",
            right,
        )
    ):
        return True
    if v == "Services":
        previous = nearest(msgs, c.turn, -1, False)
        if (
            re.search(
                r"предложили [а-я]+ за$|мастер предложил$|указали цен[уы]$|у других за$|мастер (?:делал|посчитал) за$|товарищ[ь]? посчитал$",
                left,
            )
            or (
                not right
                and not left
                and re.search(r"они .{0,16}так делают|в другой фирме|другие делают", previous)
            )
            or re.match(
                r"(?:стоит этот|я приобретал|есть окошки|за что конкретно|за все \d+ (?:шт|фигур)|вы написали)",
                right,
            )
        ):
            return True
        if re.search(r"\b(?:на|максимум)$", left) and re.search(
            r"(?:стул|досок|персон|урока|квадратов|детей)", right
        ):
            return True
        if re.search(r"(?:про|pro) на$", left) and re.match("выкупите", right):
            return True
        if (
            re.search(
                r"(?:срок|по времени|дат[ау]|окошко|количество гостей|человек будет)", previous
            )
            and c.number <= 31
            and c.scale == 1
            and not left.endswith("за")
        ):
            return True
        if re.search(r"доставк[ауи]|доплат[ау]", left[-10:]) and not left.endswith("за"):
            return True
    if (
        re.match(r"\s*\+\s*[а-яa-z]{3,}", msgs[c.turn]["text"][c.end :].lower())
        and not re.match(r"счетчик|ку\b|свет|газ|вода|залог|ком+ун|оплат|платеж", right)
        and v in ("Transport", "Realty")
        and re.search(r"обмен|машин|\b\d+ год|дтп|пробег", msgs[c.turn]["clean"])
    ):
        return True
    if re.search(r"пошел бы за$|сами бы за$", left) and re.match(r"продал бы|продала бы", right):
        return True
    if re.search(r"\bдорого за$", left) and re.match(
        "поедем|поехали|предложили|договоримся", right
    ):
        return False
    if re.search(
        r"(?:дорого|отдал|покупал|покупала|продал|отдала|взял тогда|лучше в центре) за$|(?:выше рынка|выросла|поднялась|подняли|подорожала|дороже) (?:почти )?на$|авито оценка в районе$|\bограничения$|\bкомиссия (?:от|не менее)$",
        left,
    ):
        return True
    if re.match(
        r"(?:не заберу|не возьму|не потяну|выставлять буду|я ее сам разберу|застройщик продавал|же продается|говорят цена|могу купить новую|было в объявлении|новый можно купить|были готовы забрать)",
        right,
    ):
        return True
    if (
        re.search(r"(?:не понятно|непонятно|уточните|какая цена).{0,30}\d+ или$", left)
        or re.match(r"или \d+", right)
        and re.search(r"не понятно|непонятно|цена в объявлении", left)
    ):
        return True
    if re.search(r"(доплатить|к доплате|доплачиваю|доплаты|ваша доплата)", right[:34]):
        return True
    if re.search(r"за$", left) and re.match(r"можно \d+ купить", right):
        return True
    if re.search(r"за \d+ можно$", left) and right.startswith("купить"):
        return True
    if v == "Transport" and re.match(r"налички и (?:ноут|телефон|мото|машин)", right):
        return True
    if (
        v == "Goods"
        and re.search(r"(?:уступите|подвинетесь|скинете)$", left)
        and any(
            re.search(r"скидк[уа] (?:в |на )?\d+", m["clean"])
            for m in msgs[: c.turn]
            if not m["side"]
        )
    ):
        return True
    if (
        v == "Goods"
        and left.endswith("меньше")
        and any(re.search(r"\bроз(?:ы|а|у)?\b|букет", m["clean"]) for m in msgs)
    ):
        return True

    if (
        v == "Services"
        and re.match(r"(?:за квадрат |за метр )?предложили|за квадрат предлагают", right)
        and not re.search(r"уступ|договор|готовы|согласны", right)
        and not left.endswith("за")
    ):
        return True
    if (
        re.match(r"(?:в любой момент )?забрать", right)
        and re.search(r"хотят за$", left)
        and "обмен" in " ".join(m["clean"] for m in msgs if not m["side"])
    ):
        return True
    if re.search(
        r"кто согласится за$|цен[ни]*к на$|скидк[ау] на$|поднять на$|доплатой в$|выставил[аи]? .{0,24}за$",
        left,
    ):
        return True
    if re.match(
        r"(?:я )?(?:в гостинице|в отеле|новый куплю|новую куплю|новое куплю|можно новый|можно новую|можно купить новый)",
        right,
    ):
        return True
    return False


def resolve(row, scores, answer):
    """Replace a weak choice only when the conversation supplies new evidence."""
    msgs = [dict(m, clean=clean(m["text"])) for m in row["payload"]]
    cs = mentions(msgs)
    v = row["vertical"]
    level = [strength(c, msgs, v, s) for c, s in zip(cs, scores, strict=True)]
    for i, c in enumerate(cs):
        if disqualify(c, msgs, v):
            level[i] = -1
    best = max(range(len(cs)), key=scores.__getitem__)
    if answer == "NONE" or level[best] < 0:
        options = [i for i in range(len(cs)) if level[i] >= 2]
        if not options and answer != "NONE":
            options = [i for i in range(len(cs)) if level[i] >= 0 and scores[i] >= 0.30]
        if not options:
            return "NONE"
        best = max(options, key=lambda i: (level[i], scores[i]))
    for i, c in enumerate(cs):
        if level[best] == 4:
            break
        if level[i] == 4:
            best = i
            break
        if level[i] < 0 or cs[best].raw == c.raw:
            continue
        if (
            c.turn < cs[best].turn
            and abs(similar(c, cs[best]) - 1) < 1e-8
            and len(c.raw) > len(cs[best].raw)
            and scores[i] >= 0.20
            and c.scale >= cs[best].scale
            and not (
                v == "Services"
                and c.scale == 1
                and cs[best].scale == 1
                and "за" not in context(c, msgs)[0]
            )
        ):
            best = i
            continue
        if level[i] < 1:
            continue
        ratio = similar(c, cs[best])
        if (
            level[i] == 1
            and c.turn > cs[best].turn
            and c.scale > 1
            and scores[i] > 0.15
            and cs[best].value > 0
            and c.value > cs[best].value
            and 1.001 < c.value / cs[best].value <= 1.5
        ):
            best = i
        if 1.001 < ratio <= 1.55 and (
            level[i] >= 2
            or (level[i] == 1 and c.turn > cs[best].turn and c.number > 0 and scores[i] > 0.025)
        ):
            best = i
        elif (
            c.turn > cs[best].turn
            and level[i] >= 2
            and c.value > cs[best].value
            and ("миллион" in c.raw.lower() or "млн" in c.raw.lower())
            and ratio <= 3
        ):
            best = i
    return complete(cs[best], msgs)


def complete(c, msgs):
    """Recover compound notations after comparison, preserving exact offsets."""
    line = msgs[c.turn]["text"]
    extension = re.match(
        r"(?:\s*(?:мил[ли]{1,3}о+н(?:а|ов)?|тисч (?:рублей|руб)|тыс\.руб(?:лей)?)\b| +00 +рублей\b)",
        line[c.end :],
        re.I,
    )
    if re.fullmatch(r"\d+", c.raw) and extension:
        return line[c.start : c.end + extension.end()]
    if re.search(r"\dм$", c.raw, re.I):
        extension = re.match(r"\.\d+т\b", line[c.end :], re.I)
        if extension:
            return line[c.start : c.end + extension.end()]
    return c.raw


EXTRA_BID = re.compile(
    r"\bза\s+(стольник|полтинник|сотню|двадцатку|пятнашку|тридцатку|пятихатку|пятисотку)\b(?=\s*(?:договор|отдад|забер|возьму|куплю|рассмотр|\?))|"
    r"\b(?:до|бюджет)\s+(?:\d+\s*[-–—]\s*)?(\d+[хx]\s*тыс\.?\s*руб)\b|"
    r"\b(тысяч[иу]? за \d+)(?:\s*\?|$)",
    re.I,
)


def fallback(row):
    for m in row["payload"]:
        if not m["side"]:
            match = EXTRA_BID.search(m["text"])
            if match:
                return match[match.lastindex]
    return "NONE"


def refine(rows, candidates, offset, answers):
    """Keep row order and alignment with the original mention extractor."""
    groups = defaultdict(list)
    for chat, score in zip(candidates["chat"], candidates["score"], strict=True):
        groups[chat - offset].append(score)
    out = []
    for i, (row, answer) in enumerate(zip(rows, answers, strict=True)):
        choice = resolve(row, groups[i], answer) if i in groups else answer
        out.append(fallback(row) if choice == "NONE" else choice)
    return out
