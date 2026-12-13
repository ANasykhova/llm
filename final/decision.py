"""Interpret clear statements and resolve competing offers in a single chat."""

import re
from collections import defaultdict
from math import log

import numpy as np

from features import clean, nearest
from prices import mentions

NEGATIVE = re.compile(
    r"(?:(?:это|для меня|я|нам|мне|слишком|уже|очень|пока|так|мы)\s+)*"
    r"(?:не\s*(?:интересно[, ]+спасибо|устроит|готов|потян|возьму|осили|вывезу|куплю|устраива|подходит|хочу брать)|"
    r"мне дорого|дорог[оа]|дороже чем|слишком много|не стоит|мало\b|нашел уже|уже нашел)"
)
INCIDENTAL = re.compile(
    r"(?:доплат[ауыеой]*|скидк[аиуеой]*|сверху|предоплат[ау]|первоначальный взнос|"
    r"получить кредит|задаток|залог|пв|комиссия|только доставка|доставк[аи] (?:обойдется|стоит)|"
    r"конца|написано|написана цена|прилет[а-я]+|пачек|объем|пробег|размер|длина|ширина|"
    r"высота|стельк[ауи]|комплект из|доставка|температур[а-я]*)\s*(?:в |на |от |до |за |[+–—:=\s-])*#$"
)
EXTRA = re.compile(
    r"(?:доплат|скидк|сверху|на доставку|предоплат|первый взнос|аванс|"
    r"на ремонт|вложений|ремонта|дешевле|единиц|размер|пачек|пачки|лет\b|года\b|"
    r"роз[ыау]?\b|км\b|метров|квадратов|кв\.?\s*м|штук|часов|минут|процент|числа|м²)"
)
UNAMBIGUOUS = re.compile(
    r"(?:за|по|до)\s*#.{0,18}\b(?:отда[дштй]|забер|выкуп|забра|куплю|готов забрать|готов[ыа]? взять|сможем договор|продад|продаш|"
    r"взял бы|возьм|договор|поедет|сделае|уступит|сдади|сда[шт]|арендова|рассмотр|дам|приеду|приобрел)|"
    r"\b(?:готов[аы]?|могу|хочу|хотел[аи]? бы|куплю|возьму|беру|заберу|сниму|отдадите|отдашь|"
    r"продадите|примете|можно|купил бы|взял бы|предложить|сниму|снять|предлагаю|забрал бы|"
    r"сможете|сдадите|продайте|сделать|сделаете).{0,14}\b(?:за|до|по)\s*#|"
    r"\b(?:готов[аы]? (?:купить|на|отдать|заплатить|оплатить)|хотел бы за|хочу по|дам|даю|могу дать|предлагаю|куплю|"
    r"предложу|предлагаем|предложить|могу предложить|моя цена|цена с моей стороны|готовность)\s*#|"
    r"#\s*(?:дам\b|даю\b|заберу|забираю|куплю|сделаете|поедете|возьмете|выкупите|продадите|"
    r"если (?:решите|устроит|надумаете)|отдадите|предлагаю|и по рук|договоримся|готов купить|"
    r"устроит\?|и заберу|беру\b|готов приехать|наличку дам)"
)
LIMIT = re.compile(
    r"(?:\bбюджет(?:ом|у|а)?\b|на руках|располагаю|мой предел|не дороже|лимит|"
    r"по цене планирую|цену вижу|вижу цену|по цене хочу|хочу ближе к|ближе к|"
    r"крайн[яа]я|максимум|есть только|рас+читывал[аи]?|надеял[а-я]+|думал[аи]? в ра[йи]|"
    r"в пределах|на сумму|ориентируюсь на|искал[аи]? до|ищем до|ищу до)"
    r"[^\d#]{0,18}(?:\d+[.,]?\d*\s*[-–—]\s*)?#|"
    r"#\s*(?:это )?(?:максимум|потолок|бюджет|не больше|на руках|уложиться|это край|"
    r"есть на руках|могу дать|это все что есть|всего есть|и ни копейкой больше)\b"
)
PRICE_QUESTION = re.compile(
    r"ваш[аиу]? (?:крайняя |минимальная )?цен|цен[ауы] *\??$|сколько (?:хот|прос|готов|предл|дад)|"
    r"бюджет|крайняя цена|цену видите|на какую сумму|на что рассчитыва|какую цену|"
    r"за сколько (?:готов|хот|отда)|во сколько оценива|сколько за (?:не[ге]|все)"
)
PHYSICAL = re.compile(
    r"(?:^| )(?:размер|см|мм|срок|время|температур|квадрат|км|этаж|лет\b|год[ау]?\b|"
    r"суток|дней|час|челов|минут|рост|месяц[аев]+|ширин|длин|высот|количество|"
    r"взросл|рублей скидк|километр|метров|вес|секций|площад|процент|платеж|рассрочк|недел|кг|минут|вечера|утра|март|мая|апрел|июн|июл|август|сентябр|феврал|январ|декабр|октябр|ноябр)"
)


def auxiliary_amount(candidate, messages, left, right, previous):
    """Distinguish a purchase from extras, confirmations and specifications."""
    if re.search(
        r"(?:скидочк|скидк|сбросить|скинуть|уступк|скидос|скидку процент)"
        r"[^0-9]{0,20}$",
        left,
    ) and not re.search(r"(?:до|за)$", left):
        return True
    if re.search(r"доплат(?:ить|ой|ы|у|а)|доплачива", right[:29]) and not re.search(
        r"без доплат", right
    ):
        return True
    if re.search(r"(?:ценю|оцениваю|оценил).{0,16}$", left) and "обмен" in right:
        return True
    if re.match(r"^(?:предлагали|брал|покупал|купил)(?![а-я])", right) and not re.match(
        r"купил бы", right
    ):
        return True
    if not re.search(r"\bбы (?:взял|купил) за$", left) and re.search(
        r"\b(?:новая|новый|новое|купил|взял|покупал|брали|продал[аи]?) (?:его |ее |их |себе |такой |такую |тогда |недавно |вчера |раньше |\w+ назад )?за$",
        left,
    ):
        return True
    if re.search(
        r"(?:какой пробег|пробег какой|сколько км|какая площадь|сколько квадрат|скидку какую|сколько доплат)",
        previous,
    ):
        if not left and not right and candidate.scale == 1:
            return True
    if re.search(r"^(?:это|то есть|значит|получается|итого)$", left) and not right:
        return True
    if re.search(
        r"не поленюсь|сам сделаю|это очень дорого|слишком дорого|готовить \?|"
        r"вариантов много|у конкурентов|такие же есть",
        right[:30],
    ):
        return True
    if re.search(r"(?:я правильно понимаю|правильно я понял|я верно понял|так понимаю)\b", right):
        return True
    if re.search(r"\d", candidate.raw):
        earlier = " ".join(m["clean"] for m in messages[: candidate.turn] if not m["side"])[-120:]
        if re.search(
            r"(?:с мо[её]й доплатой|с вашей доплатой|обмен с доплатой|сколько доплатите)", earlier
        ):
            if len(left) < 10 and not re.search(
                r"торг|за$|куп|забер|возьм|продад|возму", earlier + " " + left + " " + right
            ):
                return True
        if re.search(r"(?:доставка|доставку|курьер|такси)", earlier) and "тоже самое" in left:
            return True
        if left.endswith("цена") and not right:
            later = nearest(messages, candidate.turn, 1, False)
            if re.match(r"(?:я )?(?:правильно|верно) (?:понимаю|понял)", later):
                return True
    return False


def adjust(candidate, score, messages, vertical):
    """Use local cues to penalize incidental numbers and reinforce direct offers."""
    original = messages[candidate.turn]["text"]
    before = clean(original[: candidate.start])[-85:]
    after = clean(original[candidate.end :])[:85]
    right = after.lstrip(" ,.!?:-")
    left = before.rstrip(" ,.:!?")
    statement = (left + " # " + right).strip()
    previous = nearest(messages, candidate.turn, -1, True)[-130:]
    reply = nearest(messages, candidate.turn, 1, True)[:150]
    has_digits = bool(re.search(r"\d", candidate.raw))
    if re.fullmatch(r"\d{1,2}:\d\d", candidate.raw):
        return 0
    if auxiliary_amount(candidate, messages, left, right, previous):
        return score * 0.08
    if re.match(r"(?:доставка|за доставку|за пересылку|за отправку)\b", right) and not re.search(
        r"\bза$", left
    ):
        return score * 0.18
    if re.search(r"\b(?:рассрочк[ауи]|доплат[ауыеой]*|скидку|скидка|залог)\s*(?:на|в|по)?$", left):
        return score * 0.1
    if NEGATIVE.match(right) or EXTRA.match(right) or INCIDENTAL.search(left + " #"):
        return score * 0.1
    if re.match(r"[-–—]\s*\d", after) or re.match(r"бюджет на услугу до", right):
        return score * 0.12
    if re.match(r"(?:это )?(?:получается|выходит|вместе с|с учетом доставки)\s*\?", right):
        return score * 0.4
    if re.search(
        r"(?:продают|продавал[аи]?|купил[аи]?|покупал[аи]?|брали|брал|взял|"
        r"выставлял[аи]?|обошлось|указано|написано|стоит|стоял[аои]?) (?:по |за )?$",
        before + " ",
    ):
        score *= 0.42
    if re.match(
        r"(?:отдают|продавал|купил(?! бы)|взял(?! бы)|стоят|нашел|продают|мне дорого|за доставку)\b",
        right,
    ):
        score *= 0.3
    if re.search(r"(?:до конца|до начала|на срок|в рассрочку по|рассрочк.{0,18}по)$", left):
        return score * 0.15
    if re.search(r"\b(?:я ошибся|я ошиблась|опечатка|поправка)\b.{0,15}$", left) and has_digits:
        return max(0.9, score)
    if re.search(r"не понял[аи]? (?:вас|вопрос)|не понял[аи]? что|в смысле\?", reply):
        score *= 0.55
    # Short plain numbers can describe quantities. Insist on a monetary context.
    unit_context = PHYSICAL.search(right[:14]) or re.search(r"^[xх×*%/]", after)
    bare_word = not has_digits and candidate.scale == 1
    if re.search(
        r"(?:вклад|контракт|оценка|не позволяет|предлагали|доплат[ауыеой]*|"
        r"сейчас снима[ею]|вложени|реализова|сдать в аренду за|стоимость ремонта|"
        r"на самом деле стоит|по рынку стоит|просили за|доставка за|"
        r"в объявлении за|комиссия|на сколько|на сайте|(?:субботу|пятницу|утра|вечера) ближе к|"
        r"получал[аи]? за|высот[аые]|в лимит|градус|температур|дали за)\b.{0,24}$",
        left,
    ):
        score *= 0.4
    if re.match(
        r"^(?:в (?:наличии|продаже)|на сколько|какой возраст|какой размер|ндфл|"
        r"что входит|они подойдут|(?:цена )?за доставку|в связи с чем|"
        r"мне дорого|только доставка|или \d+ ?мотор|не войти)",
        right,
    ):
        score *= 0.3
    if re.search(r"\b(?:сбросить|скинуть|сверху|уступите на)\s*(?:на|в)?$", left):
        return 0.1 * score
    if re.search(
        r"\b(?:справк[уаи]|площадь|площадью|номер модели|марка|модель|артикул|ваз|фиат)\s*$", left
    ) or (left.endswith(" м") and candidate.raw == "2"):
        return score * 0.1
    if re.match(r"(?:ндфл|(?:ой|ый|го|ая|ого|ые|ом)\b|роза\b|номер\b|сотки\b)", right):
        return score * 0.1
    if re.search(
        r"(?:входит в|что входит|включено в|в объявлении|цену указали|цена квартплаты|"
        r"они берут|мне сказали|оплата доставки|доставка стоит|дают за|реализовать|"
        r"возможность обмена|уже купили|просите за|раньше было|нашел уже).{0,26}$",
        left,
    ):
        return score * 0.4
    if re.search(r"(?:у нас|у меня|сейчас|только) ?$", left) and re.match(r"есть\b", right):
        if not unit_context and not bare_word and candidate.number >= 2 and score > 0.1:
            score = max(score, 0.55)
    if re.search(r"бюджет на услугу до|бюджет[: ]+до", left) and candidate.number > 1:
        return 0.99
    if re.search(r"бюджет(?: на услугу)?\s*[:\-]?\s*(?:от|до)\s*\d", right):
        return score * 0.1
    if (
        re.search(r"^(?:за |ха )?(?:сутки|час|рейс|смену)\b", right)
        and candidate.number >= 300
        and not left
    ):
        score = max(score, 0.5)
    if vertical == "Services" and re.search(r"\d\s*(?:р|руб|₽)$", candidate.raw.lower()):
        if "интерес" in right and not re.search(r"в объявлен|стоит|цена была", left):
            score = max(score, 0.5)
    if (
        re.search(r"(?:^| )до$", left)
        and candidate.scale > 1
        and not unit_context
        and score >= 0.18
    ):
        score = max(score, 0.50)
    if re.search(
        r"\b(?:бюджет|предлагаю|предложить|на руках|по цене|максимум|цену вижу)\b", left[-20:]
    ):
        if (
            not unit_context
            and not bare_word
            and score >= 0.20
            and not re.search(r"доплат|скидк|сниз", left)
        ):
            score = max(score, 0.5)
    if not unit_context:
        if re.search(
            r"\b(?:отдал бы|предложить|куплю|забрал|забрал бы|беру|готов|заберу) за$", left
        ):
            if candidate.scale > 1 or candidate.number >= 10:
                score = max(score, 0.68)
        if re.search(r"\bза (?:все|обе|оба)$", left) and candidate.number >= 10:
            score = max(score, 0.6)
        if (
            has_digits
            and re.match(
                r"^(?:купил бы|забрал бы|край могу|это максимум|я наберу|готов забрать|готов купить|"
                r"и выезжаю|предлагаю за|и по рукам|дам за|крайняя цена с моей)",
                right,
            )
            and score > 0.09
        ):
            score = max(score, 0.72 + 0.2 * score)
        if re.search(r"^(?:а )?(?:за|по)$", left) and re.match(
            r"можно\b|купил бы|возьмете|готовы взять", right
        ):
            score = max(score, 0.64)
        if left.endswith(" по") and right.startswith("можно") and candidate.number >= 50:
            score = max(score, 0.57)
    if score < 0.09 or unit_context:
        return score
    if not bare_word:
        if LIMIT.search(statement) and not re.search(
            r"доплат|кредит|комисси|реализова|перепрод|"
            r"вложения|материал|ремонт на|пробег",
            left,
        ):
            score = max(score, 0.64 + 0.3 * score)
        if UNAMBIGUOUS.search(statement) and not re.search(
            r"(?:не готов|не могу|не хочу) (?:купить )?за$", left
        ):
            score = max(score, 0.56 + 0.4 * score)
        if re.search(r"за (?:все|об[ае])$", left):
            score += 0.1
    if vertical == "Services" and has_digits:
        if "температур" in nearest(messages, candidate.turn, -1, False) or "температур" in previous:
            if "максимум" in right and candidate.scale == 1:
                return score * 0.1
        if candidate.number <= 31 and candidate.scale == 1:
            chat_before = " ".join(m["clean"] for m in messages[: candidate.turn])[-150:]
            if re.search(
                r"окошк|на какое число|какое время|во сколько|на (?:завтра|сегодня) свободн",
                chat_before,
            ):
                return score * 0.1
        if re.search(r"(?:дума[лют]|хотел[аи]?|надеял[а-я]*) в ра[йи]о?не$", left):
            score = max(score, 0.54)
        if re.search(r"(?:предлаг[а-я]*|предлож[а-я]*) за \d+[-–—]$", before) and "уступ" in right:
            score = max(score, 0.53)
        if re.search(
            r"(?:по времени|на какое число|какая дата|во сколько|на какое время|число|свободно|окошк)",
            previous,
        ):
            if candidate.number <= 31 and candidate.scale == 1:
                return score * 0.25
        if PRICE_QUESTION.search(previous) and len(left) <= 14 and len(right) <= 15:
            score = max(score, 0.51 + 0.4 * score)
        if re.search(
            r"(?:хочу|на руки|хотел бы|соглас[а-я]*|примете|бюджет|отдам|давайте)"
            r"(?: за| по| до| на)?\s*#|# (?:за все|бюджет|даю|потолок|если решите|за работу)",
            statement,
        ):
            if not re.search(r"какая цена|в объявлении|указана|написана|по цене за", left):
                score = max(score, 0.46 + 0.35 * score)
        if (
            re.search(r"\bза\s*$", left)
            and candidate.number >= 500
            and not re.search(
                r"купил|взял|делал|заплатил|отдал|платил|стоят|уже|берут|вчера|в прошл|деньги за|"
                r"назначил|продал|выставил|ездил|обошл|у вас|покупал|предопл|кто согласится",
                left,
            )
        ):
            score = max(score, 0.42 + 0.25 * score)
        if re.match(r"предложили|даю\b|работаем\b", right) and re.search(r"\bза$", left):
            score = max(score, 0.56)
        if re.search(r"(?:записаться|окошк|запись|свободно|удобно|время|дат[уа])", previous):
            if candidate.number <= 31 and candidate.scale == 1:
                score *= 0.5
    return score


def rank_offers(candidates, scores):
    """Compare credible offers that differ by at most 50% after scale alignment."""
    best = int(np.argmax(scores))
    ref = candidates[best]
    if scores[best] < 0.3 or ref.value == 0:
        return
    for i, candidate in enumerate(candidates):
        if i == best or scores[i] < 0.30 or not candidate.value or candidate.raw == ref.raw:
            continue
        ratio = candidate.value / ref.value
        # A buyer can switch from 750000 to 800 (thousand), or from 1.1 to 1150.
        if candidate.scale == 1 or ref.scale == 1:
            ratio /= 1000 ** round(log(ratio, 1000))
        if 1.001 < ratio <= 1.5:
            scores[i] += 0.15
            if i > best and candidate.turn > ref.turn:
                scores[i] += 0.16
        elif abs(ratio - 1) <= 0.001 and candidate.scale > ref.scale:
            scores[i] += 0.08


def decisions(rows, frame, scores, offset):
    groups = defaultdict(list)
    for chat, score in zip(frame["chat"], scores, strict=True):
        groups[chat - offset].append(score)
    results = []
    for i, row in enumerate(rows):
        if i not in groups:
            continue
        msgs = [dict(msg, clean=clean(msg["text"])) for msg in row["payload"]]
        candidates = mentions(msgs)
        adjusted = [
            adjust(c, s, msgs, row["vertical"]) for c, s in zip(candidates, groups[i], strict=True)
        ]
        rank_offers(candidates, adjusted)
        results.extend(adjusted)
    return np.array(results)
