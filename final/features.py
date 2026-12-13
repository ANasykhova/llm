"""Features for ranking literal spans within a conversation."""

import math
import re
from collections import Counter

from prices import mentions
from intent import intent_features

LEFT = {
    "for": r"(?:^|[^\w])за\s*$",
    "to": r"\bдо\s*$",
    "from": r"\bот\s*$",
    "about": r"около|примерно|порядка|где.?то|район|предел|райен|раион|ориентир",
    "buy": r"возьм|возму|забер|забир|купл|покуп|приобр|забр|забра|отда|отдат|прода|продат|сним|снят|сдад|выкуп|беру|берем",
    "offer": r"могу|можем|даю|дам\b|дарю|готов|предл|вариант|рассмотр|предлож|давайте|давай\b|запла|даете|соглас|предлога|давал|дают|сможем",
    "limit": r"бюдж|макс|потолок|лимит|не более|не больше|не выше|не дороже|кра[йя]|расч[её]т|ра[сш]+чит|улож|уклад|располага|готов.{0,8}плат|не потян|хотел|планир|есть\b|на рук|всего|денег|могу дать|по карман|впиш|в наличии|больше нет|найду",
    "talk": r"торг|обсуд|договор|уступ|подвин|скин|сниз|подешев|цена|стоим|устро|возмож|интересн|реальн|сделае|получит|дорогов|пойд[её]т|нормальн|хватит|заинтерес|не хват|скид|предлож",
    "budget": r"бюджет|укладыв|уложи|рассчит|расчит|рассматр|максим|пределах|дороговат|по деньгам|хотелось бы|выйти на|верхн.{0,5}границ",
    "cash": r"налич|нал\b|живые|деньг|без (?:торг|обмен|кред)|сразу|сегодня|приед|подъед|приех|прямо сейчас|завтра|самовывоз|быстро|выеду|заеду",
    "wrong": r"обмен|доплат|поменя|меняете|скидк|сброс|скин|сбить|уступк|снижени|ремонт|вложен|доставк|авито дост|предопл|задат|залог|первонач|комисс|платеж|рассроч|пристав|долг|взнос|ежемес|в кредит|разниц",
    "other": r"наш[её]л|продал|брал|покупал|купил|взял|брали|продают|у других|на сайте|в объяв|указан|написан|стоят|стоит|продавал|выставл|в магазине|другие|на авито|раньше|видел|получается|обошл|обойд|у вас|показыв|новый",
    "specs": r"площад|ширин|длин|высот|размер|объем|пробег|мощност|срок|возраст|метр|вес|двигател|выпуск|количест|толщин|параметр|комнат|квадрат|времени|диаметр|этаж|рождени|километр|человек|график|сколько сто|установк|модел",
    "query": r"сколько|почем|какая цена|цена вопроса|какая стоимость|что по цене|расценк|какой ценник|подскажите|рассчита|посчита",
    "greet": r"здрав|добры|доброго|привет|день добрый|вечер добрый|салам|салям|алейк|доброе",
    "hard_limit": r"бюджет на услугу|на руках|крайняя цена|потолок|больше нет|это макс|предел\b|могу предлож|мо[её] предлож|только есть",
}
AFTER = {
    "count": r"^(?:шт|чел|ч\.|час|сут|дн|ден|дек|месяц|мес\b|минут|мин\b|недел|раз\b|гост|взрос|дет|год|лет|г\.|г\b|тыс\.? км|комн|года|ноч|машин|карт|эт[а.]|рублей дешевле|процент|числ|штук|спаль|взр|сот|девуш|двер|пар|квартир|янв|фев|март|апр|мая|май|июн|июл|авг|сент|окт|ноя|суток|дня)",
    "unit": r"^(?:[xх×*%/]|кв|км|см|мм|м[²2³3]|м\b|метр|куб|кубов|га\b|тон|кг|грам|л\b|лс|л\.с|гига|гб|gb|соток|дюйм|квадрат|сил|вольт|ватт|литр|сантиметр|размер|штук|квт|мест|длин)",
    "agree": r"^(?:устро|рассмотр|интерес|реаль|можно|возмож|норм|пойд|дад|соглас|хват|получ|готов|сдела|будет|и я |и заб|и при|заб|беру|выкуп|отд|куп|возь|возм|уступ|прода|нал|давай|сда|сним|да[мю]|предл|смож|край|макс|бюдж|если|это макс|потолок|руб|на рук)",
    "reject": r"дорого|много|не потян|не готов|не могу|слишком|не устро|накладн|не смо[гж]|не подхо|не интерес|не куп|не возьм|дороговат|перебор|дороже|великоват",
    "discount": r"^(?:скин|скид|уступ|сброс|доплат|торг|подвин|залог|влож|ремонт|дешевле|сверху|достав|на ремонт)",
}
REPLY = {
    "refusal": r"нет|не[ат]\b|мало|отказ|не от|не гот|не инт|не прод|не рассмотр|не уст|не могу|не получится|не смогу|исключено|не возм|не пойд|неа|удач|дороже|извин|смешно|низк|дешев|таких цен|нельзя|не будет|спасибо|не актуал|не стоит|больше|не куп|не устроит|не подходит|нереал|не вариант",
    "counter": r"торг|цен[ау]|край|миним|отда|забир|продам|уступ|дешев|ниже|меньше|дороже|готов|скин|обсужд|предлож|соглас|руб|стоимость|тыс|миллион|₽|денег",
    "accept": r"да\b|хорош|соглас|приезжа|когда|забир|можно|договор|ок\b|по рукам|устро|возмож|давайте",
    "request": r"предлага|предлож|ваш[аиу]? цен|почем|за сколько|сколько да|за ск|сколько хот|сколько гот|сколько у вас|какую сумму|бюдж|рассчит|сколько есть|ваш вариант|хотите за|хотел[иа] бы|сколько нужно|видите|по цене|ваша сумма|какая сумма|вас устроит",
}


def patterns(group):
    return {key: re.compile(value) for key, value in group.items()}


HINTS = patterns(LEFT)
RIGHT = patterns(AFTER)
SELLER = patterns(REPLY)


def clean(text):
    text = re.sub(r"\\u[\da-fA-F]{4}|<\w+(?:-#\d+)?>", " ", text)
    return " ".join(text.lower().replace("ё", "е").split())


def context_features(features, prefix, text, regexes):
    for name, regex in regexes.items():
        features[prefix + name] = int(bool(regex.search(text)))


def normalized(text):
    return re.sub(r"\d+(?:[.,]\d+)*", "0", text)


def nearest(messages, turn, step, seller):
    stop = len(messages) if step == 1 else -1
    for i in range(turn + step, stop, step):
        if messages[i]["side"] == seller and messages[i]["clean"]:
            return messages[i]["clean"]
    return ""


def extract(row, index):
    messages = row["payload"]
    candidates = mentions(messages)
    if not candidates:
        return
    vertical = row["vertical"]
    messages = [dict(msg, clean=clean(msg["text"])) for msg in messages]
    per_turn = Counter(c.turn for c in candidates)
    buyer = " | ".join(x["clean"] for x in messages if not x["side"])
    sellers = " | ".join(x["clean"] for x in messages if x["side"])
    for order, candidate in enumerate(candidates):
        k, raw = candidate.turn, candidate.raw
        text = messages[k]["text"]
        before = clean(text[: candidate.start])
        after = clean(text[candidate.end :])
        previous = nearest(messages, k, -1, True)
        reply = nearest(messages, k, 1, True)
        earlier = nearest(messages, k, -1, False)
        later = nearest(messages, k, 1, False)
        left = before[-48:]
        right = after[:48]
        short = left + " # " + right
        turn = messages[k]["clean"]
        context = earlier[-60:] + " | " + short + " | " + later[:60]
        amount = clean(raw)
        digits = re.sub(r"\D", "", raw)
        number = candidate.number
        has_unit = bool(re.search("[а-яa-z₽$€]", amount))
        features = {
            "chat": index,
            "raw": raw,
            "label": int(raw == row.get("target")),
            "local": normalized(before[-72:] + " # " + after[:72]),
            "dialog": normalized(
                earlier[-60:]
                + " | "
                + previous[-85:]
                + " > "
                + short
                + " < "
                + reply[:85]
                + " | "
                + later[:60]
            ),
            "feedback": normalized(previous[-100:] + " # " + reply[:100]),
            "has_money": int(bool(re.search(r"руб|р$|₽|€|\$|рэ|лур", amount))),
            "has_scale": int(bool(re.search(r"т[.р ]|т$|тыс|тыщ|[кk]$|мил|мл|лям", amount))),
            "unit": int(has_unit),
            "plain": int(amount.isdigit()),
            "word": int(not digits),
            "nchars": len(raw),
            "digits": len(digits),
            "fraction": int(bool(re.search(r"\d[.,]\d", amount))),
            "spaces": amount.count(" "),
            "value": math.log1p(candidate.value),
            "number": math.log1p(number),
            "round": len(digits) - len(digits.rstrip("0")),
            "first_digit": int(digits[:1] or -1),
            "last_digit": int(digits[-1:] or -1),
            "year": int(1950 <= number <= 2026),
            "time": int(":" in raw),
            "meter": int(amount.endswith((" м", "м", "л"))),
            "left_len": len(before),
            "right_len": len(after),
            "prefix_word": int(
                bool(re.search(r"[a-zа-я]$", before))
                and candidate.start > 0
                and text[candidate.start - 1].isalpha()
            ),
            "suffix_letter": int(text[candidate.end : candidate.end + 1].isalpha()),
            "question": int(after.startswith("?")),
            "qturn": int("?" in turn),
            "only": int(not (before + after).strip(" !.,?)(-+")),
            "range_end": int(bool(re.search(r"\d\w*\s*[-–—/]\s*$", left))),
            "range_start": int(bool(re.match(r"[-–—/]\s*\d", right))),
            "next_num": int(bool(re.match(r"(?:[.,;?! ]+)?\d", right))),
            "pre_num": int(bool(re.search(r"\d[.,;?! ]*$", left))),
            "mult_left": int(before.endswith(("x", "х", "*", "×", "/"))),
            "turn_len": len(turn),
            "chat_len": len(buyer),
            "seller_len": len(sellers),
            "turns": len(messages),
            "turn": k,
            "remaining": len(messages) - k - 1,
            "position": k / len(messages),
            "order": order,
            "count": len(candidates),
            "later_count": len(candidates) - order - 1,
            "same_turn": per_turn[k],
            "earlier": len(earlier),
            "later": len(later),
            "prev": len(previous),
            "reply": len(reply),
            "reply_question": int("?" in reply),
            "reply_numbers": len(re.findall(r"\d+", reply)),
            "prev_numbers": len(re.findall(r"\d+", previous)),
            "prev_question": int("?" in previous),
            "seller_echo": int(
                bool(digits and re.search(r"(?<!\d)" + re.escape(digits) + r"(?!\d)", previous))
            ),
            "seller_said": int(bool(digits and digits in sellers)),
            "bigger": sum(c.value > candidate.value for c in candidates),
            "smaller": sum(c.value < candidate.value for c in candidates),
            "bigger_unscaled": sum(c.number > number for c in candidates),
            "smaller_unscaled": sum(c.number < number for c in candidates),
            "repeat": sum(c.raw == raw for c in candidates),
            "early_larger": sum(c.number > number for c in candidates[:order]),
            "late_larger": sum(c.number > number for c in candidates[order + 1 :]),
        }
        for category in ("Transport", "Goods", "Realty", "Services"):
            features[category] = int(category == vertical)
        context_features(features, "l_", left, HINTS)
        context_features(features, "r_", right, HINTS)
        context_features(features, "around_", context, HINTS)
        context_features(features, "next_", right.lstrip(",. !?)-"), RIGHT)
        context_features(features, "previous_", previous[-160:], SELLER)
        context_features(features, "reply_", reply[:160], SELLER)
        features.update(intent_features(before, after, previous, reply))
        yield features
