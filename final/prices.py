"""Locate amount mentions without changing their original spelling."""

import re
from dataclasses import dataclass

SPACE = r"[ \t\u00a0\u202f]"
NUMBER = rf"\d+(?:[.,:’']\d+|{SPACE}*[.’']{SPACE}*\d{{3}}(?!\d)|{SPACE}+\d{{3}}(?!\d))*"
MILLION = r"(?:мил+и?он(?:а|ов)?|мильон|млн|милл?|мл|лям(?:а|ов)?|лимон(?:а|ов)?|кк|м|л)"
THOUSAND = r"(?:тысяч[аиуе]?|тыщ[аиу]?|тысч?|тисич|тисяч|тис|тыр|тыч|тыш|тиш|тсч|т|к|k)"
RUB = r"(?:руб(?:лей|ля|ль|ли)?|р|рэ|лур|доллар(?:а|ов)?|дирхам|₽|€|\$)"
SCALE = rf"(?:{MILLION}|{THOUSAND})"
SUFFIX = rf"(?:т[./]{SPACE}*р\.?|(?:млн|мил|тыс)\.{SPACE}*р(?:уб)?\.|{SCALE}(?:\.?{SPACE}*{RUB})?|{RUB})(?![а-яa-zё])"
COMPOUND = rf"(?:{MILLION}\.?{SPACE}*\d{{2,3}}(?!\d)(?:[.,]\d{{3}})?)"
PERIOD = rf"(?:/{SPACE}*мес(?:яц)?\b|\+{SPACE}*(?:ку|коммуналка|сч[её]тчики)\b)"
DIGITS = (
    rf"{NUMBER}(?:{SPACE}*{COMPOUND})?"
    rf"(?:{SPACE}*{SUFFIX}|\.(?:тыс|т\.?р|млн|р)\b|(?:ть|ку)\b)?"
    rf"(?:{PERIOD})?"
)
WORD = (
    r"ноль|один|одну|одна|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|"
    r"одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|"
    r"восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|пятьсят|шестьдесят|"
    r"семьдесят|восемьдесят|девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|"
    r"семьсот|восемьсот|девятьсот|тр[её]хсот|двухсот|полтора|полторы|полмиллиона|"
    r"мил+ион(?:а|ов)?|мильон|лям(?:а|ов|он)?|лимон|тысяч[аиу]?|тыщ[аиу]?|сотку|"
    r"полтинник|десятку|пят[её]рку|сотен|единичку|пятисот|двадцати|тридцати|косарь|косарей|косаря|полляма|полтос|сотка"
)
WORDS = rf"\b(?:{WORD})(?:{SPACE}+(?:{WORD})){{0,6}}\b(?:{SPACE}+{SUFFIX})?"
INVERTED = rf"\b(?:тысяч|тыс|миллион|лям|мил|рубля){SPACE}+(?:за{SPACE}+)?{DIGITS}"
AMOUNT = re.compile(rf"{INVERTED}|{DIGITS}|{WORDS}", re.I)
MASK = re.compile(r"<[A-Z_]+(?:-#\d+)?>|\\u[0-9a-fA-F]{4}")
THOUSANDS = re.compile(rf"{THOUSAND}\b|т\.?р|тыс|тыщ", re.I)
MILLIONS = re.compile(rf"{MILLION}\b|млн|милли|лям", re.I)


@dataclass
class Mention:
    raw: str
    start: int
    end: int
    turn: int
    number: float
    scale: int

    @property
    def value(self):
        return self.number * self.scale


def parse_number(raw):
    """Approximate comparison value. Never used as the output string."""
    text = raw.lower()
    scale = 1
    if MILLIONS.search(text):
        scale = 1_000_000
    elif THOUSANDS.search(text):
        scale = 1000
    digits = re.findall(r"\d+", text)
    if not digits:
        return 1, scale
    if len(digits) == 1:
        return int(digits[0][:15]), scale
    if len(digits) == 2 and (len(digits[1]) < 3 or (len(digits[0]) == 1 and scale == 1_000_000)):
        return float(".".join(digits)), scale
    return int("".join(digits)[:15]), scale


def mentions(messages):
    result = []
    for turn, message in enumerate(messages):
        if message["side"]:
            continue
        text = message["text"]
        masked = MASK.sub(lambda match: "#" * len(match[0]), text)
        for match in AMOUNT.finditer(masked):
            start, end = match.span()
            raw = text[start:end]
            number, scale = parse_number(raw)
            result.append(Mention(raw, start, end, turn, number, scale))
    return result
