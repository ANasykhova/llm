"""Synthetic checks of the second pass and its speaker-aware input."""

import unittest

from gate import render
from prices import mentions
from review import one
from test_solution import dialogue


def check(row, current="NONE", previous="NONE", confidence=0.8, p=0.6):
    n = len(mentions(row["payload"]))
    return one(row, current, previous, confidence, [p] * n, [p] * n)[0]


class ReviewTests(unittest.TestCase):
    def test_seller_is_context_only(self):
        row = dialogue("Могу за 34к", "Только за 39", "Спасибо")
        windows, full = render([row], [0])
        self.assertEqual(len(windows), 1)
        self.assertIn("[0к]", windows[0])
        self.assertIn("только за 0", windows[0])
        self.assertEqual(len(full), 1)
        self.assertNotIn("34", full[0])

    def test_no_buyer_amount(self):
        row = dialogue("Снизите цену?", "Можно за 3400", "Дорого")
        self.assertEqual(check(row), "NONE")

    def test_spans_must_align(self):
        with self.assertRaises(ValueError):
            one(dialogue("Дам 850"), "NONE", "NONE", 0.75, [], [])

    def test_rate(self):
        row = dialogue("Мой бюджет 460₽/кг", vertical="Services")
        self.assertEqual(check(row, "460₽"), "460₽/кг")

    def test_tariff_inquiry(self):
        row = dialogue("Цена 8200?", vertical="Services")
        self.assertEqual(check(row, "8200", confidence=0.09, p=0.06), "NONE")

    def test_explicit_intent(self):
        row = dialogue("Готова записаться. Цена 8200?", vertical="Services")
        self.assertEqual(check(row, "8200", confidence=0.09, p=0.06), "8200")

    def test_informal_suffix(self):
        row = dialogue("За 3ка сегодня договоримся?", vertical="Services")
        self.assertEqual(check(row, "3"), "3ка")

    def test_partial_payment(self):
        row = dialogue("140 могу сразу, остальное в рассрочку?", vertical="Transport")
        self.assertEqual(check(row, "140"), "NONE")

    def test_follow_up_with_unit(self):
        row = dialogue("За 7200 заберу", "Да", "Установите цену 7200 рублей я закажу сразу")
        self.assertEqual(check(row, "7200"), "7200 рублей")

    def test_short_bid_rejected(self):
        row = dialogue("Здравствуйте. За 320?", "Нет", vertical="Realty")
        self.assertEqual(check(row, previous="320"), "320")

    def test_repair_range(self):
        row = dialogue("За 120-180 ремонт можно сделать?", vertical="Services")
        self.assertEqual(check(row, previous="180", confidence=0.56), "180")

    def test_competing_bid(self):
        row = dialogue(
            "Выкупаете?", "За 5 тысяч вас устроит?", "Нет, мне предложили за 6", vertical="Services"
        )
        self.assertEqual(check(row, previous="6"), "NONE")

    def test_vehicle_range(self):
        row = dialogue("180 запас хода? А цена какая?", "Нет, 150 км", vertical="Transport")
        self.assertEqual(check(row, "180"), "NONE")

    def test_separated_currency(self):
        row = dialogue("Уступите 78, т. ₽?", vertical="Transport")
        self.assertEqual(check(row, "78"), "78, т. ₽")

    def test_sentence_boundary(self):
        row = dialogue("Дам 87, т.к. доставка дорогая", vertical="Transport")
        self.assertEqual(check(row, "87"), "87")

    def test_price_per_sqm(self):
        row = dialogue("Рассмотрите 145тр/м2?", vertical="Realty")
        self.assertEqual(check(row, "145тр"), "145тр/м2")

    def test_limit_with_delivery(self):
        row = dialogue("9300 с учетом доставки", "А за сам товар?", "8850 край могу предложить")
        self.assertEqual(check(row, "9300"), "8850")

    def test_label_and_id_are_unused(self):
        row = dialogue("Мой бюджет 11200")
        other = dict(row, chat_id="foo", target="NONE")
        self.assertEqual(check(row), "11200")
        self.assertEqual(check(other), check(row))
        self.assertEqual(render([row], [0]), render([other], [0]))


if __name__ == "__main__":
    unittest.main()
