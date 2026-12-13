"""Synthetic tests. No source dialogue is stored here."""

import csv
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from audit import upper_bound, rounded_ceiling
from checks import bootstrap_delta
from dialogue import reconcile
from prices import mentions
from negotiation import negotiate
from wording import wording
from refine import refine
from solve import export


def dialogue(*turns, vertical="Goods"):
    return {
        "chat_id": "007",
        "vertical": vertical,
        "payload": [{"side": bool(i % 2), "text": t} for i, t in enumerate(turns)],
    }


def predict_one(row, scores, baseline):
    parts = mentions(row["payload"])
    assert len(parts) == len(scores)
    frame = pd.DataFrame({"chat": [9] * len(parts), "score": scores})
    before = refine([row], frame, 9, [baseline])
    third = reconcile([row], frame, 9, before)
    return wording([row], negotiate([row], frame, 9, third))[0]


class PriceTests(unittest.TestCase):
    def test_quoted_bundle_or_each(self):
        row = dialogue("Какая цена?", "За 8200 отдам", "8200 за оба или за штуку?")
        self.assertEqual(predict_one(row, [0.81], "8200"), "NONE")

    def test_cash_after_trade(self):
        row = dialogue("Возможен обмен?", "Да, доплата 18000", "А за наличные заберу за 42000")
        self.assertEqual(predict_one(row, [0.91], "42000"), "42000")

    def test_trade_followup(self):
        row = dialogue("А обмен?", "Доплата 18 тысяч", "Давайте хотя бы 15700")
        self.assertEqual(predict_one(row, [0.83], "15700"), "NONE")

    def test_budget_not_asking_price(self):
        row = dialogue("32 обсуждаемо?", "Не готов, уже предлагают 38", "38 ваша крайняя цена?")
        self.assertEqual(predict_one(row, [0.22, 0.93], "38"), "32")

    def test_commitment(self):
        row = dialogue(
            "Можно на месяц?", "Озвучьте условия", "Если по 55 меня устраивает", vertical="Realty"
        )
        self.assertEqual(predict_one(row, [0.04], "NONE"), "55")

    def test_corrected_zero(self):
        row = dialogue("Я предложу 72000 р", "Я предложу 7200 р")
        row["payload"][1]["side"] = False
        self.assertEqual(predict_one(row, [0.96, 0.79], "72000 р"), "7200 р")

    def test_equivalent_offer(self):
        row = dialogue("За 72.000?", "За 77 отдам", "Давайте 72 и по рукам")
        self.assertEqual(predict_one(row, [0.81, 0.55], "72.000"), "72")

    def test_unusual_spacing(self):
        row = dialogue("За 2.м . 340т?", "Нет", vertical="Transport")
        self.assertEqual(wording([row], ["340т"]), ["2.м . 340т"])

    def test_reject_quote_other_service(self):
        row = dialogue("Нашла дешевле", "Сколько там берут?", "За 8500", vertical="Services")
        self.assertEqual(predict_one(row, [0.8], "8500"), "NONE")

    def test_outbound_ad(self):
        row = dialogue("Продаю ноутбук за 35800, заберете?", "Спасибо, нет", vertical="Services")
        self.assertEqual(predict_one(row, [0.83], "35800"), "NONE")

    def test_requested_service(self):
        row = dialogue("У меня бюджет 3300 руб, можно записаться?", "Нет", vertical="Services")
        self.assertEqual(predict_one(row, [0.8], "3300 руб"), "3300 руб")

    def test_seller_only(self):
        row = dialogue("Можете уступить?", "За 7650 отдам", "Дорого")
        self.assertEqual(predict_one(row, [], "NONE"), "NONE")

    def test_quoted_amount_rejected(self):
        row = dialogue("Дам 8400", "Соглашусь на 9700", "Дорого за 9700")
        self.assertEqual(predict_one(row, [0.8, 0.94], "9700"), "8400")

    def test_counteroffer(self):
        row = dialogue("За 12000?", "Мало", "13к?", "Нет")
        self.assertEqual(predict_one(row, [0.88, 0.20], "12000"), "13к")

    def test_reply_after_offer(self):
        row = dialogue("5600 не устроит?", "Не отдам")
        self.assertEqual(predict_one(row, [0.04], "NONE"), "5600")

    def test_budget_range(self):
        row = dialogue("Могу за 70–75 тыс забрать", "Не могу")
        self.assertEqual(predict_one(row, [0.0, 0.06], "NONE"), "75 тыс")

    def test_discount_only(self):
        row = dialogue("Возможна скидка на 700?", "Нет")
        self.assertEqual(predict_one(row, [0.62], "700"), "NONE")

    def test_correction(self):
        row = dialogue("Дам 17000", "Принято", "Я ошибся, хотел 16000")
        self.assertEqual(predict_one(row, [0.91, 0.28], "17000"), "16000")

    def test_meeting_time(self):
        row = dialogue("Могу к 18:30 к вам подъехать?", "Да", vertical="Transport")
        self.assertEqual(predict_one(row, [0.89], "18:30 к"), "NONE")

    def test_quoted_asking_price(self):
        row = dialogue("За 4500 заберу", "Не могу", "Строго 5200 р?")
        self.assertEqual(predict_one(row, [0.65, 0.96], "5200 р"), "4500")

    def test_budget_answer(self):
        row = dialogue("Нужен ремонт", "Какой у вас бюджет?", "До 42к", vertical="Services")
        self.assertEqual(predict_one(row, [0.04], "NONE"), "42к")

    def test_seller_budget_is_not_a_bid(self):
        row = dialogue("Сколько стоит?", "Уложимся в 9000", "Для меня дорого")
        self.assertEqual(predict_one(row, [], "NONE"), "NONE")

    def test_competing_model_numbers(self):
        row = dialogue("Предлагаю за 3110 4500, за 3112 4900 р")
        self.assertEqual(predict_one(row, [0.86, 0.1, 0.23, 0.18], "3110"), "4900 р")

    def test_simple_offer(self):
        row = dialogue("Предлагаю за комплект 6500 рублей", "Согласен")
        self.assertEqual(predict_one(row, [0.97], "6500 рублей"), "6500 рублей")

    def test_resale(self):
        row = dialogue("Не могу продать потом за 9.000 руб", "Ваша цена?", "Дам 8500")
        self.assertEqual(predict_one(row, [0.94, 0.6], "9.000 руб"), "8500")

    def test_output_format(self):
        row = dialogue("Готова отдать 12,5 К")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "answer.csv"
            export(path, [row], ["12,5 К"])
            with path.open(encoding="utf-8", newline="") as stream:
                self.assertEqual(
                    list(csv.reader(stream)), [["chat_id", "target_price"], ["007", "12,5 К"]]
                )
            with self.assertRaises(ValueError):
                export(path, [row], ["12500"])

    def test_sold(self):
        row = dialogue("Можно посмотреть?", "Уже продали", "За 820?", vertical="Transport")
        self.assertEqual(predict_one(row, [0.85], "820"), "NONE")

    def test_repay_monthly(self):
        row = dialogue("В рассрочку по 27000 в месяц?", "Нет", vertical="Transport")
        self.assertEqual(predict_one(row, [0.81], "27000"), "NONE")

    def test_total_with_instalments(self):
        row = dialogue(
            "Куплю за 790000 в рассрочку по 50000 в месяц", "Хорошо", vertical="Transport"
        )
        self.assertEqual(predict_one(row, [0.99, 0.12], "790000"), "790000")

    def test_rent_and_deposit(self):
        row = dialogue(
            "Комната свободна?",
            "Да, за проживание сразу и залог",
            "А если 21000 сразу? А залог позже?",
            vertical="Realty",
        )
        self.assertEqual(predict_one(row, [0.05], "NONE"), "21000")

    def test_request_about_previous_listing(self):
        row = dialogue(
            "За 320?", "Нет", "Просто у вас стояла 320000, поэтому спросил", vertical="Transport"
        )
        self.assertEqual(predict_one(row, [0.84, 0.61], "320"), "NONE")

    def test_bound(self):
        # Exhaust all label sequences for a small example with a deletion, an
        # addition and a replacement. No better score may exceed the bound.
        from itertools import product

        old = ["20", "20", "NONE", "30"]
        new = ["20", "NONE", "25", "40"]
        for truth in product(["20", "25", "30", "40", "NONE"], repeat=4):
            t = sum(a != "NONE" for a in truth)
            f1 = 2 * sum(a == b != "NONE" for a, b in zip(old, truth)) / (3 + t)
            f2 = 2 * sum(a == b != "NONE" for a, b in zip(new, truth)) / (3 + t)
            self.assertLessEqual(f2, upper_bound(3, 3, 2, round(f1, 3)))

            if t:
                self.assertLessEqual(f2, rounded_ceiling(4, 3, 3, 2, round(f1, 3)))

    def test_bootstrap(self):
        rows = [dict(target="20", vertical="Goods"), dict(target="NONE", vertical="Realty")]
        self.assertEqual(list(bootstrap_delta(rows, ["NONE", "NONE"], ["20", "NONE"])), [0.5, 0.5])


if __name__ == "__main__":
    unittest.main()
