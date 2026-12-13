"""Synthetic checks of the optional Services stage."""

import unittest

from test_solution import dialogue

from .service_terms import reconsider


class ServicesTest(unittest.TestCase):
    def test_low_confidence_question(self):
        row = dialogue("Цена 4200?", "Зависит от заказа", vertical="Services")
        self.assertEqual(reconsider(row, "4200", "4200", [0.035]), "NONE")

    def test_keep_actual_order(self):
        row = dialogue("Можно записаться?", "Да", "Цена 4200?", vertical="Services")
        self.assertEqual(reconsider(row, "4200", "4200", [0.05]), "4200")

    def test_offer_with_budget(self):
        row = dialogue("Желаемая сумма 27000", "Не сможем", vertical="Services")
        self.assertEqual(reconsider(row, "NONE", "NONE", [0.25]), "27000")

    def test_exclude_fee_question(self):
        row = dialogue("9800 это за что?", "За измерения", vertical="Services")
        self.assertEqual(reconsider(row, "9800", "9800", [0.5]), "NONE")

    def test_only_service(self):
        row = dialogue("Цена 4200?", "Уже продано", vertical="Goods")
        self.assertEqual(reconsider(row, "4200", "4200", [0.05]), "4200")
