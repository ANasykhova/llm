"""Fit two text classifiers and one decision tree ensemble on Services."""

import re

import numpy as np
from catboost import CatBoostClassifier
from features import clean, nearest
from prices import mentions
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .ranker import design

roles = {
    "client": r"заказ|заинтересован|надо|услуг|стоит|по цене|работа|расценки|можете|возможн|цена|сдела|посчита",
    "counter": r"дорого|дороговато|слишком|не подходит|дешевле|другие|мне .{0,8}предлаг|предложили|не интересно",
    "budget": r"бюджет|рас+читыв|в пределах|на сумму|в районе|уложи|располагаю|готов[ыа]? заплат|на руках|по оплате|оплата",
    "valuation": r"просят|покупал|платил|отдал за|сделали за|мне считали|предлагают|на авито|продал[аи]? |обошл",
    "booking": r"записаться|записат|модель за|запишите|запись|запишит|окошко",
    "clarify": r"стоит \d|входит в|что входит|получается за|это с|почему|за что|только за|в объявлении|написано|написанно|указано|какая цена|получается|актуальн[аы]?|стоимость \d|цена \d",
    "buyback": r"скуп|отдам|выкуп|на ходу|для продажи|продать|продам|заберете|возьмете|на разбор|двигатель|обмен|сколько дадите|менее чем|принимаете|без торга|даю за|купите|примете|автомобил|минимальная цена|за сколько возьм|фото машины",
    "question": r"какая ваша цена|цен[ау] (?:предлагайте|назовите|видите|хотите)|ваша цена|сколько хотите|в какую цену|какая цена|какую цену|стоимость хотите|ориентир по цене|назовите цену|сумма какая|сколько за|по сумме|крайняя цена|сколько (?:за|ожидаете|хотели)",
    "pay": r"за\s*\d|готов|продам|хочу|отдам|интересует|торг|предлагаю|куплю|давайте|рассмотрите|даю\b|в идеале",
    "money": r"\d\s*(?:[₽ркk]|руб|тыс|мил|тыщ|тр|т\.р)\b|рублей|лям|₽",
    "units": r"кв|площад|час|дли|объем|размер|минут|дет[еи]|человек|сколько (?:шт|чел|комн)|метр",
    "where": r"адрес|куда|откуда|когда|сколько вам лет|число|дата|какое время|во сколько|сколько (?:времени|часов)|врем[яе]",
    "reject": r"нет|не соглас|извин|сожале|не смо|не под|не получ|маловат|дорого|слишком|не интере|предложен|мало|отказ|не могу",
    "accept": r"да\b|хорош|соглас|догово|подходит|приед|адрес|забирай|телефон|давайте",
}


def contextual(rows):
    pats = [re.compile(v) for v in roles.values()]
    for row in rows:
        msgs = [dict(m, clean=clean(m["text"])) for m in row["payload"]]
        allbuy = " ".join(m["clean"] for m in msgs if not m["side"])
        allsel = " ".join(m["clean"] for m in msgs if m["side"])
        for c in mentions(msgs):
            before = msgs[c.turn]["text"][: c.start]
            after = msgs[c.turn]["text"][c.end :]
            pre = nearest(msgs, c.turn, -1, True)[-180:]
            post = nearest(msgs, c.turn, 1, True)[:180]
            own = clean(before)[-85:] + " " + clean(c.raw) + " " + clean(after)[:85]
            vec = [
                int(bool(p.search(text))) for text in [own, allbuy, allsel, pre, post] for p in pats
            ]
            yield vec


def compute(f, rows):
    a = f[f.Services == 1]
    indexes = sorted(set(a.chat))
    vec = np.array(list(contextual([rows[i] for i in indexes])), dtype="float32")
    numeric = np.concatenate([design(a), vec], axis=-1)

    sel = a.split.eq("val").to_numpy()
    mask = (a.split.str.startswith("fold") & ~sel).to_numpy()

    y = a.label.to_numpy()[mask]
    x = StandardScaler().fit(numeric[mask]).transform(numeric).clip(-4, 4)
    feats = [csr_matrix(x * 0.08)]
    for col in ["local", "feedback", "dialog"]:
        v = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True, min_df=3)
        feats.append(v.fit(a.loc[mask, col]).transform(a[col]))
    xx = hstack(feats, format="csr")
    results = []
    for c in [1.0, 12.0]:
        m = LogisticRegression(C=c, max_iter=300, random_state=5, solver="liblinear").fit(
            xx[mask], y
        )
        results.append(m.predict_proba(xx[sel])[:, 1])
    m = CatBoostClassifier(
        iterations=350,
        depth=5,
        learning_rate=0.07,
        random_seed=23,
        thread_count=2,
        allow_writing_files=False,
        verbose=False,
    )
    results.append(m.fit(numeric[mask], y).predict_proba(numeric[sel])[:, 1])
    return a.index[sel], np.stack(results, -1) @ np.array([0.2, 0.3, 0.5])
