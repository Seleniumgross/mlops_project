from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


def read_prices(file):
    try:
        data = pd.read_csv(file)
    except (ValueError, OSError):
        st.error(f"Не удалось прочитать {file.name}. Проверьте, что это непустой CSV в кодировке UTF-8")
        st.stop()

    if "predicted_price" not in data:
        st.error(f"В файле {file.name} нет столбца predicted_price")
        st.stop()

    prices = pd.to_numeric(data["predicted_price"], errors="coerce")
    prices = prices[np.isfinite(prices) & (prices >= 0)]
    if prices.empty:
        st.error(f"В файле {file.name} нет подходящих цен")
        st.stop()
    if len(prices) < len(data):
        st.warning(f"{file.name} - пропущено строк с некорректной ценой: {len(data) - len(prices)}")
    return prices


st.set_page_config(page_title="Прогнозы аренды в Лондоне", layout="wide")
st.title("Прогнозы цены аренды в Лондоне")

with st.sidebar:
    st.header("Сравнение выборок")
    st.write("Одна строка CSV - один прогноз. Нужен столбец predicted_price, как в ответе API")
    baseline = st.file_uploader("Базовая выборка", type="csv")
    current = st.file_uploader("Новая выборка", type="csv")
    st.caption("Для сравнения загрузите оба файла. Чтобы вернуться к примеру, удалите их из полей загрузки")

samples = {}
if baseline is None and current is None:
    folder = Path(__file__).parent
    samples["Март"] = read_prices(folder / "predictions_march.csv")
    samples["Сентябрь"] = read_prices(folder / "predictions_september.csv")
    st.caption("Пример за 21 марта и 17 сентября 2026 года. Обе выборки оценены одним деревом глубины 7")
else:
    if baseline is not None:
        samples["Базовая"] = read_prices(baseline)
    if current is not None:
        samples["Новая"] = read_prices(current)

stats = []
shares = []
percentiles = [10, 25, 50, 75, 90, 95]
quantiles = pd.DataFrame({"Процентиль": percentiles})

# У обеих выборок одинаковые интервалы. Цена на границе попадает в правый интервал
bins = [0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, np.inf]
labels = ["До 50"] + [f"{i}-{i + 50}" for i in range(50, 500, 50)] + ["500 и выше"]

for name, prices in samples.items():
    stats.append({
        "Выборка": name,
        "Объявлений": len(prices),
        "Средняя цена": prices.mean(),
        "Медиана": prices.median(),
        "90-й процентиль": prices.quantile(0.9),
        "Минимум": prices.min(),
        "Максимум": prices.max(),
    })
    groups = pd.cut(prices, bins=bins, labels=labels, right=False)
    share = groups.value_counts(normalize=True, sort=False)
    shares.append(pd.DataFrame({"Выборка": name, "Цена": labels, "Доля": share.values}))
    quantiles[name] = prices.quantile(np.array(percentiles) / 100).values

st.dataframe(pd.DataFrame(stats).round(2), hide_index=True, width="stretch")
st.subheader("Как распределены прогнозы")
st.caption("Размеры выборок могут отличаться, поэтому по вертикали показана доля объявлений внутри каждой выборки")
names = list(samples)
chart = alt.Chart(pd.concat(shares, ignore_index=True)).mark_bar().encode(
    x=alt.X("Цена:N", sort=labels, axis=alt.Axis(labelAngle=0)),
    xOffset=alt.XOffset("Выборка:N", sort=names),
    y=alt.Y("Доля:Q", axis=alt.Axis(format=".0%")),
    color=alt.Color("Выборка:N", sort=names, scale=alt.Scale(range=["#24648F", "#CF572B"]),
                    legend=alt.Legend(orient="top", title=None)),
    tooltip=["Выборка:N", "Цена:N", alt.Tooltip("Доля:Q", format=".1%")],
).properties(height=270)
st.altair_chart(chart, width="stretch")

if len(names) == 2:
    base, new = names
    st.subheader("На сколько изменилась цена")
    st.caption(f"Для каждого процентиля показана разница «{new}» минус «{base}». 50-й процентиль - медиана")
    quantiles["Разница"] = quantiles[new] - quantiles[base]
    change = alt.Chart(quantiles.round(2)).encode(
        x=alt.X("Разница:Q", title="Разница в цене", scale=alt.Scale(padding=45), axis=alt.Axis(tickCount=8)),
        y=alt.Y("Процентиль:O", sort=percentiles),
        tooltip=["Процентиль:O", f"{base}:Q", f"{new}:Q", "Разница:Q"],
    )
    dots = change.mark_circle(size=115, opacity=1, color="#198578")
    values = change.mark_text(align="left", dx=10, fontSize=13).encode(text=alt.Text("Разница:Q", format=".2f"))
    st.altair_chart((dots + values).properties(height=220), width="stretch")
else:
    st.info("Добавьте вторую выборку, чтобы увидеть разницу цен по процентилям")
