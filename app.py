import base64
import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
ACCENT = "#006D62"
RAW_COLUMNS = [
    "name", "year", "km_driven", "fuel", "seller_type", "transmission", "owner",
    "mileage", "engine", "max_power", "torque", "seats",
]
MODEL_FILES = {
    "Ridge с новыми признаками": "car_price_model.pickle",
    "Ridge с One-Hot": "models/ridge_ohe.pickle",
    "Линейная регрессия": "models/linear.pickle",
    "Линейная регрессия со стандартизацией": "models/linear_scaled.pickle",
    "Lasso, alpha=1": "models/lasso_default.pickle",
    "Lasso, alpha=10 000": "models/lasso_alpha_10000.pickle",
    "Lasso после GridSearch": "models/lasso_cv.pickle",
    "ElasticNet после GridSearch": "models/elastic_net_cv.pickle",
    "L0, λ=0": "models/l0_0.pickle",
    "L0, λ=100 млн": "models/l0_100000000.pickle",
    "L0, λ=1 млрд": "models/l0_1000000000.pickle",
    "L0, λ=10 млрд": "models/l0_10000000000.pickle",
}
EDA_FIGURES = {
    "Пирсон · линейные связи": ("corr = df_train.corr(numeric_only=True)", 0),
    "Кендалл · ранговые связи": ("kendall_corr =", 0),
    "PhiK · числовые и категориальные признаки": ("import phik", 0),
    "Pairplot · train": ("def show_pairplot", 0),
    "Pairplot · test": ('show_pairplot(df_test, "test")', 0),
    "Цена и мощность · пробег": ("kendall_corr =", 1),
    "Цена и мощность · число мест": ("kendall_corr =", 2),
    "Цена и мощность · год выпуска": ("kendall_corr =", 3),
    "Новые признаки и цена · Пирсон": ("feature_correlations =", 0),
}


@st.cache_resource
def load_artifact(model_name="Ridge с новыми признаками"):
    with (ROOT / MODEL_FILES[model_name]).open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_data():
    train = pd.read_csv(ROOT / "data" / "cars_train.csv")
    example = pd.read_csv(ROOT / "data" / "cars_test.csv", nrows=3)[RAW_COLUMNS]
    return train, example


@st.cache_data
def load_eda_figure(label):
    marker, image_index = EDA_FIGURES[label]
    path = ROOT / "AI_HW1_Regression_with_inference_pro.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if marker not in "".join(cell.get("source", [])):
            continue
        images = [
            output["data"]["image/png"]
            for output in cell.get("outputs", [])
            if "image/png" in output.get("data", {})
        ]
        if image_index < len(images):
            image = images[image_index]
            return base64.b64decode("".join(image))
    return None


def parse_torque(value):
    if pd.isna(value):
        return np.nan, np.nan
    if isinstance(value, (int, float)):
        return float(value), np.nan

    text = value.lower().replace(" at ", "@")
    text = "".join(text.split()).replace(",", "")
    text = text.replace("–", "-").replace("~", "-")
    text, _, units = text.replace("(kgm@rpm)", "#kgm").replace("(nm@rpm)", "#nm").partition("#")
    moment, _, rpm_text = text.replace("+/-", "±").replace("/", "@").partition("@")
    moment = moment.partition("(")[0]
    is_kgm = moment.endswith("kgm") or units == "kgm"
    torque = pd.to_numeric(moment.removesuffix("kgm").removesuffix("nm"), errors="coerce")
    if is_kgm:
        torque *= 9.80665

    rpm_text = rpm_text.removesuffix("rpm")
    rpm_parts = rpm_text.split("±")
    if len(rpm_parts) == 2:
        rpm = sum(pd.to_numeric(rpm_parts, errors="coerce"))
    else:
        rpm = pd.to_numeric(rpm_text.rsplit("-", 1)[-1], errors="coerce")

    return torque, rpm


def add_car_features(features, full_names):
    centered_year = features["year"] - 2010
    model_names = full_names.str.replace("Land Rover", "Land-Rover", regex=False)
    model_names = model_names.str.replace("Ashok Leyland", "Ashok-Leyland", regex=False)
    return features.assign(
        model_family=model_names.str.split().str[:2].str.join(" "),
        year_squared=centered_year ** 2,
        power_squared=features["max_power"] ** 2,
        log_km=np.log1p(features["km_driven"]),
        power_per_liter=1000 * features["max_power"] / features["engine"],
        year_power=centered_year * features["max_power"],
        brand_transmission=features["name"] + " / " + features["transmission"],
        brand_fuel=features["name"] + " / " + features["fuel"],
        seller_owner=features["seller_type"] + " / " + features["owner"],
    )


def prepare_features(cars, medians):
    missing = [column for column in RAW_COLUMNS if column not in cars]
    if missing:
        raise ValueError(f"В CSV не хватает столбцов: {', '.join(missing)}.")
    if cars.empty:
        raise ValueError("В таблице нет машин.")

    features = cars[RAW_COLUMNS].copy()
    for column in ("name", "fuel", "seller_type", "transmission", "owner"):
        features[column] = features[column].astype("string").str.strip()
        if features[column].fillna("").eq("").any():
            raise ValueError(f"Заполните пустые значения в столбце {column}.")

    for column in ("mileage", "engine", "max_power"):
        values = features[column].astype("string").str.split().str[0]
        features[column] = pd.to_numeric(values, errors="coerce").astype(float)

    if "max_torque_rpm" in cars:
        features["torque"] = pd.to_numeric(features["torque"], errors="coerce")
        features["max_torque_rpm"] = pd.to_numeric(cars["max_torque_rpm"], errors="coerce")
    else:
        torque = features["torque"].map(parse_torque)
        features[["torque", "max_torque_rpm"]] = pd.DataFrame(
            torque.tolist(), index=features.index, dtype=float
        )

    for column in ("year", "km_driven", "seats"):
        features[column] = pd.to_numeric(features[column], errors="coerce")
    features = features.fillna(medians)
    numeric = features.select_dtypes(include="number")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("В числовых столбцах есть бесконечные значения.")
    if features["engine"].lt(1).any() or features["km_driven"].lt(0).any():
        raise ValueError("Объём двигателя должен быть положительным, а пробег — неотрицательным.")

    features[["engine", "seats"]] = features[["engine", "seats"]].astype(int)
    full_names = features["name"].copy()
    features["name"] = full_names.str.split().str[0]
    return add_car_features(features, full_names)


def predict(cars, artifact):
    features = prepare_features(cars, artifact["feature_medians"])
    if not artifact["engineered_features"]:
        features = features[artifact["feature_columns"]]
    if artifact["scaler"] is not None:
        features = artifact["scaler"].transform(features)
    model = artifact["model"]
    if isinstance(model, dict):
        rows = np.asarray(features)
        subset = list(model["subset"])
        return model["weights"][0] + rows[:, subset] @ model["weights"][1:]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories")
        return model.predict(features)


def format_number(value):
    return f"{value:,.0f}".replace(",", " ")


def draw_form(train, example, artifact, model_name):
    defaults = prepare_features(example.head(1), artifact["feature_medians"]).iloc[0]

    with st.form("car_form"):
        name = st.text_input("Полное название машины", value=example["name"].iloc[0])
        left, middle, right = st.columns(3)
        year = left.number_input("Год выпуска", min_value=1900, max_value=2100, value=int(defaults["year"]))
        km_driven = middle.number_input("Пробег, км", min_value=0, value=int(defaults["km_driven"]))
        seats = right.number_input("Число мест", min_value=1, value=int(defaults["seats"]))

        engine = left.number_input("Объём двигателя, см³", min_value=1, value=int(defaults["engine"]))
        max_power = middle.number_input("Мощность, л. с.", min_value=0.0, value=float(defaults["max_power"]))
        mileage = right.number_input("Топливная экономичность, км/л или км/кг", min_value=0.0, value=float(defaults["mileage"]))

        torque = left.number_input("Крутящий момент, Н·м", min_value=0.0, value=float(defaults["torque"]))
        rpm = middle.number_input("Обороты при максимальном моменте", min_value=0.0, value=float(defaults["max_torque_rpm"]))
        labels = {
            "fuel": "Топливо",
            "transmission": "Коробка передач",
            "seller_type": "Тип продавца",
            "owner": "Категория владельца",
        }
        categories = {}
        for (column, label), destination in zip(labels.items(), (right, left, middle, right)):
            options = sorted(set(train[column].dropna()) | {defaults[column]})
            categories[column] = destination.selectbox(label, options, index=options.index(defaults[column]))

        submitted = st.form_submit_button("Рассчитать цену", type="primary")

    if submitted:
        car = pd.DataFrame([{
            "name": name, "year": year, "km_driven": km_driven, "seats": seats,
            "engine": engine, "max_power": max_power, "mileage": mileage,
            "torque": torque, "max_torque_rpm": rpm, **categories,
        }])
        try:
            price = predict(car, artifact)[0]
        except ValueError as error:
            st.session_state.pop("price_estimate", None)
            st.error(str(error))
        else:
            st.session_state["price_estimate"] = (model_name, price)

    estimate = st.session_state.get("price_estimate")
    if isinstance(estimate, tuple) and estimate[0] == model_name:
        st.metric("Оценка цены", format_number(estimate[1]))
        st.caption("Цена в единицах исходного набора данных.")


def draw_upload(example, artifact):
    upload = st.file_uploader("Загрузите CSV с характеристиками машин", type="csv")
    st.download_button(
        "Скачать пример CSV", example.to_csv(index=False),
        file_name="cars_example.csv", mime="text/csv",
    )
    if upload is None:
        return

    try:
        cars = pd.read_csv(upload)
        prices = predict(cars, artifact)
    except ValueError as error:
        st.error(f"Не удалось обработать CSV. {error}")
        return

    results = cars.drop(columns="predicted_price", errors="ignore").copy()
    results.insert(0, "predicted_price", prices.round(2))
    st.metric("Оценено машин", format_number(len(results)))
    st.dataframe(results, hide_index=True)
    st.download_button(
        "Скачать прогнозы", results.to_csv(index=False),
        file_name="car_price_predictions.csv", mime="text/csv", type="primary",
    )


def draw_distributions(train):
    cars = train.assign(brand=train["name"].str.split().str[0])
    brand = st.selectbox("Марка", ["Все марки", *sorted(cars["brand"].unique())])
    if brand != "Все марки":
        cars = cars[cars["brand"] == brand]

    count, price, distance = st.columns(3)
    count.metric("Машин в train", format_number(len(cars)))
    price.metric("Медианная цена", format_number(cars["selling_price"].median()))
    distance.metric("Медианный пробег, км", format_number(cars["km_driven"].median()))

    st.subheader("Распределение цен")
    bins = [0, 200_000, 400_000, 600_000, 800_000, 1_000_000, 1_500_000, 2_000_000, np.inf]
    labels = ["0–200", "200–400", "400–600", "600–800", "800–1000", "1000–1500", "1500–2000", "2000+"]
    price_bands = pd.cut(cars["selling_price"], bins, labels=labels, include_lowest=True)
    distribution = price_bands.value_counts(sort=False).rename("cars").rename_axis("band").reset_index()
    distribution["band"] = distribution["band"].astype(str)
    st.bar_chart(
        distribution, x="band", y="cars", x_label="Цена, тыс.", y_label="Машин",
        color=ACCENT, sort=False, height=280,
    )

    st.subheader("Пробег и цена")
    points = cars[["km_driven", "selling_price"]]
    if len(points) > 1200:
        points = points.sample(1200, random_state=42)
        st.caption("На графике показаны 1 200 случайных машин из выбранной группы.")
    st.scatter_chart(points, x="km_driven", y="selling_price", x_label="Пробег, км",
                     y_label="Цена продажи", color=ACCENT, height=320)

    st.subheader("Состав выборки")
    left, right = st.columns(2)
    with left:
        fuel_counts = cars["fuel"].value_counts().rename("Машин").rename_axis("Топливо").reset_index()
        st.bar_chart(fuel_counts, x="Топливо", y="Машин", color=ACCENT, height=240)
    with right:
        missing = cars.isna().sum().loc[lambda values: values > 0].sort_values(ascending=False)
        if missing.empty:
            st.caption("Пропусков у выбранной марки нет.")
        else:
            missing_counts = missing.rename("Пропусков").rename_axis("Признак").reset_index()
            st.bar_chart(missing_counts, x="Признак", y="Пропусков", color=ACCENT, height=240)


def draw_eda(train):
    report = st.radio("Раздел EDA", ("Графики из ноутбука", "Распределения и состав"), horizontal=True)
    if report == "Распределения и состав":
        draw_distributions(train)
        return

    label = st.selectbox("График", list(EDA_FIGURES))
    figure = load_eda_figure(label)
    if figure is None:
        st.info("У этого графика нет сохранённого вывода в ноутбуке.")
    else:
        st.image(figure, width="stretch")


def coefficients_for(artifact):
    model = artifact["model"]
    names = artifact["feature_columns"]
    groups = ["Числовые"] * len(names)
    if isinstance(model, dict):
        weights = np.zeros(len(names))
        weights[list(model["subset"])] = model["weights"][1:]
    else:
        if hasattr(model, "named_steps"):
            preprocessor = model.named_steps.get("columntransformer")
            if preprocessor is not None:
                names = preprocessor.get_feature_names_out()
                groups = ["Числовые" if name.startswith("numeric__") else "Категориальные" for name in names]
                names = [name.split("__", 1)[1] for name in names]
            model = model.steps[-1][1]
        weights = model.coef_
    return pd.DataFrame({"Признак": names, "Коэффициент": weights, "Группа": groups})


def draw_coefficients(artifact, model_name):
    weights = coefficients_for(artifact)
    if weights["Группа"].nunique() > 1:
        group = st.radio("Признаки", ("Все", "Числовые", "Категориальные"), horizontal=True)
        if group != "Все":
            weights = weights[weights["Группа"] == group]
    weights = weights.sort_values("Коэффициент", key=abs, ascending=False)
    weights = weights.sort_values("Группа", ascending=False, kind="stable")
    st.subheader(model_name)
    st.caption(f"Коэффициентов на графике: {len(weights)}. Длинный график прокручивается внутри блока.")
    with st.container(height=560 if len(weights) > 24 else "content"):
        st.bar_chart(
            weights, x="Признак", y="Коэффициент", horizontal=True, sort=False,
            color="Группа" if weights["Группа"].nunique() > 1 else ACCENT,
            height=max(300, len(weights) * 18 + 50),
        )
    if model_name == "Линейная регрессия":
        st.caption("Числовые коэффициенты даны в исходных единицах признаков.")
    elif model_name.startswith("L0"):
        st.caption("Числовые признаки стандартизированы. Нулевые веса соответствуют отброшенным признакам.")
    elif model_name.startswith("Ridge"):
        st.caption("Числовые признаки стандартизированы. Веса категорий отсчитываются от базовой категории.")
    else:
        st.caption("Коэффициенты относятся к стандартизированным числовым признакам.")
    with st.expander("Таблица коэффициентов выбранной группы"):
        st.dataframe(weights.round(0), hide_index=True)


def main():
    st.set_page_config(page_title="Цена автомобиля", page_icon="🚘", layout="wide")
    st.title("Цена автомобиля")
    st.caption("Оценка по характеристикам машины и сравнение обученных моделей")

    model_name = st.selectbox("Модель для прогноза и графика коэффициентов", list(MODEL_FILES))
    artifact = load_artifact(model_name)
    train, example = load_data()
    prediction, eda, coefficients = st.tabs(["Оценка цены", "Данные", "Коэффициенты"])

    with prediction:
        mode = st.radio("Способ ввода", ("Одна машина", "Загрузить CSV"), horizontal=True)
        if mode == "Одна машина":
            draw_form(train, example, artifact, model_name)
        else:
            draw_upload(example, artifact)

    with eda:
        draw_eda(train)

    with coefficients:
        draw_coefficients(artifact, model_name)


if __name__ == "__main__":
    main()
