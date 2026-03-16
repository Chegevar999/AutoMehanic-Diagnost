import os
import re
import json
from typing import List, Dict, Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# ============================================================
# 1. НАСТРОЙКИ ПРИЛОЖЕНИЯ
# ============================================================

st.set_page_config(
    page_title="AutoMechanic AI",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 AutoMechanic AI")
st.subheader("Диагностика авто: ТО, классификация проблем, дефекты по фото, смета ремонта")


# ============================================================
# 2. БАЗА РЕГЛАМЕНТА ТО
# ============================================================

MAINTENANCE_RULES = [
    {
        "min_km": 0,
        "max_km": 10000,
        "works": [
            "Замена масла двигателя",
            "Замена масляного фильтра",
            "Общая диагностика автомобиля",
            "Проверка уровней жидкостей"
        ]
    },
    {
        "min_km": 10001,
        "max_km": 20000,
        "works": [
            "Замена масла двигателя",
            "Замена масляного фильтра",
            "Замена воздушного фильтра",
            "Проверка тормозных колодок",
            "Диагностика подвески"
        ]
    },
    {
        "min_km": 20001,
        "max_km": 40000,
        "works": [
            "Замена масла двигателя",
            "Замена масляного фильтра",
            "Замена воздушного фильтра",
            "Замена салонного фильтра",
            "Диагностика подвески",
            "Проверка аккумулятора",
            "Проверка тормозной системы"
        ]
    },
    {
        "min_km": 40001,
        "max_km": 60000,
        "works": [
            "Замена масла двигателя",
            "Замена масляного фильтра",
            "Замена воздушного фильтра",
            "Замена салонного фильтра",
            "Замена свечей зажигания",
            "Замена тормозной жидкости",
            "Расширенная диагностика подвески"
        ]
    },
    {
        "min_km": 60001,
        "max_km": 100000,
        "works": [
            "Замена масла двигателя",
            "Замена масляного фильтра",
            "Замена воздушного фильтра",
            "Замена салонного фильтра",
            "Замена свечей зажигания",
            "Проверка приводных ремней",
            "Диагностика двигателя",
            "Диагностика коробки передач",
            "Диагностика ходовой части"
        ]
    },
    {
        "min_km": 100001,
        "max_km": 9999999,
        "works": [
            "Замена масла двигателя",
            "Замена масляного фильтра",
            "Полная диагностика двигателя",
            "Полная диагностика ходовой",
            "Проверка цепи/ремня ГРМ",
            "Проверка системы охлаждения",
            "Проверка коробки передач",
            "Проверка тормозной системы",
            "Проверка рулевого управления"
        ]
    }
]


def get_maintenance_plan(mileage: int) -> List[str]:
    """Возвращает список работ по регламенту ТО в зависимости от пробега."""
    for rule in MAINTENANCE_RULES:
        if rule["min_km"] <= mileage <= rule["max_km"]:
            return rule["works"]
    return ["Нет данных по регламенту для указанного пробега"]


# ============================================================
# 3. ДАННЫЕ ДЛЯ КЛАССИФИКАЦИИ ЖАЛОБ
# ============================================================

def get_sample_symptom_dataset() -> pd.DataFrame:
    """Небольшой встроенный датасет для обучения базового классификатора жалоб."""
    data = [
        ("стучит спереди на кочках", "Подвеска"),
        ("глухой стук в подвеске", "Подвеска"),
        ("скрип при повороте руля", "Рулевое управление"),
        ("машину тянет вправо", "Рулевое управление"),
        ("вибрация на скорости", "Ходовая часть"),
        ("бьет руль на скорости", "Ходовая часть"),
        ("свист при торможении", "Тормозная система"),
        ("тормоза стали мягкие", "Тормозная система"),
        ("плохо заводится утром", "Двигатель"),
        ("троит двигатель", "Двигатель"),
        ("плавают обороты", "Двигатель"),
        ("машина дымит", "Двигатель"),
        ("горит чек", "Электрика"),
        ("не работает стеклоподъемник", "Электрика"),
        ("аккумулятор быстро садится", "Электрика"),
        ("коробка пинается", "Трансмиссия"),
        ("при переключении рывки", "Трансмиссия"),
        ("шум из коробки", "Трансмиссия"),
        ("печка плохо греет", "Система охлаждения"),
        ("двигатель перегревается", "Система охлаждения"),
        ("утечка антифриза", "Система охлаждения"),
        ("кондиционер не холодит", "Климатическая система"),
        ("пахнет бензином", "Топливная система"),
        ("увеличился расход топлива", "Топливная система"),
        ("сильный шум из выхлопа", "Выхлопная система"),
        ("дребезжит глушитель", "Выхлопная система"),
    ]
    return pd.DataFrame(data, columns=["text", "label"])


@st.cache_resource
def train_symptom_classifier():
    """
    Обучает простой NLP-классификатор жалоб.
    Можно заменить встроенный датасет на свой CSV в будущем.
    """
    df = get_sample_symptom_dataset()

    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=2000))
    ])

    model.fit(df["text"], df["label"])
    return model


def predict_symptom_category(text: str) -> Tuple[str, Dict[str, float]]:
    """
    Предсказывает категорию проблемы по тексту.
    """
    model = train_symptom_classifier()
    pred = model.predict([text])[0]

    probs_dict = {}
    if hasattr(model.named_steps["clf"], "predict_proba"):
        probs = model.predict_proba([text])[0]
        classes = model.named_steps["clf"].classes_
        probs_dict = {cls: float(prob) for cls, prob in zip(classes, probs)}

    return pred, probs_dict


# ============================================================
# 4. БАЗА СМЕТЫ РЕМОНТА
# ============================================================

REPAIR_COSTS = {
    "Подвеска": [
        {"work": "Диагностика подвески", "price": 5000},
        {"work": "Проверка амортизаторов и стоек", "price": 4000},
    ],
    "Рулевое управление": [
        {"work": "Диагностика рулевого управления", "price": 5000},
        {"work": "Проверка рулевых тяг и наконечников", "price": 6000},
        {"work": "Развал-схождение", "price": 12000},
    ],
    "Ходовая часть": [
        {"work": "Диагностика ходовой", "price": 5000},
        {"work": "Балансировка колес", "price": 8000},
    ],
    "Тормозная система": [
        {"work": "Диагностика тормозной системы", "price": 5000},
        {"work": "Проверка колодок и дисков", "price": 3000},
        {"work": "Прокачка тормозов", "price": 6000},
    ],
    "Двигатель": [
        {"work": "Компьютерная диагностика двигателя", "price": 7000},
        {"work": "Проверка свечей зажигания", "price": 3000},
        {"work": "Проверка системы зажигания", "price": 5000},
    ],
    "Электрика": [
        {"work": "Диагностика электрики", "price": 7000},
        {"work": "Проверка аккумулятора", "price": 2000},
        {"work": "Проверка предохранителей и цепей", "price": 4000},
    ],
    "Трансмиссия": [
        {"work": "Диагностика коробки передач", "price": 9000},
        {"work": "Проверка уровня и состояния масла АКПП/МКПП", "price": 3000},
    ],
    "Система охлаждения": [
        {"work": "Диагностика системы охлаждения", "price": 6000},
        {"work": "Проверка радиатора и патрубков", "price": 4000},
    ],
    "Климатическая система": [
        {"work": "Диагностика кондиционера", "price": 7000},
        {"work": "Проверка фреона", "price": 5000},
    ],
    "Топливная система": [
        {"work": "Диагностика топливной системы", "price": 7000},
        {"work": "Проверка форсунок", "price": 6000},
    ],
    "Выхлопная система": [
        {"work": "Осмотр выхлопной системы", "price": 3000},
        {"work": "Проверка глушителя и креплений", "price": 4000},
    ]
}

DAMAGE_REPAIR_RULES = {
    "scratch": [
        {"part": "Кузовная панель", "work": "Полировка/локальная покраска", "price": 25000},
        {"part": "Расходные материалы", "work": "Краска, лак, грунт", "price": 10000},
    ],
    "dent": [
        {"part": "Кузовная панель", "work": "Рихтовка/вытяжка вмятины", "price": 30000},
        {"part": "Расходные материалы", "work": "Подготовка и покраска", "price": 15000},
    ],
    "crack": [
        {"part": "Бампер/пластик", "work": "Ремонт трещины или замена", "price": 40000},
        {"part": "Расходные материалы", "work": "Покраска пластика", "price": 12000},
    ],
}


def estimate_cost_from_symptom(category: str) -> Tuple[pd.DataFrame, int]:
    rows = REPAIR_COSTS.get(category, [])
    if not rows:
        return pd.DataFrame(columns=["Работа", "Цена"]), 0

    df = pd.DataFrame(rows)
    df.columns = ["Работа", "Цена"]
    total = int(df["Цена"].sum())
    return df, total


def estimate_cost_from_damage(damages: List[str]) -> Tuple[pd.DataFrame, int]:
    rows = []
    for dmg in damages:
        for item in DAMAGE_REPAIR_RULES.get(dmg, []):
            rows.append({
                "Запчасть/узел": item["part"],
                "Работа": item["work"],
                "Цена": item["price"]
            })

    if not rows:
        return pd.DataFrame(columns=["Запчасть/узел", "Работа", "Цена"]), 0

    df = pd.DataFrame(rows)
    total = int(df["Цена"].sum())
    return df, total


# ============================================================
# 5. АНАЛИЗ ФОТО
# ============================================================

def pil_to_cv2(image: Image.Image) -> np.ndarray:
    """PIL -> OpenCV BGR"""
    img = np.array(image)
    if len(img.shape) == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def detect_damage_demo(image: Image.Image) -> Tuple[List[Dict], np.ndarray]:
    """
    Demo-детекция повреждений:
    - ищет длинные резкие темные линии как условные царапины
    - ищет крупные контуры как условные вмятины/дефекты
    Это не промышленная модель, а учебный прототип.
    """
    img_bgr = pil_to_cv2(image)
    vis = img_bgr.copy()

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Поиск "царапин" как линий/контуров
    edges = cv2.Canny(blur, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    results = []
    h, w = gray.shape

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        aspect_ratio = bw / (bh + 1e-5)

        # "царапина" — длинная узкая область
        if area > 300 and (aspect_ratio > 3 or aspect_ratio < 0.33):
            results.append({
                "label": "scratch",
                "confidence": 0.55,
                "bbox": [x, y, x + bw, y + bh]
            })
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 255, 255), 2)
            cv2.putText(vis, "scratch", (x, max(20, y - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # "вмятина" — относительно крупная область
        elif area > (w * h) * 0.01:
            results.append({
                "label": "dent",
                "confidence": 0.50,
                "bbox": [x, y, x + bw, y + bh]
            })
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), (255, 0, 0), 2)
            cv2.putText(vis, "dent", (x, max(20, y - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
    return results, vis_rgb


def detect_damage_yolo(image: Image.Image, model_path: str = "best.pt") -> Tuple[List[Dict], np.ndarray]:
    """
    YOLO-режим. Сработает только если установлен ultralytics
    и рядом лежит обученная модель best.pt.
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        raise RuntimeError("Библиотека ultralytics не установлена. Установи: pip install ultralytics")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Не найден файл модели: {model_path}")

    model = YOLO(model_path)

    img_rgb = np.array(image.convert("RGB"))
    results = model(img_rgb)

    vis = img_rgb.copy()
    detections = []

    for result in results:
        if result.boxes is None:
            continue

        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        clss = result.boxes.cls.cpu().numpy()

        names = result.names

        for box, conf, cls_id in zip(boxes, confs, clss):
            x1, y1, x2, y2 = map(int, box)
            label = names[int(cls_id)]

            detections.append({
                "label": label,
                "confidence": float(conf),
                "bbox": [x1, y1, x2, y2]
            })

            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(vis, f"{label} {conf:.2f}", (x1, max(20, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    return detections, vis


def analyze_damage(image: Image.Image, use_yolo: bool = False) -> Tuple[List[Dict], np.ndarray, str]:
    """
    Общая функция анализа фото.
    """
    if use_yolo:
        try:
            detections, vis = detect_damage_yolo(image)
            return detections, vis, "YOLO"
        except Exception as e:
            demo_detections, demo_vis = detect_damage_demo(image)
            return demo_detections, demo_vis, f"DEMO fallback ({e})"
    else:
        detections, vis = detect_damage_demo(image)
        return detections, vis, "DEMO"


# ============================================================
# 6. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================

def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def get_damage_labels(detections: List[Dict]) -> List[str]:
    labels = []
    for d in detections:
        lbl = d.get("label")
        if lbl not in labels:
            labels.append(lbl)
    return labels


def build_final_summary(
    mileage: int,
    symptom_text: str,
    symptom_category: str,
    maintenance_works: List[str],
    damages: List[str],
    symptom_cost_total: int,
    damage_cost_total: int
) -> str:
    lines = []
    lines.append(f"Пробег: {mileage} км")
    lines.append(f"Жалоба клиента: {symptom_text}")
    lines.append(f"Вероятная категория неисправности: {symptom_category}")
    lines.append("Регламентные работы ТО:")
    for item in maintenance_works:
        lines.append(f"- {item}")

    if damages:
        lines.append("Выявленные повреждения по фото:")
        for d in damages:
            lines.append(f"- {d}")
    else:
        lines.append("Повреждения по фото не обнаружены или не распознаны.")

    total = symptom_cost_total + damage_cost_total
    lines.append(f"Ориентировочная сумма ремонта/обслуживания: {total} ₸")

    return "\n".join(lines)


# ============================================================
# 7. SIDEBAR
# ============================================================

st.sidebar.header("⚙️ Настройки")
use_yolo = st.sidebar.checkbox("Использовать YOLO, если есть best.pt", value=False)
show_probabilities = st.sidebar.checkbox("Показывать вероятности классов", value=True)


# ============================================================
# 8. ОСНОВНОЙ UI
# ============================================================

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 1) Данные автомобиля")
    brand = st.text_input("Марка", value="Changan")
    model = st.text_input("Модель", value="CS55 Plus")
    year = st.number_input("Год выпуска", min_value=1990, max_value=2035, value=2022, step=1)
    mileage = st.number_input("Пробег (км)", min_value=0, max_value=1000000, value=45000, step=1000)

    st.markdown("### 2) Жалоба клиента")
    symptom_text = st.text_area(
        "Опишите проблему",
        value="стучит спереди на кочках"
    )

with col2:
    st.markdown("### 3) Фото автомобиля")
    uploaded_file = st.file_uploader(
        "Загрузите фото машины",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Загруженное изображение", use_container_width=True)
    else:
        image = None


if st.button("🔍 Выполнить диагностику", use_container_width=True):
    symptom_text = normalize_text(symptom_text)

    # 1. ТО
    maintenance_works = get_maintenance_plan(int(mileage))

    # 2. Жалоба -> класс
    symptom_category, probs = predict_symptom_category(symptom_text)

    # 3. Фото -> повреждения
    detections = []
    vis_img = None
    detector_name = "Не использовался"

    if image is not None:
        detections, vis_img, detector_name = analyze_damage(image, use_yolo=use_yolo)

    damage_labels = get_damage_labels(detections)

    # 4. Смета по жалобе
    symptom_cost_df, symptom_total = estimate_cost_from_symptom(symptom_category)

    # 5. Смета по фото
    damage_cost_df, damage_total = estimate_cost_from_damage(damage_labels)

    # 6. Общий результат
    total_price = symptom_total + damage_total

    st.success("Диагностика завершена")

    res1, res2 = st.columns(2)

    with res1:
        st.markdown("## 🛠 Регламент ТО")
        for idx, work in enumerate(maintenance_works, start=1):
            st.write(f"{idx}. {work}")

        st.markdown("## 🧠 Классификация проблемы")
        st.write(f"**Вероятный узел/система:** {symptom_category}")

        if show_probabilities and probs:
            prob_df = pd.DataFrame({
                "Категория": list(probs.keys()),
                "Вероятность": list(probs.values())
            }).sort_values("Вероятность", ascending=False)
            st.dataframe(prob_df, use_container_width=True)

    with res2:
        st.markdown("## 📷 Анализ фото")
        st.write(f"**Режим детекции:** {detector_name}")

        if image is None:
            st.info("Фото не загружено")
        else:
            if vis_img is not None:
                st.image(vis_img, caption="Результат анализа фото", use_container_width=True)

            if detections:
                det_df = pd.DataFrame([
                    {
                        "Тип дефекта": d["label"],
                        "Уверенность": round(d["confidence"], 2),
                        "bbox": str(d["bbox"])
                    }
                    for d in detections
                ])
                st.dataframe(det_df, use_container_width=True)
            else:
                st.warning("Повреждения не обнаружены")

    st.markdown("---")
    st.markdown("## 💰 Предварительная смета")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### По жалобе клиента")
        if not symptom_cost_df.empty:
            st.dataframe(symptom_cost_df, use_container_width=True)
        else:
            st.info("Нет данных")
        st.write(f"**Итого по жалобе:** {symptom_total} ₸")

    with c2:
        st.markdown("### По фото / кузовным дефектам")
        if not damage_cost_df.empty:
            st.dataframe(damage_cost_df, use_container_width=True)
        else:
            st.info("Нет данных")
        st.write(f"**Итого по дефектам:** {damage_total} ₸")

    st.markdown("## 🧾 Общая сумма")
    st.metric("Итоговая ориентировочная стоимость", f"{total_price} ₸")

    summary_text = build_final_summary(
        mileage=int(mileage),
        symptom_text=symptom_text,
        symptom_category=symptom_category,
        maintenance_works=maintenance_works,
        damages=damage_labels,
        symptom_cost_total=symptom_total,
        damage_cost_total=damage_total
    )

    st.markdown("## 📄 Итоговое заключение")
    st.text(summary_text)

    result_json = {
        "car": {
            "brand": brand,
            "model": model,
            "year": int(year),
            "mileage": int(mileage)
        },
        "symptom_text": symptom_text,
        "predicted_problem_category": symptom_category,
        "maintenance_works": maintenance_works,
        "detections": detections,
        "damage_labels": damage_labels,
        "symptom_estimate_total": symptom_total,
        "damage_estimate_total": damage_total,
        "final_total": total_price
    }

    st.download_button(
        label="⬇️ Скачать результат JSON",
        data=json.dumps(result_json, ensure_ascii=False, indent=2),
        file_name="diagnostic_result.json",
        mime="application/json"
    )

st.markdown("---")
st.caption("Прототип: AutoMechanic AI | Python + Streamlit + scikit-learn + OpenCV")