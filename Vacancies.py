import os
import re
import time
import warnings
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    IsolationForest, RandomForestClassifier, GradientBoostingClassifier,
    AdaBoostClassifier, StackingClassifier
)

# 7 базовых алгоритмов классификации
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
)

warnings.filterwarnings('ignore')
sns.set_theme(style="whitegrid")

# ==============================================================================
# 1. СБОР ДАННЫХ С ПЛАТФОРМЫ HH.RU ЧЕРЕЗ ОФИЦИАЛЬНЫЙ API (Пункт 1)
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "hh_vacancies.csv")


def collect_hh_vacancies(queries=("Python", "Data Scientist", "Аналитик данных", "Java", "Frontend"), pages=10):
    """Сбор реальных вакансий с api.hh.ru с соблюдением лимитов запросов."""
    url = "https://" + "api.hh.ru/vacancies"
    headers = {
        "HH-User-Agent": "VacancyAnalyticsStudy/1.0 (ivanov.research@yandex.ru)",
        "User-Agent": "VacancyAnalyticsStudy/1.0 (ivanov.research@yandex.ru)"
    }
    records = list()

    for query in queries:
        for page in range(pages):
            params = {
                "text": query,
                "area": 113,
                "page": page,
                "per_page": 100
            }
            resp = requests.get(url, headers=headers, params=params, timeout=15)
            if resp.status_code != 200:
                print(f"Остановка на запросе '{query}', стр. {page}: статус {resp.status_code}")
                break
            items = resp.json().get("items", list())
            if not items:
                break

    print("Начинаем автоматизированный сбор данных с api.hh.ru...")
    for query in queries:
        for page in range(pages):
            params = {
                "text": query,
                "area": 113,  # 113 — вся Россия
                "per_page": 50,
                "page": page
            }
            resp = requests.get(url, params=params, headers=headers, timeout=10)
            if resp.status_code != 200:
                print(f"Остановка на запросе '{query}', стр. {page}: статус {resp.status_code}")
                break
            if resp.status_code != 200:
                print(f"Ошибка сервера: код {resp.status_code}, ответ: {resp.text[:200]}")
                break
            items = resp.json().get("items", [])

            for item in items:
                salary = item.get("salary") or {}
                snippet = item.get("snippet") or {}
                experience = item.get("experience") or {}
                schedule = item.get("schedule") or {}
                employment = item.get("employment") or {}
                area = item.get("area") or {}
                employer = item.get("employer") or {}

                records.append({
                    "id": item.get("id"),
                    "search_query": query,
                    "name": item.get("name"),
                    "area_name": area.get("name"),
                    "employer_name": employer.get("name"),
                    "employer_trusted": int(bool(employer.get("trusted"))),
                    "salary_from": salary.get("from"),
                    "salary_to": salary.get("to"),
                    "salary_currency": salary.get("currency"),
                    "experience": experience.get("name"),
                    "schedule": schedule.get("name"),
                    "employment": employment.get("name"),
                    "requirement": snippet.get("requirement"),
                    "responsibility": snippet.get("responsibility"),
                    "has_test": int(bool(item.get("has_test"))),
                    "published_at": item.get("published_at")
                })
            time.sleep(0.25)

    df_collected = pd.DataFrame(records).drop_duplicates(subset=["id"])
    df_collected.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")
    print(f"Сбор завершен! Уникальных вакансий сохранено: {len(df_collected)}")
    return df_collected


if os.path.exists(CSV_PATH):
    df = pd.read_csv("hh_vacancies.csv")
    print(f"Датасет загружен из локального файла {CSV_PATH}. Размер: {df.shape}")
else:
    df = collect_hh_vacancies()

    if df.empty:
        raise RuntimeError(
            "Не удалось загрузить вакансии (таблица пуста). Проверьте доступ к API или используйте локальный CSV-файл.")

# ==============================================================================
# 2. ПРЕДВАРИТЕЛЬНЫЙ АНАЛИЗ, ОЧИСТКА И ФОРМИРОВАНИЕ ЦЕЛЕВОЙ ПЕРЕМЕННОЙ (Пункты 2-3)
# ==============================================================================
print("\n--- Информация о пропусках в сырых данных hh.ru ---")
print(df.isnull().sum())

df = df.dropna(subset=["experience", "name"]).copy()
df["target_senior_level"] = df["experience"].apply(
    lambda x: 1 if x in ["От 3 до 6 лет", "Более 6 лет"] else 0
)

df["has_salary"] = (df["salary_from"].notnull() | df["salary_to"].notnull()).astype(int)

for col in ["name", "requirement", "responsibility"]:
    df[col] = df[col].fillna("").apply(lambda t: re.sub(r"<[^>]+>", " ", str(t)).lower())
    df[col] = df[col].apply(lambda t: re.sub(r"[^a-zа-я0-9+#\s]", " ", t))

df["full_text"] = df["name"] + " " + df["requirement"] + " " + df["responsibility"]

df["text_len"] = df["full_text"].str.len()
df["word_count"] = df["full_text"].str.split().str.len()
df["is_moscow_spb"] = df["area_name"].isin(["Москва", "Санкт-Петербург"]).astype(int)

cat_features = ["schedule", "employment", "search_query"]
for col in cat_features:
    df[col] = df[col].fillna("Не указано")

num_features = ["employer_trusted", "has_salary", "has_test", "text_len", "is_moscow_spb"]

print("\nБаланс классов целевой переменной (0 - Junior/Junior+, 1 - Middle+/Senior):")
print(df["target_senior_level"].value_counts(normalize=True).round(4))

# ==============================================================================
# 3. ОПИСАТЕЛЬНЫЙ АНАЛИЗ (EDA) И ВИЗУАЛИЗАЦИЯ (Пункт 4)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

# 1. Первый график: распределение классов
sns.countplot(data=df, x="target_senior_level", ax=axes[0], palette="Set2")
axes[0].set_title("Распределение целевого класса (hh.ru)")
axes[0].set_xlabel("Уровень (0: до 3 лет, 1: от 3 лет)")
axes[0].set_ylabel("Количество вакансий")

# 2. Второй график: распределение длины текста
df_plot = df.copy()
df_plot["Уровень специалиста"] = df_plot["target_senior_level"].map({
    0: "Junior / Base (до 3 лет)",
    1: "Middle+ / Senior (от 3 лет)"
})
sns.histplot(
    data=df_plot, x="text_len", hue="Уровень специалиста",
    bins=30, kde=True, ax=axes[1]
)
axes[1].set_title("Распределение длины описания вакансии")
axes[1].set_xlabel("Длина текста (символов)")
axes[1].set_ylabel("Количество вакансий")

# 3. Третий график: коррелограмма на русском языке
rus_names = {
    "employer_trusted": "Проверенный работодатель",
    "has_salary": "Указана зарплата",
    "has_test": "Есть тестовое задание",
    "text_len": "Длина описания",
    "is_moscow_spb": "Москва / СПб",
    "target_senior_level": "Уровень Senior+"
}
corr_df = df[num_features + ["target_senior_level"]].rename(columns=rus_names)
corr = corr_df.corr()

sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=axes[2])
axes[2].set_title("Коррелограмма числовых признаков")
axes[2].tick_params(axis="x", rotation=35)

plt.tight_layout()
plt.show()

# ==============================================================================
# 4. ОБУЧЕНИЕ БЕЗ УЧИТЕЛЯ: SVD, КЛАСТЕРИЗАЦИЯ K-MEANS, ISOLATION FOREST (Пункт 5)
# ==============================================================================
tfidf_unsup = TfidfVectorizer(max_features=1000)
X_unsup = tfidf_unsup.fit_transform(df["full_text"])

svd = TruncatedSVD(n_components=2, random_state=42)
X_svd = svd.fit_transform(X_unsup)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["cluster"] = kmeans.fit_predict(X_svd)

iso = IsolationForest(contamination=0.05, random_state=42)
anomalies = iso.fit_predict(df[num_features])
print(f"\nНайдено аномальных объявлений (Isolation Forest): {(anomalies == -1).sum()}")

plt.figure(figsize=(7, 5))
plt.scatter(X_svd[:, 0], X_svd[:, 1], c=df["cluster"], cmap="viridis", alpha=0.6, s=20)
plt.title("Кластеризация вакансий hh.ru в пространстве TruncatedSVD")
plt.xlabel("Главная компонента 1")
plt.ylabel("Главная компонента 2")
plt.colorbar(label="Номер кластера")
plt.show()

# ==============================================================================
# 5. РАЗДЕЛЕНИЕ НА ВЫБОРКИ И ВЕКТОРИЗАЦИЯ ПРИЗНАКОВ (Пункты 3, 6)
# ==============================================================================
X = df[["full_text"] + cat_features + num_features]
y = df["target_senior_level"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

preprocessor = ColumnTransformer(
    transformers=[
        ("text", TfidfVectorizer(max_features=3000, ngram_range=(1, 2)), "full_text"),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
        ("num", StandardScaler(with_mean=False), num_features)
    ]
)

X_train_vec = preprocessor.fit_transform(X_train)
X_test_vec = preprocessor.transform(X_test)
print(f"\nРазмерность матрицы признаков после преобразования: {X_train_vec.shape}")

# ==============================================================================
# 6. ОБУЧЕНИЕ 7 БАЗОВЫХ МОДЕЛЕЙ И 4 АНСАМБЛЕЙ С ЗАМЕРОМ ВРЕМЕНИ (Пункты 7-8)
# ==============================================================================
models = {
    # 7 базовых алгоритмов
    "1. Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    "2. Complement Naive Bayes": ComplementNB(),
    "3. KNN (k=7)": KNeighborsClassifier(n_neighbors=7),
    "4. Decision Tree": DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=42),
    "5. Linear SVC": LinearSVC(class_weight="balanced", random_state=42),
    "6. SGD Classifier": SGDClassifier(loss="log_loss", class_weight="balanced", random_state=42),
    "7. MLP Neural Network": MLPClassifier(hidden_layer_sizes=(64,), max_iter=40, random_state=42),

    # 4 ансамблевых метода
    "8. [Ensemble] Random Forest": RandomForestClassifier(
        n_estimators=150, class_weight="balanced", n_jobs=-1, random_state=42
    ),
    "9. [Ensemble] AdaBoost": AdaBoostClassifier(n_estimators=60, random_state=42),
    "10. [Ensemble] Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    "11. [Ensemble] Stacking": StackingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ("rf", RandomForestClassifier(n_estimators=80, class_weight="balanced", random_state=42)),
            ("nb", ComplementNB())
        ],
        final_estimator=LogisticRegression(),
        cv=3,
        n_jobs=-1
    )
}

results = []
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    t0 = time.perf_counter()
    model.fit(X_train_vec, y_train)
    train_time = time.perf_counter() - t0

    y_pred = model.predict(X_test_vec)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test_vec)[:, 1]
    else:
        y_prob = model.decision_function(X_test_vec)

    cv_f1 = cross_val_score(model, X_train_vec, y_train, cv=skf, scoring="f1", n_jobs=-1).mean()

    results.append({
        "Алгоритм": name,
        "CV F1 (5-fold)": round(cv_f1, 4),
        "Test Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Test Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "Test F1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),
        "Время (сек.)": round(train_time, 4)
    })

results_df = pd.DataFrame(results)
print("\n=== СРАВНИТЕЛЬНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ (ДАННЫЕ HH.RU) ===")
print(results_df.to_string(index=False))

# ==============================================================================
# 7. ОПТИМИЗАЦИЯ ГИПЕРПАРАМЕТРОВ ЛУЧШЕГО АНСАМБЛЯ (Пункт 9)
# ==============================================================================
param_dist = {
    "n_estimators": list((100, 200, 300)),
    "max_depth": [15, 30, None],
    "min_samples_split": [2, 5, 10]
}

rf_opt = RandomizedSearchCV(
    RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1),
    param_distributions=param_dist,
    n_iter=5,
    scoring="f1",
    cv=3,
    random_state=42
)

t0 = time.perf_counter()
rf_opt.fit(X_train_vec, y_train)
search_time = time.perf_counter() - t0

y_pred_opt = rf_opt.best_estimator_.predict(X_test_vec)
print(f"\nОптимальные гиперпараметры Random Forest: {rf_opt.best_params_}")
print(f"F1 после оптимизации на чистом тесте: {f1_score(y_test, y_pred_opt):.4f} (время подбора: {search_time:.2f} с)")

# ==============================================================================
# 8. ИТОГОВАЯ ВИЗУАЛИЗАЦИЯ (Пункт 10)
# ==============================================================================
rus_models = {
    "1. Logistic Regression": "1. Логистическая регрессия",
    "2. Complement Naive Bayes": "2. Наивный Байес",
    "3. KNN (k=7)": "3. Метод k-ближайших соседей",
    "4. Decision Tree": "4. Решающее дерево",
    "5. Linear SVC": "5. Метод опорных векторов",
    "6. SGD Classifier": "6. Стохастический градиентный спуск",
    "7. MLP Neural Network": "7. Многослойный перцептрон (MLP)",
    "8. [Ensemble] Random Forest": "8. [Ансамбль] Случайный лес",
    "9. [Ensemble] AdaBoost": "9. [Ансамбль] AdaBoost",
    "10. [Ensemble] Gradient Boosting": "10. [Ансамбль] Градиентный бустинг",
    "11. [Ensemble] Stacking": "11. [Ансамбль] Стекинг"
}

results_plot = results_df.copy()
results_plot["Алгоритм"] = results_plot["Алгоритм"].replace(rus_models)

fig, axes = plt.subplots(1, 2, figsize=(17, 6))

# 1. Сравнение моделей по F1-мере
sns.barplot(data=results_plot, y="Алгоритм", x="Test F1", ax=axes[0], palette="viridis")
axes[0].set_title("Сравнение моделей по метрике F1-score (данные hh.ru)")
axes[0].set_xlabel("F1-мера на тестовой выборке")
axes[0].set_ylabel("Алгоритм классификации")

# 2. Матрица ошибок на русском языке
cm = confusion_matrix(y_test, y_pred_opt)
disp = ConfusionMatrixDisplay(
    cm,
    display_labels=["Начальный\n(до 3 лет)", "Опытный\n(от 3 лет)"]
)
disp.plot(ax=axes[1], cmap="Blues")
axes[1].set_title("Матрица ошибок оптимизированного ансамбля")
axes[1].set_xlabel("Предсказанный класс")
axes[1].set_ylabel("Истинный класс")
axes[1].grid(False)

plt.tight_layout()
plt.subplots_adjust(left=0.22)
plt.show()