import os  # Работа с файловой системой и путями
import re  # Регулярные выражения для очистки текста
import time  # Замеры времени и паузы между запросами
import warnings  # Управление предупреждениями
import requests  # HTTP-запросы к API
import numpy as np  # Численные операции
import pandas as pd  # Работа с таблицами
import matplotlib.pyplot as plt  # Построение графиков
import seaborn as sns  # Красивые статистические графики

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, RandomizedSearchCV  # Разбиение выборки, стратифицированная кросс-валидация, оценка по фолдам, случайный поиск гиперпараметров
from sklearn.feature_extraction.text import TfidfVectorizer  # Превращение текста в TF-IDF признаки
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # Кодирование категорий и масштабирование чисел
from sklearn.compose import ColumnTransformer  # Разная обработка для разных столбцов
from sklearn.decomposition import TruncatedSVD  # Снижение размерности разреженных матриц
from sklearn.cluster import KMeans  # Кластеризация методом k-средних
from sklearn.ensemble import (  # Ансамблевые модели
    IsolationForest, RandomForestClassifier, GradientBoostingClassifier,  # Поиск аномалий, случайный лес, градиентный бустинг
    AdaBoostClassifier, StackingClassifier  # AdaBoost и стекинг
)  # Конец импорта ансамблей

# 7 базовых алгоритмов классификации
from sklearn.linear_model import LogisticRegression, SGDClassifier  # Логистическая регрессия и стохастический градиентный спуск
from sklearn.naive_bayes import ComplementNB  # Наивный Байес для текстов
from sklearn.neighbors import KNeighborsClassifier  # Метод k ближайших соседей
from sklearn.tree import DecisionTreeClassifier  # Решающее дерево
from sklearn.svm import LinearSVC  # Линейный метод опорных векторов
from sklearn.neural_network import MLPClassifier  # Многослойный перцептрон

from sklearn.metrics import (  # Метрики качества
    precision_score, recall_score, f1_score,  # Точность, полнота, F1
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay  # ROC-AUC, матрица ошибок, её отрисовка
)  # Конец импорта метрик

warnings.filterwarnings('ignore')  # Скрыть предупреждения
sns.set_theme(style="whitegrid")  # Светлая тема seaborn с сеткой

BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # Папка, где лежит скрипт
CSV_PATH = os.path.join(BASE_DIR, "hh_vacancies.csv")  # Путь к файлу с датасетом


def collect_hh_vacancies(queries=("Python", "Data Scientist", "Аналитик данных", "Java", "Frontend"), pages=10):  # Функция сбора вакансий: список запросов и число страниц
    """Сбор реальных вакансий с api.hh.ru с соблюдением лимитов запросов."""  # Описание функции
    url = "https://" + "api.hh.ru/vacancies"  # Адрес API вакансий
    headers = {  # Заголовки запроса
        "HH-User-Agent": "VacancyAnalyticsStudy/1.0 (ivanov.research@yandex.ru)",  # Идентификация приложения для hh.ru
        "User-Agent": "VacancyAnalyticsStudy/1.0 (ivanov.research@yandex.ru)"  # Стандартный User-Agent
    }  # Конец заголовков
    records = list()  # Список для собранных вакансий

    for query in queries:  # Перебор поисковых запросов
        for page in range(pages):  # Перебор страниц выдачи
            params = {  # Параметры пробного запроса
                "text": query,  # Текст поиска
                "area": 113,  # Регион: вся Россия
                "page": page,  # Номер страницы
                "per_page": 100  # Вакансий на странице
            }  # Конец параметров
            resp = requests.get(url, headers=headers, params=params, timeout=15)  # GET-запрос с таймаутом 15 с
            if resp.status_code != 200:  # Если ответ не успешный
                print(f"Остановка на запросе '{query}', стр. {page}: статус {resp.status_code}")  # Сообщение об ошибке
                break  # Прервать перебор страниц
            items = resp.json().get("items", list())  # Достать список вакансий из JSON
            if not items:  # Если вакансий нет
                break  # Прервать перебор страниц

    print("Начинаем автоматизированный сбор данных с api.hh.ru...")  # Сообщение о начале основного сбора
    for query in queries:  # Снова перебор запросов
        for page in range(pages):  # Перебор страниц
            params = {  # Параметры основного запроса
                "text": query,  # Текст поиска
                "area": 113,  # 113 — вся Россия
                "per_page": 50,  # Вакансий на странице
                "page": page  # Номер страницы
            }  # Конец параметров
            resp = requests.get(url, params=params, headers=headers, timeout=10)  # GET-запрос с таймаутом 10 с
            if resp.status_code != 200:  # Проверка статуса
                print(f"Остановка на запросе '{query}', стр. {page}: статус {resp.status_code}")  # Сообщение об остановке
                break  # Выход из цикла страниц
            if resp.status_code != 200:  # Повторная проверка (дублирует предыдущую и недостижима)
                print(f"Ошибка сервера: код {resp.status_code}, ответ: {resp.text[:200]}")  # Вывод кода и начала ответа
                break  # Выход из цикла страниц
            items = resp.json().get("items", [])  # Список вакансий со страницы

            for item in items:  # Перебор вакансий
                salary = item.get("salary") or {}  # Зарплата (или пустой словарь)
                snippet = item.get("snippet") or {}  # Краткие требования и обязанности
                experience = item.get("experience") or {}  # Требуемый опыт
                schedule = item.get("schedule") or {}  # График работы
                employment = item.get("employment") or {}  # Тип занятости
                area = item.get("area") or {}  # Город или регион
                employer = item.get("employer") or {}  # Работодатель

                records.append({  # Добавить запись о вакансии
                    "id": item.get("id"),  # Идентификатор вакансии
                    "search_query": query,  # Запрос, по которому найдена
                    "name": item.get("name"),  # Название вакансии
                    "area_name": area.get("name"),  # Название города
                    "employer_name": employer.get("name"),  # Название компании
                    "employer_trusted": int(bool(employer.get("trusted"))),  # Проверенный работодатель (0/1)
                    "salary_from": salary.get("from"),  # Зарплата от
                    "salary_to": salary.get("to"),  # Зарплата до
                    "salary_currency": salary.get("currency"),  # Валюта
                    "experience": experience.get("name"),  # Требуемый опыт
                    "schedule": schedule.get("name"),  # График работы
                    "employment": employment.get("name"),  # Тип занятости
                    "requirement": snippet.get("requirement"),  # Текст требований
                    "responsibility": snippet.get("responsibility"),  # Текст обязанностей
                    "has_test": int(bool(item.get("has_test"))),  # Есть тестовое задание (0/1)
                    "published_at": item.get("published_at")  # Дата публикации
                })  # Конец записи
            time.sleep(0.25)  # Пауза, чтобы не превышать лимиты API

    df_collected = pd.DataFrame(records).drop_duplicates(subset=["id"])  # Таблица без дублей по id
    df_collected.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")  # Сохранение в CSV
    print(f"Сбор завершен! Уникальных вакансий сохранено: {len(df_collected)}")  # Итог сбора
    return df_collected  # Вернуть таблицу


if os.path.exists(CSV_PATH):  # Если файл с данными уже есть
    df = pd.read_csv("hh_vacancies.csv")  # Загрузить его
    print(f"Датасет загружен из локального файла {CSV_PATH}. Размер: {df.shape}")  # Сообщение о размере
else:  # Иначе
    df = collect_hh_vacancies()  # Собрать данные с API

    if df.empty:  # Если данных нет
        raise RuntimeError(  # Остановить программу с ошибкой
            "Не удалось загрузить вакансии (таблица пуста). Проверьте доступ к API или используйте локальный CSV-файл.")  # Текст ошибки

print("\n--- Информация о пропусках в сырых данных hh.ru ---")  # Заголовок отчёта
print(df.isnull().sum())  # Число пропусков по столбцам

df = df.dropna(subset=["experience", "name"]).copy()  # Удалить строки без опыта и названия
df["target_senior_level"] = df["experience"].apply(  # Создать целевую переменную
    lambda x: 1 if x in ["От 3 до 6 лет", "Более 6 лет"] else 0  # 1 — опыт от 3 лет, иначе 0
)  # Конец apply

df["has_salary"] = (df["salary_from"].notnull() | df["salary_to"].notnull()).astype(int)  # Признак: указана ли зарплата

for col in ["name", "requirement", "responsibility"]:  # Перебор текстовых столбцов
    df[col] = df[col].fillna("").apply(lambda t: re.sub(r"<[^>]+>", " ", str(t)).lower())  # Пропуски в пустую строку, удаление HTML-тегов, нижний регистр
    df[col] = df[col].apply(lambda t: re.sub(r"[^a-zа-я0-9+#\s]", " ", t))  # Оставить буквы, цифры, + и #

df["full_text"] = df["name"] + " " + df["requirement"] + " " + df["responsibility"]  # Объединить тексты в один

df["text_len"] = df["full_text"].str.len()  # Длина текста в символах
df["word_count"] = df["full_text"].str.split().str.len()  # Число слов
df["is_moscow_spb"] = df["area_name"].isin(["Москва", "Санкт-Петербург"]).astype(int)  # Признак: Москва или СПб

cat_features = ["schedule", "employment", "search_query"]  # Категориальные признаки
for col in cat_features:  # Перебор категориальных столбцов
    df[col] = df[col].fillna("Не указано")  # Заполнить пропуски

num_features = ["employer_trusted", "has_salary", "has_test", "text_len", "is_moscow_spb"]  # Числовые признаки

print("\nБаланс классов целевой переменной (0 - Junior/Junior+, 1 - Middle+/Senior):")  # Заголовок
print(df["target_senior_level"].value_counts(normalize=True).round(4))  # Доли классов

fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))  # Фигура с тремя графиками в ряд

# 1. Первый график: распределение классов
sns.countplot(data=df, x="target_senior_level", ax=axes[0], palette="Set2")  # Столбцы по числу вакансий каждого класса
axes[0].set_title("Распределение целевого класса (hh.ru)")  # Заголовок
axes[0].set_xlabel("Уровень (0: до 3 лет, 1: от 3 лет)")  # Подпись оси X
axes[0].set_ylabel("Количество вакансий")  # Подпись оси Y

# 2. Второй график: распределение длины текста
df_plot = df.copy()  # Копия для графика
df_plot["Уровень специалиста"] = df_plot["target_senior_level"].map({  # Текстовые названия классов
    0: "Junior / Base (до 3 лет)",  # Класс 0
    1: "Middle+ / Senior (от 3 лет)"  # Класс 1
})  # Конец map
sns.histplot(  # Гистограмма
    data=df_plot, x="text_len", hue="Уровень специалиста",  # Длина текста, цвет по уровню
    bins=30, kde=True, ax=axes[1]  # 30 интервалов, линия плотности, второй график
)  # Конец histplot
axes[1].set_title("Распределение длины описания вакансии")  # Заголовок
axes[1].set_xlabel("Длина текста (символов)")  # Подпись оси X
axes[1].set_ylabel("Количество вакансий")  # Подпись оси Y

# 3. Третий график: коррелограмма на русском языке
rus_names = {  # Русские названия признаков
    "employer_trusted": "Проверенный работодатель",  # Перевод признака
    "has_salary": "Указана зарплата",  # Перевод признака
    "has_test": "Есть тестовое задание",  # Перевод признака
    "text_len": "Длина описания",  # Перевод признака
    "is_moscow_spb": "Москва / СПб",  # Перевод признака
    "target_senior_level": "Уровень Senior+"  # Перевод целевой переменной
}  # Конец словаря
corr_df = df[num_features + ["target_senior_level"]].rename(columns=rus_names)  # Числовые столбцы с русскими именами
corr = corr_df.corr()  # Матрица корреляций

sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=axes[2])  # Тепловая карта с числами
axes[2].set_title("Коррелограмма числовых признаков")  # Заголовок
axes[2].tick_params(axis="x", rotation=35)  # Наклон подписей оси X

plt.tight_layout()  # Автоматические отступы
plt.show()  # Показать графики

tfidf_unsup = TfidfVectorizer(max_features=1000)  # TF-IDF на 1000 лучших слов
X_unsup = tfidf_unsup.fit_transform(df["full_text"])  # Обучение и преобразование текстов

svd = TruncatedSVD(n_components=2, random_state=42)  # SVD до 2 компонент
X_svd = svd.fit_transform(X_unsup)  # Сжатие в 2D

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)  # K-средних на 3 кластера
df["cluster"] = kmeans.fit_predict(X_svd)  # Номер кластера для каждой вакансии

iso = IsolationForest(contamination=0.05, random_state=42)  # Изолирующий лес, ожидается 5% аномалий
anomalies = iso.fit_predict(df[num_features])  # Метки: -1 аномалия, 1 норма
print(f"\nНайдено аномальных объявлений (Isolation Forest): {(anomalies == -1).sum()}")  # Число аномалий

plt.figure(figsize=(7, 5))  # Новая фигура
plt.scatter(X_svd[:, 0], X_svd[:, 1], c=df["cluster"], cmap="viridis", alpha=0.6, s=20)  # Точечный график, цвет по кластеру
plt.title("Кластеризация вакансий hh.ru в пространстве TruncatedSVD")  # Заголовок
plt.xlabel("Главная компонента 1")  # Подпись оси X
plt.ylabel("Главная компонента 2")  # Подпись оси Y
plt.colorbar(label="Номер кластера")  # Цветовая шкала
plt.show()  # Показать график

X = df[["full_text"] + cat_features + num_features]  # Матрица признаков
y = df["target_senior_level"]  # Целевая переменная

X_train, X_test, y_train, y_test = train_test_split(  # Разбиение на обучающую и тестовую выборки
    X, y, test_size=0.2, random_state=42, stratify=y  # 20% на тест, фиксированное зерно, сохранение долей классов
)  # Конец split

preprocessor = ColumnTransformer(  # Общий препроцессор
    transformers=[  # Список преобразований
        ("text", TfidfVectorizer(max_features=3000, ngram_range=(1, 2)), "full_text"),  # TF-IDF по словам и биграммам
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),  # One-hot кодирование категорий
        ("num", StandardScaler(with_mean=False), num_features)  # Масштабирование чисел без центрирования (для разреженных данных)
    ]  # Конец списка
)  # Конец ColumnTransformer

X_train_vec = preprocessor.fit_transform(X_train)  # Обучить препроцессор и преобразовать train
X_test_vec = preprocessor.transform(X_test)  # Преобразовать test по обученным правилам
print(f"\nРазмерность матрицы признаков после преобразования: {X_train_vec.shape}")  # Размер матрицы

models = {  # Словарь моделей
    # 7 базовых алгоритмов
    "1. Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),  # Логистическая регрессия с балансом классов
    "2. Complement Naive Bayes": ComplementNB(),  # Наивный Байес
    "3. KNN (k=7)": KNeighborsClassifier(n_neighbors=7),  # 7 ближайших соседей
    "4. Decision Tree": DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=42),  # Дерево глубиной до 12
    "5. Linear SVC": LinearSVC(class_weight="balanced", random_state=42),  # Линейный SVM
    "6. SGD Classifier": SGDClassifier(loss="log_loss", class_weight="balanced", random_state=42),  # Логистическая регрессия через SGD
    "7. MLP Neural Network": MLPClassifier(hidden_layer_sizes=(64,), max_iter=40, random_state=42),  # Нейросеть с 64 нейронами, 40 эпох

    # 4 ансамблевых метода
    "8. [Ensemble] Random Forest": RandomForestClassifier(  # Случайный лес
        n_estimators=150, class_weight="balanced", n_jobs=-1, random_state=42  # 150 деревьев, баланс классов, все ядра
    ),  # Конец леса
    "9. [Ensemble] AdaBoost": AdaBoostClassifier(n_estimators=60, random_state=42),  # AdaBoost на 60 оценщиков
    "10. [Ensemble] Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),  # Градиентный бустинг, 100 деревьев
    "11. [Ensemble] Stacking": StackingClassifier(  # Стекинг моделей
        estimators=[  # Базовые модели
            ("lr", LogisticRegression(max_iter=1000, class_weight="balanced")),  # Логистическая регрессия
            ("rf", RandomForestClassifier(n_estimators=80, class_weight="balanced", random_state=42)),  # Лес из 80 деревьев
            ("nb", ComplementNB())  # Наивный Байес
        ],  # Конец базовых моделей
        final_estimator=LogisticRegression(),  # Мета-модель
        cv=3,  # 3 фолда для обучения мета-модели
        n_jobs=-1  # Все ядра процессора
    )  # Конец стекинга
}  # Конец словаря

results = []  # Список результатов
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)  # 5-fold с перемешиванием и сохранением долей классов

for name, model in models.items():  # Перебор моделей
    t0 = time.perf_counter()  # Старт таймера
    model.fit(X_train_vec, y_train)  # Обучение модели
    train_time = time.perf_counter() - t0  # Время обучения

    y_pred = model.predict(X_test_vec)  # Предсказание классов
    if hasattr(model, "predict_proba"):  # Если есть вероятности
        y_prob = model.predict_proba(X_test_vec)[:, 1]  # Вероятность класса 1
    else:  # Иначе
        y_prob = model.decision_function(X_test_vec)  # Оценка расстояния до границы

    cv_f1 = cross_val_score(model, X_train_vec, y_train, cv=skf, scoring="f1", n_jobs=-1).mean()  # Средний F1 по 5 фолдам

    results.append({  # Запись результатов модели
        "Алгоритм": name,  # Название модели
        "CV F1 (5-fold)": round(cv_f1, 4),  # F1 на кросс-валидации
        "Test Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),  # Точность на тесте
        "Test Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),  # Полнота на тесте
        "Test F1": round(f1_score(y_test, y_pred, zero_division=0), 4),  # F1 на тесте
        "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),  # ROC-AUC на тесте
        "Время (сек.)": round(train_time, 4)  # Время обучения
    })  # Конец записи

results_df = pd.DataFrame(results)  # Таблица результатов
print("\n=== СРАВНИТЕЛЬНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ (ДАННЫЕ HH.RU) ===")  # Заголовок
print(results_df.to_string(index=False))  # Вывод таблицы без индекса

param_dist = {  # Сетка гиперпараметров
    "n_estimators": list((100, 200, 300)),  # Число деревьев
    "max_depth": [15, 30, None],  # Максимальная глубина
    "min_samples_split": [2, 5, 10]  # Минимум объектов для разбиения узла
}  # Конец сетки

rf_opt = RandomizedSearchCV(  # Случайный поиск гиперпараметров
    RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1),  # Базовый случайный лес
    param_distributions=param_dist,  # Пространство поиска
    n_iter=5,  # 5 случайных комбинаций
    scoring="f1",  # Метрика F1
    cv=3,  # 3 фолда
    random_state=42  # Воспроизводимость
)  # Конец поиска

t0 = time.perf_counter()  # Старт таймера
rf_opt.fit(X_train_vec, y_train)  # Запуск подбора
search_time = time.perf_counter() - t0  # Время подбора

y_pred_opt = rf_opt.best_estimator_.predict(X_test_vec)  # Предсказания лучшей модели
print(f"\nОптимальные гиперпараметры Random Forest: {rf_opt.best_params_}")  # Лучшие параметры
print(f"F1 после оптимизации на чистом тесте: {f1_score(y_test, y_pred_opt):.4f} (время подбора: {search_time:.2f} с)")  # F1 и время

rus_models = {  # Русские названия моделей
    "1. Logistic Regression": "1. Логистическая регрессия",  # Перевод
    "2. Complement Naive Bayes": "2. Наивный Байес",  # Перевод
    "3. KNN (k=7)": "3. Метод k-ближайших соседей",  # Перевод
    "4. Decision Tree": "4. Решающее дерево",  # Перевод
    "5. Linear SVC": "5. Метод опорных векторов",  # Перевод
    "6. SGD Classifier": "6. Стохастический градиентный спуск",  # Перевод
    "7. MLP Neural Network": "7. Многослойный перцептрон (MLP)",  # Перевод
    "8. [Ensemble] Random Forest": "8. [Ансамбль] Случайный лес",  # Перевод
    "9. [Ensemble] AdaBoost": "9. [Ансамбль] AdaBoost",  # Перевод
    "10. [Ensemble] Gradient Boosting": "10. [Ансамбль] Градиентный бустинг",  # Перевод
    "11. [Ensemble] Stacking": "11. [Ансамбль] Стекинг"  # Перевод
}  # Конец словаря

results_plot = results_df.copy()  # Копия таблицы для графика
results_plot["Алгоритм"] = results_plot["Алгоритм"].replace(rus_models)  # Замена названий на русские

fig, axes = plt.subplots(1, 2, figsize=(17, 6))  # Фигура с двумя графиками

# 1. Сравнение моделей по F1-мере
sns.barplot(data=results_plot, y="Алгоритм", x="Test F1", ax=axes[0], palette="viridis")  # Горизонтальные столбцы F1
axes[0].set_title("Сравнение моделей по метрике F1-score (данные hh.ru)")  # Заголовок
axes[0].set_xlabel("F1-мера на тестовой выборке")  # Подпись оси X
axes[0].set_ylabel("Алгоритм классификации")  # Подпись оси Y

# 2. Матрица ошибок на русском языке
cm = confusion_matrix(y_test, y_pred_opt)  # Матрица ошибок
disp = ConfusionMatrixDisplay(  # Объект отрисовки
    cm,  # Данные матрицы
    display_labels=["Начальный\n(до 3 лет)", "Опытный\n(от 3 лет)"]  # Подписи классов
)  # Конец ConfusionMatrixDisplay
disp.plot(ax=axes[1], cmap="Blues")  # Рисуем на втором графике в синей палитре
axes[1].set_title("Матрица ошибок оптимизированного ансамбля")  # Заголовок
axes[1].set_xlabel("Предсказанный класс")  # Подпись оси X
axes[1].set_ylabel("Истинный класс")  # Подпись оси Y
axes[1].grid(False)  # Убрать сетку

plt.tight_layout()  # Автоматические отступы
plt.subplots_adjust(left=0.22)  # Место слева под длинные названия
plt.show()  # Показать графики