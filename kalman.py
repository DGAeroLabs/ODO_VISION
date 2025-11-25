import numpy as np               # Библиотека для численных вычислений (матрицы, массивы и т.д.)
#import pandas as pd              # Библиотека для работы с CSV-файлами и таблицами
#import matplotlib.pyplot as plt  # Библиотека для построения графиков

# Класс реализации фильтра Калмана в 2D (позиции X, Y)
class KalmanFilter2D:
    def __init__(self):
        # Начальное состояние (позиция x, y)
        self.state = np.array([0.0, 0.0])

        # Ковариационная матрица состояния: представляет неопределенность
        self.P = np.eye(2) * 1000

        # Матрица перехода состояния (динамическая модель)
        self.A = np.eye(2)

        # Матрица наблюдения (связь между состоянием и измерением)
        self.H = np.eye(2)

        # Шум процесса (неопределенность модели)
        self.Q = np.eye(2) * 0.01

        # Шум измерения (неопределенность датчиков)
        self.R = np.eye(2) * 1.0

    # Функция обновления фильтра новыми измерениями (x, y)
    def update(self, measurement):
        z = np.array(measurement)  # Преобразуем измерения в вектор numpy

        # Прогноз состояния и ковариации
        state_pred = self.A @ self.state
        P_pred = self.A @ self.P @ self.A.T + self.Q

        # Отклонение между измерением и прогнозом
        y_tilde = z - self.H @ state_pred

        # Ковариация новизны (инновации)
        S = self.H @ P_pred @ self.H.T + self.R

        # Усиление Калмана (баланс между прогнозом и измерением)
        K = P_pred @ self.H.T @ np.linalg.inv(S)

        # Обновление состояния и ковариации
        self.state = state_pred + K @ y_tilde
        self.P = (np.eye(2) - K @ self.H) @ P_pred

        return self.state.copy()  # Возвращает копию текущей оценки состояния

'''
# ------------------ ОБРАБОТКА CSV ------------------

# Чтение CSV-файла без заголовка, пропускаем первую строку (она содержит имена столбцов)
df = pd.read_csv("/media/dan/TT2/drones/odometria/filter/prueba_filter.csv", header=None, skiprows=1)

# Функция для очистки значений от скобок и кавычек
def clean(val):
    return float(str(val).replace("[", "").replace("]", "").replace("'", "").strip())

# Извлекаем и очищаем столбцы 4 (x) и 5 (y) -> в pandas это индексы 4 и 5
x_data = df[4].apply(clean).values
y_data = df[5].apply(clean).values

# Создаем экземпляр фильтра Калмана
kf = KalmanFilter2D()

# Списки для хранения отфильтрованных оценок
x_filtered = []
y_filtered = []

# Обрабатываем каждую точку (x, y) как если бы данные поступали в реальном времени
for x, y in zip(x_data, y_data):
    est = kf.update([x, y])      # Обновляем фильтр новым измерением
    x_filtered.append(est[0])    # Сохраняем оценку x
    y_filtered.append(est[1])    # Сохраняем оценку y

# ------------------ ПОСТРОЕНИЕ ГРАФИКА ------------------

# Создаем график
plt.figure()
plt.plot(x_data, y_data, label="Одометрия (x, y)", alpha=0.5)              # Линия с исходными данными
plt.plot(x_filtered, y_filtered, label="Калман (фильтрованный)", linewidth=2)  # Линия с фильтрованными данными
plt.title("Фильтр Калмана в Реальном Времени")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.grid()
plt.axis("equal")  # Одинаковый масштаб по осям
plt.show()
'''