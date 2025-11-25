import time
import numpy as np
from typing import List, Tuple

class PID:
    """
    Класс ПИД-регулятора для регулирования скорости по одной оси

            Args:
            kp: Пропорциональный коэффициент
            ki: Интегральный коэффициент
            kd: Дифференциальный коэффициент
            max_output: Ограничение результата ПИД-регулятора
    """

    def __init__(self, kp: float, ki: float, kd: float, max_output: float) -> None:
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_output = max_output

        self.previous_e = 0.0
        self.integral = 0.0

        self.k_x = -1
        self.k_y = 1
        

    def update_x_logs(self, current_v: float, target_v: float, dt: float) -> List[float]:
        """
        Получение результата ПИД-регулятора на основе новых значений

        Args:
            current_v: Текущая скорость
            target_v: Целевая скорость
            dt: Разность во времени межд2у вызовом функции 
        """

        #error = current_v - target_v
        error = - 1.2 * (target_v - current_v) 
        #u0 = self.k_x * target_v
        u0 = -0.3 * current_v
        p = self.kp * error

        self.integral += error * dt
        self.integral = np.clip(self.integral, -10, 10)
        i = self.ki * self.integral

        #self.previous_e = 0
        d = self.kd * (error - self.previous_e) / dt if dt > 0 else 0
        output = p + i + d + u0
        output = np.clip(output, -self.max_output, self.max_output)

        self.previous_e = error
        return [output, p, i, d]
    
    def update_y_logs(self, current_v: float, target_v: float, dt: float) -> List[float]:
        """
        Получение результата ПИД-регулятора на основе новых значений

        Args:
            current_v: Текущая скорость
            target_v: Целевая скорость
            dt: Разность во времени межд2у вызовом функции 
        """

        #error = current_v - target_v
        error = - 1.2 * (target_v - current_v)
        #u0 = self.k_y * target_v
        u0 = -0.3 * current_v
        p = self.kp * error

        self.integral += error * dt
        self.integral = np.clip(self.integral, -10, 10)
        i = self.ki * self.integral

        #self.previous_e = 1
        d = self.kd * (error - self.previous_e) / dt if dt > 0 else 0

        output = -(p + i + d + u0)
        output = np.clip(output, -self.max_output, self.max_output)

        self.previous_e = error
        return [output, p, i, d]
    
     
class VelocityController:
    """
    Класса контроля скорости дрона по двум осям путем вычисления управляющих углов для удержания целевой скорости

    Args:
        kp: Пропорциональный коэффициент
        ki: Интегральный коэффициент
        kd: Дифференциальный коэффициент
        max_angle: Ограничение управляющих углов
    """

    def __init__(self, kp: float, ki: float, kd: float, max_angle: float) -> None:
        self.pid_x = PID(kp, ki, kd, max_angle)
        self.pid_y = PID(kp, ki, kd, max_angle)

    def update(self, current_v, target_v, dt) -> Tuple[List[float], List[float]]:
        """
        Функция вычисления новых управляющих углов на основе новых данных

        Args:
            current_v: Текущая скорость по осям X и Y
            target_v: Целевая скорость по осям X и Y
            dt: Разность во времени между вызовом функции  
        """

        # roll_angle = self.pid_y.update_y(current_v[1], target_v[1], dt)
        # pitch_angle = self.pid_x.update_x(current_v[0], target_v[0], dt)

        roll_list = self.pid_y.update_y_logs(current_v[1], target_v[1], dt)
        pitch_list = self.pid_x.update_x_logs(current_v[0], target_v[0], dt)

        return pitch_list, roll_list
