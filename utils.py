import cv2
import config
import os
import numpy as np
from pathlib import Path

current_target_index = 1
is_near_point = 0

trajectory = [(0, 0, 0)]
logs = [("№", "target_index", "elapsed_time", "x", "y", "dx", "dy",
"target_vx", "target_vy", "vx", "vy", "pitch", "roll", "amount_keypoint",
"pitch_p", "pitch_i", "pitch_d", "roll_p", "roll_i", "roll_d")]
data_giro = [(('№', 'pitch_cuav', 'roll_cuav', 'yaw_cuav', 'H_baro', 'H_radar'))]
socket_logs = []


def draw_traj(trajectory):
    traj_img = np.zeros((config.WINDOW_SIZE, config.WINDOW_SIZE, 3), dtype=np.uint8)

    # Рисуем оси координат
    cv2.line(traj_img, (0, config.WINDOW_SIZE // 2), (config.WINDOW_SIZE, config.WINDOW_SIZE // 2), (100, 100, 100), 1)
    cv2.line(traj_img, (config.WINDOW_SIZE // 2, 0), (config.WINDOW_SIZE // 2, config.WINDOW_SIZE), (100, 100, 100), 1)

    # Рисуем траекторию
    for i in range(1, len(trajectory)):
        color = (0, 255, 0) if i > len(trajectory) - 10 else (0, 0, 255)
        cv2.line(traj_img,
                 (int(trajectory[i - 1][0]) + config.WINDOW_SIZE // 2, int(trajectory[i - 1][1]) + config.WINDOW_SIZE // 2),
                 (int(trajectory[i][0]) + config.WINDOW_SIZE // 2, int(trajectory[i][1]) + config.WINDOW_SIZE // 2),
                 color, 3)

    # Отображение
    cv2.imwrite('./logs/Trajectory.png', traj_img)


def write_logs(trajectory, data_giro, logs, socket_logs):
    with open('./logs/trag_full.txt', 'a') as file_t1:
        for i in trajectory[-20:]:
            file_t1.write(f'{i}\n')

        with open('./logs/data_giro.txt', 'a') as file_t2:
            for i in data_giro:
                file_t2.write(f'{i}\n')
            data_giro.clear()

        with open('./logs/all_logs.txt', 'a') as file_t3:
            for i in logs:
                file_t3.write(f'{i}\n')
            logs.clear()

        with open('./logs/socket_logs.txt', 'a') as file_t4:
            for i in socket_logs:
                file_t4.write(f"{i}\n")
            socket_logs.clear()


def clear_data_dir(folder):
    for filename in os.listdir(folder):
        file_path = os.path.join(folder, filename)
        try:
            os.unlink(file_path)
        except Exception as e:
            print(f'Failed to delete {file_path}. Reason: {e}')


def clear_logs():
    Path("./logs/data_giro.txt").unlink(missing_ok = True)
    Path("./logs/trag_full.txt").unlink(missing_ok = True)
    Path("./logs/all_logs.txt").unlink(missing_ok = True)
    Path("./logs/socket_logs.txt").unlink(missing_ok = True)
    if os.path.exists('../yolo_server/data'):
        clear_data_dir('../yolo_server/data')
    if os.path.exists('./logs/data'):
        clear_data_dir('./logs/data')
    if os.path.exists('./logs/trans'):
        clear_data_dir('./logs/trans')
    if os.path.exists('./logs/keyp'):
        clear_data_dir('./logs/keyp')


def signal_handler(sig):
    draw_traj(trajectory)
    write_logs(trajectory, data_giro, logs, socket_logs)
    print("\t\tALL DONE\t\t")

def exit_handler():
    draw_traj(trajectory)
    write_logs(trajectory, data_giro, logs, socket_logs)
    print("\t\tALL DONE\t\t")
