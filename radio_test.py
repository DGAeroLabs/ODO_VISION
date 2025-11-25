"""
Основа - версия, летавшая 20.08 (ЧБ камера на нейронке и одометрии).
Доработка логгирования - в отдельной директории logs, очистка старых логов перед запуском
Работа нейронной сети только в радиусе заданных точек
"""

import cv2
import threading
import numpy as np
from pathlib import Path
import time
from pymavlink import mavutil
import signal
import atexit

from pid import VelocityController 
from kalman import KalmanFilter2D 
from socket_yolo import Socket
import config
import utils

# __________________________________________________________ библиотеки подключения с cuav
from ff import read_altitud_ahrs2
from ff import global_position_estimate
from ff import get_relative_altitude
from ff import set_attitude
from visual_odometry import get_movement_command, visual_odometry, transform_image_nas, transform_image_nas_cuda
# ______________________________________________






                
def mavlink_reader():
    """Единый поток для чтения всех MAVLink сообщений"""
    global pok, H_radar, H_baro
    while not stop_event.is_set():
        try:
            # Неблокирующее чтение
            msg = connection.recv_match(blocking=False, timeout=0.1)
            if msg:
                msg_type = msg.get_type()
                
                if msg_type == 'ATTITUDE':
                    with lock_pok:
                        pok = [msg.pitch, -msg.roll, msg.yaw]
                        
                elif msg_type == 'RANGEFINDER':
                    with lock_H_radar:
                        H_radar = msg.distance
                        
                elif msg_type == 'AHRS2':
                    with lock_H_baro:
                        H_baro = msg.altitude
                        
        except Exception as e:
            print(f"Mavlink reader error: {e}")
            time.sleep(0.01)

def get_frame(queue):
  # Get frame from queue
  frame = queue.get()
  # Convert frame to OpenCV format and return
  return frame.getCvFrame()


def getMonoCamera(pipeline, isLeft):
    mono = pipeline.createMonoCamera()
    mono.setResolution(dai.MonoCameraProperties.SensorResolution.THE_720_P)
    mono.setFps(120)
    mono.initialControl.setManualExposure(250, 800)
    if isLeft:
        mono.setBoardSocket(dai.CameraBoardSocket.LEFT)
    else:
        mono.setBoardSocket(dai.CameraBoardSocket.RIGHT)
    return mono


def get_kadr():
    global waypoints

    iter = 0
    while True:
        with lock_pok:
            current_pok = pok.copy()
        with lock_H_radar:
            current_H_radar = H_radar
        with lock_H_baro:
            current_H_baro = H_baro
        pitch, roll, yaw = current_pok
        print(f"CUAV: pitch: {np.degrees(pitch)} roll {np.degrees(roll)} yaw: {yaw} H_baro: {current_H_baro} H_radar: {current_H_radar}")
    
        utils.data_giro.append([iter, pitch, roll, yaw, current_H_baro, current_H_radar])
        iter += 1
        if iter % 100 == 0:
            utils.write_logs(utils.trajectory, utils.data_giro, utils.logs, utils.socket_logs)
        time.sleep(0.1)
  
    stop_event.set()
    connection_to_yolo.stop_event.set()


def start_odometry():
    global connection, running
    connection = mavutil.mavlink_connection('COM5', baud=57600)
    # ________________________________________________________________________связь с cuav
    #connection = mavutil.mavlink_connection('/dev/ttyACM0', baud=57600)
    connection.wait_heartbeat()
    time.sleep(0.5)
    
    
    connection.mav.command_long_send(
	    connection.target_system,
	    connection.target_component,
	    mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
	    0,
	    mavutil.mavlink.MAVLINK_MSG_ID_RANGEFINDER,
	    250000*2,  # intervalo en microsegundos (250 ms)
	    0, 0, 0, 0, 0
    )
    
    print(f"Conectado al sistema {connection.target_system}")
    print(f"Heartbeat recibido (Sistema: {connection.target_system}, Componente: {connection.target_component})")
    # ________________________________________________________________________

    # ________________________________________________________________________начальные координаты
    ekf_origin_lat = 53.1504235  # Grados decimales
    ekf_origin_lon = 50.7210342  # Grados decimales
    ekf_origin_alt = 120.0  # Altitud en metros (WGS84)
    # ________________________________________________________________________

    # ________________________________________________________________________настройки частоты отправки данных об attitude
    connection.mav.request_data_stream_send(
        connection.target_system,
        connection.target_component,
        mavutil.mavlink.MAV_DATA_STREAM_EXTRA1,  # Contiene ATTITUDE
        60,  # Frecuencia deseada en Hz
        1  # Iniciar stream
    )
    # _________________________________________________________________________
    time.sleep(0.5)
    # ________________________________________________________________________установка координат начала полета
    print(f"Configurando origen EKF: Lat={ekf_origin_lat}, Lon={ekf_origin_lon}, Alt={ekf_origin_alt}")
    connection.mav.set_gps_global_origin_send(
        connection.target_system,
        # connection.target_component,
        int(ekf_origin_lat * 1e7),  # Latitud en grados*1e7
        int(ekf_origin_lon * 1e7),  # Longitud en grados*1e7
        int(ekf_origin_alt * 1000)  # Altitud en mm
    )
    # _________________________________________________________________________

  

    frames_directory = Path('./logs/data/')
    frames_directory.mkdir(exist_ok=True)

    thread1 = threading.Thread(target=get_kadr)
    thread2 = threading.Thread(target=mavlink_reader)

    
    thread1.start()
    thread2.start()

    # Ждём завершения потоков
    thread1.join()
    thread2.join()


if __name__ == "__main__":
    pok = [0.0, 0.0, 0.0]
    lock_pok = threading.Lock()
    
    H_radar = 0.0
    lock_H_radar = threading.Lock()
    
    H_baro = 0.0
    lock_H_baro = threading.Lock()
    stop_event = threading.Event()
    for sig in [signal.SIGTERM, signal.SIGINT]:
        signal.signal(sig, utils.signal_handler)
    atexit.register(utils.exit_handler)
    start_odometry()
