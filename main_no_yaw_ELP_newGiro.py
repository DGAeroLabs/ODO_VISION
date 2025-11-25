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
import depthai as dai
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
from visual_odometry import get_movement_command, visual_odometry, transform_image_nas
# ______________________________________________


# def configure_cam(cam_pipeline: dai.Pipeline):
#     cam_left = cam_pipeline.create(dai.node.MonoCamera)
#     #cam_left = cam_pipeline.create(dai.node.ColorCamera)
#     cam_left.setBoardSocket(dai.CameraBoardSocket.CAM_B)
#     cam_left.setResolution(dai.MonoCameraProperties.SensorResolution.THE_720_P)  # o 400_P para menor resolución
#     cam_left.setFps(30)

#     xout_left = cam_pipeline.create(dai.node.XLinkOut)
#     xout_left.setStreamName("left")
#     cam_left.out.link(xout_left.input)


def get_pok():
    global pok
    while not stop_event.is_set():
        msg = connection.recv_match(type='ATTITUDE', blocking=True, timeout=3.0)
        if msg:
            imu_time = time.time()
            row = [

                msg.time_boot_ms,
                msg.roll,
                msg.pitch,
                msg.yaw,
                msg.rollspeed,
                msg.pitchspeed,
                msg.yawspeed
            ]
            with lock:
                pok = [msg.pitch, -msg.roll, msg.yaw]

def configure_cam(usb_camera_index: int = 0) -> cv2.VideoCapture:
    """
    Открывает камеру по индексу usb_camera_index и проверяет ошибки.
    Возвращает объект cv2.VideoCapture, если всё ок.
    """
    cap = cv2.VideoCapture(usb_camera_index, cv2.CAP_V4L2) 
    #cap = cv2.VideoCapture(usb_camera_index, cv2.CAP_MSMF)
    
    if not cap.isOpened():
        raise RuntimeError(
            f"[-] Не удалось открыть камеру с индексом {usb_camera_index}"
        )

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M','J','P','G'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 90)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    ret, frame = cap.read()
    if not ret or frame is None:
        cap.release()
        raise RuntimeError(
            f"[-] Камера {usb_camera_index} открыта, но кадры не получены"
        )

    time.sleep(2)
    print("[+] Камера успешно открыта")
    print("FOURCC:", cap.get(cv2.CAP_PROP_FOURCC))
    print("WIDTH :", cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    print("HEIGHT:", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print("FPS   :", cap.get(cv2.CAP_PROP_FPS))
    print("[+] Начинается процесс 'прогрева' камеры")

    frames = 0
    total_frames = 20

    while frames < total_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frames += 1
        print(f"\rПрогрев камеры: кадр {frames}/{total_frames}", end="")
    print("\nКамера прогрета!")
    return cap

def read_frame(cap: cv2.VideoCapture) -> np.ndarray:
    """
    Захватывает кадр с камеры и возвращает исходное изображение для алгоритма
    в ЧБ и в измененной размерности.
    Проверяет, что камера открыта.
    """
    if cap is None or not cap.isOpened():
        raise RuntimeError("[-] Объект камеры недоступен или не открыт")

    ret, source_frame = cap.read()
    if not ret or source_frame is None:
        raise RuntimeError("[-] Не удалось получить кадр с камеры")
    
    return source_frame

def simple_crop(warped, target_width=1280, target_height=720):
    h, w = warped.shape[:2]
    
    # Центральные координаты
    center_x, center_y = w // 2, h // 2
    
    # Вычисляем ROI
    x1 = center_x - target_width // 2
    y1 = center_y - target_height // 2
    x2 = x1 + target_width
    y2 = y1 + target_height
    
    return warped[y1:y2, x1:x2]

def rotation_matrix(roll, pitch, yaw):
    # r = np.radians(roll)
    # p = np.radians(pitch)
    # y = np.radians(yaw)

    r = roll
    p = pitch
    y = yaw

    Rx = np.array([[1, 0, 0],
                   [0, np.cos(r), -np.sin(r)],
                   [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)],
                   [0, 1, 0],
                   [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0],
                   [np.sin(y), np.cos(y), 0],
                   [0, 0, 1]])

    return Rz @ Ry @ Rx

def compute_homography(roll, pitch, yaw, img_size, fov=90):
    
    h, w = img_size
    base_size = max(w, h)
    out_size = int(base_size * 1.1)

    f = 0.5 * out_size / np.tan(np.radians(fov / 2))
    K = np.array([[f, 0, out_size / 2],
                  [0, f, out_size / 2],
                  [0, 0, 1]])
    
    R = rotation_matrix(roll, pitch, yaw)
    H = K @ R @ np.linalg.inv(K)
    H /= H[2, 2]
    H = H.astype(np.float32)
    
    return H, out_size

def transform_image_nas_cuda(img, roll, pitch, yaw, fov=90):

    h, w = img.shape[:2]
    H, out_size = compute_homography(roll, pitch, yaw, (h, w), fov)
    
    canvas = np.zeros((out_size, out_size, 3), dtype=img.dtype)
    y_offset = (out_size - h) // 2
    x_offset = (out_size - w) // 2
    canvas[y_offset:y_offset+h, x_offset:x_offset+w] = img

    gpu_img = cv2.cuda_GpuMat()
    gpu_img.upload(canvas)

    gpu_result = cv2.cuda.warpPerspective(gpu_img, H, (out_size, out_size),
                                        flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_CONSTANT)

    return gpu_result.download()


def get_kadr():
    global waypoints

    orb = cv2.ORB_create(nfeatures=1000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    prev_kp, prev_desc = None, None
    numbb = 0
    start_time = time.time()

    cam_pipeline = dai.Pipeline()

    

    #configure_cam(cam_pipeline)

    filter = KalmanFilter2D()
    offsets = []

    
    
    cap = configure_cam(0)

    prev_time = time.time()
    while utils.current_target_index < len(waypoints):
            frame = None
            # while q_left.has():
            #     latest_packet = q_left.get()
            # frame = latest_packet.getCvFrame()
            frame = read_frame(cap)
            h, w = frame.shape[:2]
            center_hw = np.array([w / 2, h / 2])
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            with lock:
                current_pok = pok.copy()

            pitch, roll, yaw = current_pok[0], current_pok[1], current_pok[2]
            #print(f"CUAV: pitch: {np.degrees(pitch)} roll {np.degrees(roll)} yaw: {yaw}")
            try:
                if numbb % 100 == 0:
                    utils.write_logs(utils.trajectory, utils.data_giro, utils.logs, utils.socket_logs)

                


                if config.SEND_TO_SERVER and (numbb % config.IMAGE_SEND_FREQ == 0) and (utils.is_near_point == 1) and (connection_to_yolo.flag_is_wait.value == 0) and utils.current_target_index % 4 == 0:
                    connection_to_yolo.image_queue.put([f"{numbb}.jpg", frame])
                    connection_to_yolo.flag_is_wait.value = 1
                    utils.socket_logs.append(f"{numbb} Image sended")

                #frame = transform_image_nas(frame, pitch, roll, 0)
                frame = transform_image_nas_cuda(frame,  pitch, roll, 0)
                frame = simple_crop(
                            warped=frame,
                            target_width=1280,
                            target_height=720)
                
                if numbb % 10 == 0:
                    cv2.imwrite(f'./logs/data/{numbb}.jpg', frame)
                    utils.data_giro.append([numbb, current_pok[0], current_pok[1], current_pok[2]])
                
                gray = frame
                mask = cv2.inRange(gray, 1, 255)

                kp, desc = orb.detectAndCompute(gray, mask)
                kp_num = len(kp) if kp is not None else 0

                # if numbb % 10 == 0:
                #     img_w_kp = cv2.drawKeypoints(
                #         frame, kp, None,
                #         color=(0, 255, 0),
                #         flags=cv2.DrawMatchesFlags_DRAW_RICH_KEYPOINTS)

                #     cv2.imwrite(f"./logs/keyp/kp_{numbb}.jpg", img_w_kp)


            except Exception as e:
                print('bad_ch1')
                utils.logs.append([numbb, "bad_ch1", e, type(e)])

            try:
                dx, dy = visual_odometry(kp, desc, prev_kp, prev_desc, bf, center_hw)
                filtered_offset = filter.update([dx, dy])

                if config.SEND_TO_SERVER and connection_to_yolo.flag_is_wait.value:
                    offsets.append(filtered_offset)
                    utils.socket_logs.append(f"{numbb} Offset saved: {filtered_offset}")

                new_x = utils.trajectory[-1][0] + filtered_offset[0]
                new_y = utils.trajectory[-1][1] + filtered_offset[1]

                if config.SEND_TO_SERVER and not connection_to_yolo.coords_queue.empty():
                    connection_to_yolo.flag_is_wait.value = 0
                    coord = connection_to_yolo.coords_queue.get()
                    utils.socket_logs.append(f"{numbb} coordinates received: {coord[0]} {coord[1]}")
                    coord = list(coord)
                    if coord[0] != -1 and coord[1] != -1:
                        coord[0] -= 768
                        coord[0] /= 9.6

                        coord[1] -= 768
                        coord[1] /= 17

                        coord[0] *= -1

                        utils.socket_logs.append(f"{numbb} correcting coordinates")
                        for i in range(len(offsets)):
                            coord[0] = coord[0] + offsets[i][0]
                            coord[1] = coord[1] + offsets[i][1]
                        new_x = waypoints[utils.current_target_index][0] + coord[1]
                        new_y = waypoints[utils.current_target_index][1] + coord[0]
                        #utils.current_target_index += 1
                    offsets.clear()
                    utils.socket_logs.append(f"{numbb} corrected coordinates: {coord[0]} {coord[1]}")
                
                current_time = time.time()
                elapsed_time = current_time - prev_time
                fps = 1 / elapsed_time
                prev_time = current_time

                # end_time = time.time()
                # elapsed_time = end_time - start_time
                # start_time = end_time
                # fps = 1 / elapsed_time

                print(numbb, "\n\nODOMETRY", "\t\t\t", utils.current_target_index, waypoints[utils.current_target_index])
                print(f"x: {new_x}, y: {new_y} || fps: {fps:.0f}")

                comand_for_vp_nz, comand_for_l_r, target_v, pitch_pid_log, roll_pid_log = get_movement_command((new_x, new_y), (filtered_offset[0] / elapsed_time, filtered_offset[1] / elapsed_time), elapsed_time, pid, waypoints)

                pitch_p, pitch_i, pitch_d = pitch_pid_log
                roll_p, roll_i, roll_d = roll_pid_log

                print(f"pitch: {comand_for_vp_nz}, roll: {comand_for_l_r}")
                print(f"is near point: {utils.is_near_point}\n")

                set_attitude(connection, pitch_angle=float(comand_for_vp_nz), roll_angle=float(comand_for_l_r), thrust=0.50, duration=0.0,
                             yaw_angle=320)

                utils.trajectory.append((new_x, new_y, time.time() - start_time, 0, 0, numbb,
                                utils.current_target_index, filtered_offset[0], filtered_offset[1]))

                utils.logs.append([numbb, utils.current_target_index,
                                   elapsed_time, new_x, new_y,
                                   filtered_offset[0], filtered_offset[1],
                                   target_v[0], target_v[1],
                                   filtered_offset[0] / elapsed_time,
                                   filtered_offset[1] / elapsed_time,
                                   comand_for_vp_nz, comand_for_l_r, kp_num,
                                   pitch_p, pitch_i, pitch_d,
                                   roll_p, roll_i, roll_d])

                prev_kp, prev_desc = kp, desc

            except Exception as e:
                print('bad_ch2')
                utils.logs.append([numbb, "bad_ch2", e, type(e)])

            numbb += 1

    stop_event.set()
    connection_to_yolo.stop_event.set()


def start_odometry():
    global connection, running

    # ________________________________________________________________________связь с cuav
    connection = mavutil.mavlink_connection('/dev/ttyACM0', baud=57600)
    connection.wait_heartbeat()
    time.sleep(0.5)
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

    while True:
        h_my = read_altitud_ahrs2(connection)
        print('HEIGHT/t/t', h_my, '/n/n')  # функция для считывания высоты
        # collect_imu_data(connection)
        # global_position_estimate(connection, 0, 0, 0, 0, 0, 0)
        if h_my > - config.START_HEIGHT:
            break
    # ________________________________________________________________________

    frames_directory = Path('./logs/data/')
    frames_directory.mkdir(exist_ok=True)

    thread1 = threading.Thread(target=get_kadr)
    thread2 = threading.Thread(target=get_pok)

    thread1.start()
    thread2.start()
    connection_to_yolo.start()

    # Ждём завершения потоков
    thread1.join()
    thread2.join()
    connection_to_yolo.stop()


if __name__ == "__main__":
    waypoints = []
    with open('tragectory.txt', 'r') as f:
        for line in f:
            line_mass = line.split()
            waypoints.append((float(line_mass[0]), float(line_mass[1])))

    print(waypoints)
    utils.current_target_index = 1

    pok = [0.0, 0.0, 0.0]
    lock = threading.Lock()
    finished = False

    pid = VelocityController(kp=config.P_COEFFICIENT, ki=config.I_COEFFICIENT, kd=config.D_COEFFICIENT, max_angle=config.MAX_ANGLE)
    
    connection_to_yolo = Socket()

    stop_event = threading.Event()

    for sig in [signal.SIGTERM, signal.SIGINT, signal.SIGHUP]:
        signal.signal(sig, utils.signal_handler)

    atexit.register(utils.exit_handler)

    utils.clear_logs()

    start_odometry()
