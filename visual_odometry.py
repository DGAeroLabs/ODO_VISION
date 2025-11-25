import math
import numpy as np
import cv2
from pid import VelocityController
from config import *
import utils

def get_movement_command(
        current_position,
        current_velocity,
        elapsed_time,
        pid: VelocityController,
        waypoints
):
    global current_target_index

    if utils.current_target_index >= len(waypoints):
        return 0.0, 0.0

    pos = np.array(current_position)
    vel = np.array(current_velocity)

    while utils.current_target_index < len(waypoints):
        target = np.array(waypoints[utils.current_target_index])
        dist = np.linalg.norm(pos - target) 
        if dist <= YOLO_START_RADIUS:
            utils.is_near_point = 1
        else:
            utils.is_near_point = 0
        if dist >= POINT_RADIUS:
            break
        utils.current_target_index += 1

    if utils.current_target_index >= len(waypoints):
        return 0.0, 0.0

    # ������� ����� � ������� ����������
    target_point = np.array(waypoints[utils.current_target_index])
    if utils.current_target_index == 0:
        start_point = pos  # ���� ��� ������ �����, �������, ��� �������� � �������� ���������
    else:
        start_point = np.array(waypoints[utils.current_target_index - 1])

    trajectory_dir = target_point - start_point
    trajectory_len = np.linalg.norm(trajectory_dir)

    if trajectory_len < 1e-6:
        trajectory_dir = np.array([1.0, 0.0])
    else:
        trajectory_dir /= trajectory_len

    # �������� ������� ������� �� ����������
    # vec_to_pos = pos - start_point
    # longitudinal_dist = np.dot(vec_to_pos, trajectory_dir)
    # projected_pos = start_point + longitudinal_dist * trajectory_dir

    # # ������� ������
    # lateral_vector = pos - projected_pos
    # lateral_error = np.dot(lateral_vector, np.array([-trajectory_dir[1], trajectory_dir[0]]))  # �������

    # # ����������: ����� ����� � ������� � �������
    # speed_scale = min(1.0, np.linalg.norm(target_point - pos) / SLOW_RADIUS)
    # forward_speed = TARGET_SPEED * speed_scale
    # lateral_speed = -PID_COEF_POPEREK * lateral_error  # ���������� � �����

    # # �������� �������� ��������
    # desired_velocity = (
    #     trajectory_dir * forward_speed +
    #     np.array([-trajectory_dir[1], trajectory_dir[0]]) * lateral_speed
    # )

    target = np.array(waypoints[utils.current_target_index])
    direction = target - pos
    dist = np.linalg.norm(direction)

    if dist < 1e-6:
        return 0.0, 0.0

    direction /= dist
    speed_scale = min(1.0, dist / SLOW_RADIUS) # 
    target_speed = TARGET_SPEED * speed_scale
    desired_velocity = [
        direction[0] * target_speed,
        direction[1] * target_speed
    ]


    pitch_list, roll_list = pid.update(
        current_v=vel,
        target_v=desired_velocity,
        dt=elapsed_time
    )

    pitch_cmd = pitch_list[0]
    pitch_pid_log = pitch_list[1:]

    roll_cmd = roll_list[0]
    roll_pid_log = roll_list[1:]

    return round(pitch_cmd, 3), round(roll_cmd, 3), desired_velocity, pitch_pid_log, roll_pid_log

# def get_movement_command(
#         current_position,
#         current_velocity,
#         elapsed_time,
#         pid,
#         waypoints
# ):
#     global current_target_index

#     if utils.current_target_index >= len(waypoints):
#         return 0.0, 0.0

#     pos = np.array(current_position)
#     vel = np.array(current_velocity)

#     while utils.current_target_index < len(waypoints):
#         target = np.array(waypoints[utils.current_target_index])
#         dist = np.linalg.norm(pos - target) 
#         if dist <= YOLO_START_RADIUS:
#             utils.is_near_point = 1
#         else:
#             utils.is_near_point = 0
#         if dist >= POINT_RADIUS:
#             break
#         utils.current_target_index += 1

#     if utils.current_target_index >= len(waypoints):
#         return 0.0, 0.0

#     # ������� ����� � ������� ����������
#     target_point = np.array(waypoints[utils.current_target_index])
#     if utils.current_target_index == 0:
#         start_point = pos  # ���� ��� ������ �����, �������, ��� �������� � �������� ���������
#     else:
#         start_point = np.array(waypoints[utils.current_target_index - 1])

#     trajectory_dir = target_point - start_point
#     trajectory_len = np.linalg.norm(trajectory_dir)

#     if trajectory_len < 1e-6:
#         trajectory_dir = np.array([1.0, 0.0])
#     else:
#         trajectory_dir /= trajectory_len

#     # �������� ������� ������� �� ����������
#     vec_to_pos = pos - start_point
#     longitudinal_dist = np.dot(vec_to_pos, trajectory_dir)
#     projected_pos = start_point + longitudinal_dist * trajectory_dir

#     # ������� ������
#     lateral_vector = pos - projected_pos
#     lateral_error = np.dot(lateral_vector, np.array([-trajectory_dir[1], trajectory_dir[0]]))  # �������

#     # # ����������: ����� ����� � ������� � �������
#     # speed_scale = min(1.0, np.linalg.norm(target_point - pos) / SLOW_RADIUS)
#     # forward_speed = TARGET_SPEED * speed_scale
#     # lateral_speed = -PID_COEF_POPEREK * lateral_error  # ���������� � �����

#     # # �������� �������� ��������
#     # desired_velocity = (
#     #     trajectory_dir * forward_speed +
#     #     np.array([-trajectory_dir[1], trajectory_dir[0]]) * lateral_speed
#     # )
#     #target = np.array(waypoints[current_target_index])
#     direction = target_point - pos
#     dist = np.linalg.norm(direction)

#     speed_scale = min(1.0, dist / SLOW_RADIUS) # 
#     target_speed = TARGET_SPEED * speed_scale # 3

#     desired_velocity = [
#         direction[0] * target_speed,
#         direction[1] * target_speed
#     ]

#     pitch_cmd, roll_cmd = pid.update(
#         current_v=vel,
#         target_v=desired_velocity,
#         dt=elapsed_time
#     )

#     return round(pitch_cmd, 3), round(roll_cmd, 3), desired_velocity

def visual_odometry(kp, desc, prev_kp, prev_desc, bf, center):
    dx, dy = 0, 0
    if prev_desc is not None and desc is not None:
        matches = bf.knnMatch(prev_desc, desc, k=2)
        good = []
        for m, n in matches:
            if m.distance < 0.7 * n.distance:
                good.append(m)

        if len(good) > GOOD_FEATURE:
            src_pts = np.float32([prev_kp[m.queryIdx].pt for m in good])
            dst_pts = np.float32([kp[m.trainIdx].pt for m in good])

            # Вычисляем смещения для каждой пары точек
            displacements = dst_pts - src_pts

            # Вычисляем веса в зависимости от расстояния от центра (чем дальше, тем меньше вес)
            distances = np.linalg.norm(src_pts - center, axis=1)
            max_dist = np.max(distances) + 1e-6
            weights = 1.0 - (distances / max_dist)

            # Взвешиваем смещения
            weighted_disp = displacements * weights[:, np.newaxis]

            # Средневзвешенное смещение
            mean_disp = weighted_disp.sum(axis=0) / (weights.sum() + 1e-6)

            dx, dy = mean_disp * SCALE_FACTOR  

            dx_drone=dy
            dy_drone=dx                                   

    return dy, -dx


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


def transform_image(img, roll, pitch, yaw=0, fov=90):
    h, w = img.shape[:2]
    
    # Focal length en pixeles (estimado)
    f = 0.5 * w / np.tan(np.radians(fov / 2))

    # Compensación por roll y pitch (como desplazamiento en pixeles)
    dx = np.tan(pitch) * f
    dy = np.tan(roll) * f

    # Centro de la imagen
    cx, cy = w / 2, h / 2

    # Matriz de traslación por pitch y roll
    M_translation = np.float32([[1, 0, dx],
                                 [0, 1, dy]])

    img_shifted = cv2.warpAffine(img, M_translation, (w, h),
                                 flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=0)

    # Compensación por yaw (rotación alrededor del centro)
    angle_deg = np.degrees(yaw)
    M_rotation = cv2.getRotationMatrix2D((cx, cy), -angle_deg, 1.0)

    img_corrected = cv2.warpAffine(img_shifted, M_rotation, (w, h),
                                   flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT,
                                   borderValue=0)

    return img_corrected


# def transform_image_nas(img, roll, pitch, yaw, fov=90):
#     h, w = img.shape[:2]
#     f = 0.5 * w / np.tan(np.radians(fov / 2))
#     K = np.array([[f, 0, w / 2],
#                   [0, f, h / 2],
#                   [0, 0, 1]])

#     R = rotation_matrix(roll, pitch, yaw)

#     H = K @ R @ np.linalg.inv(K)
#     H /= H[2, 2]
#     H = H.astype(np.float32)

#     warped = cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
#                                  borderValue=(0, 0, 0))
#     return warped

 
def transform_image_nas(img, roll, pitch, yaw, fov=90):
    # если отправляются углы в функцию, раскомментить:
    # roll = np.radians(roll)
    # pitch = np.radians(pitch)
    # yaw = np.radians(yaw)

    h, w = img.shape[:2]

    base_size = max(w, h)
    out_size = int(base_size * 1.1)

    canvas = np.zeros((out_size, out_size, img.shape[2]), dtype=img.dtype) if img.ndim == 3 else np.zeros((out_size, out_size), dtype=img.dtype)

    x_offset = (out_size - w) // 2
    y_offset = (out_size - h) // 2

    canvas[y_offset:y_offset+h, x_offset:x_offset+w] = img

    f = 0.5 * out_size / np.tan(np.radians(fov / 2))
    K = np.array([[f, 0, out_size / 2],
                  [0, f, out_size / 2],
                  [0, 0, 1]])

    R = rotation_matrix(roll, pitch, yaw)

    H = K @ R @ np.linalg.inv(K)
    H /= H[2, 2]
    H = H.astype(np.float32)

    warped = cv2.warpPerspective(canvas, H, (out_size, out_size),
                                 flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(0, 0, 0))
    return warped



def rotate_y_axis(x, y, n_degrees):
    theta = math.radians(n_degrees)
    x_new = x * math.cos(theta) - y * math.sin(theta)
    y_new = x * math.sin(theta) + y * math.cos(theta)
    return round(x_new, 5), round(y_new, 5)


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
    
    canvas = np.zeros((out_size, out_size), dtype=img.dtype)
    y_offset = (out_size - h) // 2
    x_offset = (out_size - w) // 2
    canvas[y_offset:y_offset+h, x_offset:x_offset+w] = img

    gpu_img = cv2.cuda_GpuMat()
    gpu_img.upload(canvas)

    gpu_result = cv2.cuda.warpPerspective(gpu_img, H, (out_size, out_size),
                                        flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_CONSTANT)

    return gpu_result.download()
    
    
   

def crop_colored_rect_with_black(image):
    _, mask = cv2.threshold(image, 1, 255, cv2.THRESH_BINARY)

    
    ys, xs = np.where(mask > 0)

    if len(xs) == 0 or len(ys) == 0:
        return None  
    
    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()

    cropped = image[y1:y2+1, x1:x2+1]
    return cropped




def crop_and_fit_standard(image, target_height=1000, target_width=1000):
    """
    Если фигура меньше — добавляет черные поля, если больше — обрезает.
    """
    cropped = crop_colored_rect_with_black(image)
    if cropped is None:
        # если фигуры нет, возвращаем полностью черное изображение
        if image.ndim == 3:
            return np.zeros((target_height, target_width, image.shape[2]), dtype=image.dtype)
        else:
            return np.zeros((target_height, target_width), dtype=image.dtype)

    h, w = cropped.shape[:2]

    if image.ndim == 3:
        canvas = np.zeros((target_height, target_width, image.shape[2]), dtype=image.dtype)
    else:
        canvas = np.zeros((target_height, target_width), dtype=image.dtype)

    start_y = (target_height - h) // 2
    start_x = (target_width - w) // 2
    end_y = start_y + h
    end_x = start_x + w

 
    src_y1 = 0
    src_x1 = 0
    src_y2 = h
    src_x2 = w

    if start_y < 0:
        src_y1 = -start_y
        start_y = 0
    if start_x < 0:
        src_x1 = -start_x
        start_x = 0
    if end_y > target_height:
        src_y2 = h - (end_y - target_height)
        end_y = target_height
    if end_x > target_width:
        src_x2 = w - (end_x - target_width)
        end_x = target_width

    canvas[start_y:end_y, start_x:end_x] = cropped[src_y1:src_y2, src_x1:src_x2]

    return canvas
