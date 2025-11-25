import time
import numpy as np
from pymavlink import mavutil
import math

# Coordenadas de origen EKF (punto de referencia)
ekf_origin_lat = 53.213352  # Grados decimales
ekf_origin_lon = 50.175768 # Grados decimales
ekf_origin_alt = 123.0       # Altitud en metros (WGS84)

# Posición relativa del dron (sistema NED)

# Orientación del dron (radianes)
drone_roll = 0
drone_pitch = 0
drone_yaw = 0  # 90 grados en radianes

def collect_imu_data(connection):
    """Recolecta datos del IMU y los guarda en CSV."""
    msg = connection.recv_match(type='ATTITUDE', blocking=True, timeout=3.0)
    if msg:
        print('hay msg')
                            
        print(f"[ Roll={msg.roll:.3f}, Pitch={msg.pitch:.3f}")
        return(msg)

def local_position_estimate(connection, drone_x, drone_y, drone_z, roll = 0, pitch = 0, yaw = 0):
    """
    Envía un mensaje VISION_POSITION_ESTIMATE a través de una conexión MAVLink.

    Args:
        connection: Objeto de conexión MAVLink.
        drone_x (float): Coordenada X global en NED (Norte) en metros.
        drone_y (float): Coordenada Y global en NED (Este) en metros.
        drone_z (float): Coordenada Z global en NED (Down) en metros. ¡Positivo = abajo!
        roll (float): Ángulo de alabeo (roll) en radianes.
        pitch (float): Ángulo de cabeceo (pitch) en radianes.
        yaw (float): Ángulo de guiñada (yaw) en radianes.
    """
    import time
    import numpy as np

    covariance = [float('nan')] + [0.0] * 20
    timestamp_us = int(time.time() * 1e6)

    connection.mav.vision_position_estimate_send(
        timestamp_us,
        drone_x,
        drone_y,
        drone_z,
        roll,
        pitch,
        yaw,
        covariance,
        0
    )
    print(f"[VISION_POS] N={drone_x:.2f}, E={drone_y:.2f}, D={drone_z:.2f} | Yaw={yaw:.2f} rad")


def vision_speed_estimate(connection, vx_ned, vy_ned, vz_ned):
    """
    Envía velocidad estimada desde visión en marco NED.
    
    Args:
        connection: Conexión MAVLink.
        vx_ned, vy_ned, vz_ned: Velocidades en m/s (Norte, Este, Down).
    """
    import time
    import numpy as np

    covariance = [float('nan')] + [0.0] * 8  # 9 elementos, primer NaN
    timestamp_us = int(time.time() * 1e6)

    connection.mav.vision_speed_estimate_send(
        timestamp_us,
        vx_ned,
        vy_ned,
        vz_ned,
        covariance,
        0
    )
    print(f"[VISION_VEL] Vn={vx_ned:.2f}, Ve={vy_ned:.2f}, Vd={vz_ned:.2f} m/s")
    
def definir_origen(connection):
      #    3. Enviar origen EKF (requerido para referencia)
    print(f"Configurando origen EKF: Lat={ekf_origin_lat}, Lon={ekf_origin_lon}, Alt={ekf_origin_alt}")
    connection.mav.set_gps_global_origin_send(
        connection.target_system,
        connection.target_component,
        int(ekf_origin_lat * 1e7),   # Latitud en grados*1e7
        int(ekf_origin_lon * 1e7),   # Longitud en grados*1e7
        int(ekf_origin_alt * 1000)  # Altitud en mm
        )
    
    # 4. Configurar matriz de covarianza (6x6 en formato triangular superior)
    
    
def global_position_estimate(connection,drone_x,drone_y,drone_z,roll=0, pitch=0, yaw=0):
        

        covariance = np.zeros(21)  # 21 elementos para matriz 6x6 triangular
        # 5. Enviar GLOBAL_VISION_POSITION_ESTIMATE periódicamente
        print("Iniciando envío de GLOBAL_VISION_POSITION_ESTIMATE...")
        # Obtener timestamp en microsegundos
        timestamp_us = int(time.time() * 1e6)
        #msg=collect_imu_data(connection)        
        # Construir y enviar mensaje
        connection.mav.global_vision_position_estimate_send(
            timestamp_us,          # Timestamp (us)
            drone_x,               # X: Norte (m)
            drone_y,               # Y: Este (m)
            drone_z,               # Z: Up (m)
            roll,            # Roll (rad)
            pitch,           # Pitch (rad)
            0,             # Yaw (rad)
            covariance,            # Matriz de covarianza
            0                      # Reset counter
        )
    
            
        print(f"Posición enviada: N={drone_x:.2f}m, E={drone_y:.2f}m, Alt={-drone_z:.2f}m")
        print(f"Orientación: Roll={roll:.2f}rad, Pitch={pitch:.2f}rad, Yaw={yaw:.2f}rad")

def read_altitud_ahrs2(connection,timeout=1.0):
    """       
    Returns:
        tuple: (altitud_en_metros, timestamp) o (None, None) si hay error
    """
    try:
        inicio = time.time()
                  
        msg = connection.recv_match(type='AHRS2', blocking=True) # Buscar específicamente mensaje AHRS2 sin bloquear
            
        if msg is not None:
            return (msg.altitude)
                   
        return (None)
    
    except Exception as e:
        print(f"Error al leer AHRS2(altitude): {str(e)}")
        return (None, None)    


def get_relative_altitude(connection):
    """
    Obtiene la altitud relativa desde el mensaje GLOBAL_POSITION_INT.
    """
    msg = connection.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=3)
    if msg:
        return msg.relative_alt / 1000.0  # Convertir mm a metros
    return 0


def send_attitude_target(connection, roll_angle=0.0, pitch_angle=0.0,
                         yaw_angle=None, yaw_rate=0.0, use_yaw_rate=False,
                         thrust=0.5):
    """
    Envía un comando de actitud al dron.
    """
    if yaw_angle is None:
        yaw_angle = 0.0

    # Calcular time_boot_ms de forma segura
    if not hasattr(connection, 'start_time'):
        connection.start_time = time.time()
    time_boot_ms = int((time.time() - connection.start_time) * 1000)
    print("envio senal")
    connection.mav.set_attitude_target_send(
        time_boot_ms,
        connection.target_system,
        connection.target_component,
        0b00000111,  # 0b00000011
        to_quaternion(roll_angle, pitch_angle, yaw_angle),
        0, 0, math.radians(yaw_rate), thrust
    )


def set_attitude(connection, roll_angle=0.0, pitch_angle=0.0,
                 yaw_angle=0, yaw_rate=0.0, use_yaw_rate=0,
                 thrust=0.5, duration=0):
    """
	Устанавливает положение дрона на определенное время
    """
    send_attitude_target(connection, roll_angle, pitch_angle,
                         yaw_angle, yaw_rate, use_yaw_rate,
                         thrust)
    # start = time.time()
    # while (time.time() - start) < duration:
    send_attitude_target(connection, roll_angle, pitch_angle,
                         yaw_angle, yaw_rate, use_yaw_rate,
                         thrust)
    # time.sleep(0.1)
    # Resetear actitud al finalizar
    # send_attitude_target(connection, 0, 0, 0, 0, True, thrust)


def to_quaternion(roll=0.0, pitch=0.0, yaw=0.0):
    """
   	Преобразовать углы Эйлера из градусов в кватернионы
    """
    t0 = math.cos(math.radians(yaw * 0.5))
    t1 = math.sin(math.radians(yaw * 0.5))
    t2 = math.cos(math.radians(roll * 0.5))
    t3 = math.sin(math.radians(roll * 0.5))
    t4 = math.cos(math.radians(pitch * 0.5))
    t5 = math.sin(math.radians(pitch * 0.5))

    w = t0 * t2 * t4 + t1 * t3 * t5
    x = t0 * t3 * t4 - t1 * t2 * t5
    y = t0 * t2 * t5 + t1 * t3 * t4
    z = t1 * t2 * t4 - t0 * t3 * t5

    return [w, x, y, z]


def main():
    global connection
 
    # drone_x=0               # X: Norte (m)
    # drone_y=0               # Y: Este (m)
    # drone_z=0  

    vuelo1 = np.loadtxt('VUELO1.txt')
    connection = mavutil.mavlink_connection('COM13', baud=57600)
    connection.wait_heartbeat()
    print(f"Conectado al sistema {connection.target_system}")
    print(f"Heartbeat recibido (Sistema: {connection.target_system}, Componente: {connection.target_component})")
    
    # connection.mav.request_data_stream_send(
    #    connection.target_system,
    #    connection.target_component,
    #    mavutil.mavlink.MAV_DATA_STREAM_EXTRA1,  # Contiene ATTITUDE
    #    60,  # Frecuencia deseada en Hz
    #    1    # Iniciar stream
    # )

    print(f"Configurando origen EKF: Lat={ekf_origin_lat}, Lon={ekf_origin_lon}, Alt={ekf_origin_alt}")
    connection.mav.set_gps_global_origin_send(
        connection.target_system,
        #connection.target_component,
        int(ekf_origin_lat * 1e7),   # Latitud en grados*1e7
        int(ekf_origin_lon * 1e7),   # Longitud en grados*1e7
        int(ekf_origin_alt * 1000)  # Altitud en mm
        )

    time.sleep(10)
    # #collect_imu_data(connection)
    # while True:
    #     global_position_estimate(connection,drone_x,drone_y,drone_z)
    #     drone_x=drone_x+1
    #     if drone_x>30: drone_y=drone_y+1
    #     drone_x=drone_x+1
    #     time.sleep(0.2)
    x=0
    y=0
        
    while True:
        drone_x = vuelo1[x][0]
        drone_y = vuelo1[y][1]
        drone_z = 0
        local_position_estimate(connection,drone_x,drone_y,drone_z)
        x = x+1
        y = y+1
        hz = np.random.uniform(0.1, 0.4)
        time.sleep(hz)


if __name__ == "__main__":
    main()





   
