# -*- coding: utf-8 -*-
"""
Created on Wed Nov  5 15:20:23 2025

@author: Aspirant2
"""
import time
from pymavlink import mavutil

def leer_rangefinder(master):
    """
    Lee la distancia del rango finder usando el mensaje RANGEFINDER.
    """
    msg = master.recv_match(type='RANGEFINDER', blocking=False)
    if msg:
        distance = msg.distance  # Este ya viene en metros
        return distance
    return None

# Configurar conexión MAVLink
master = mavutil.mavlink_connection('/dev/ttyACM0')

# Esperar a que la conexión esté lista
master.wait_heartbeat()
print("Heartbeat recibido del dron.")

# Solicitar el mensaje RANGEFINDER cada 250 ms (4 Hz)
master.mav.command_long_send(
    master.target_system,
    master.target_component,
    mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
    0,
    mavutil.mavlink.MAVLINK_MSG_ID_RANGEFINDER,
    250000*2,  # intervalo en microsegundos (250 ms)
    0, 0, 0, 0, 0
 )

try:
    print('Iniciando lectura del rango finder...')
    while True:
        distance = leer_rangefinder(master)
        if distance is not None:
            print(f"Distancia: {distance:.2f} m")
        else:
            print("No rango finder data")

        # Frecuencia de 4 Hz = 0.25 segundos por lectura
        time.sleep(0.25*2)
except KeyboardInterrupt:
    print("\nFinalizando...")
finally:
    master.close()