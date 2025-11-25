# -*- coding: utf-8 -*-
"""
Created on Tue Oct 28 12:55:54 2025

@author: Aspirant2
"""

import numpy as np
from pyproj import Transformer
import sys
import time
from pymavlink import mavutil



def wait_heartbeat(master, timeout=10):
    msg = master.wait_heartbeat(timeout=timeout)
    if msg is None:
        raise TimeoutError("Not HEARTBEAT from FC.")
    print(f"[OK] HEARTBEAT from system {master.target_system} component {master.target_component}")

def request_mission_list(master, target_system, target_component):
    master.mav.mission_request_list_send(target_system, target_component)
    msg = master.recv_match(type='MISSION_COUNT', blocking=True, timeout=TIMEOUT_S)
    if msg is None:
        raise TimeoutError("Didnt get MISSION_COUNT ")
    count = int(msg.count)
    print(f"[INFO] Mission with {count} ítems.")
    return count

def request_one_item(master, target_system, target_component, seq):
    """
    Try requesting MISSION_ITEM_INT (preferred).
    if the FC responds with a normal MISSION_ITEM, it's handled the same way.
    """

    master.mav.mission_request_int_send(target_system, target_component, seq)    #  request INT
    msg = master.recv_match(type=['MISSION_ITEM_INT', 'MISSION_ITEM'], blocking=True, timeout=TIMEOUT_S) # ITEM_INT como ITEM
    if msg is None:
        
        master.mav.mission_request_send(target_system, target_component, seq)# again sending request "no INT"
        msg = master.recv_match(type=['MISSION_ITEM_INT', 'MISSION_ITEM'], blocking=True, timeout=TIMEOUT_S)
        if msg is None:
            raise TimeoutError(f"didnt get MISSION_ITEM(_INT) para seq={seq}.")
    return msg

def download_mission(master):
    wait_heartbeat(master)

    # use system and component from the last heartbeat
    target_system = master.target_system or 1
    target_component = master.target_component or mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1

    # ask for the item counting
    count = None
    for attempt in range(1, MAX_RETRIES+1):
        try:
            count = request_mission_list(master, target_system, target_component)
            break
        except TimeoutError as e:
            print(f"[WARN] {e} (intento {attempt}/{MAX_RETRIES})")
    if count is None:
        raise RuntimeError("Fail with item counting")

    items = []
    for seq in range(count):
        for attempt in range(1, MAX_RETRIES+1):
            try:
                msg = request_one_item(master, target_system, target_component, seq)
                items.append(msg)
                print(f"[OK] Ítem {seq} downloaded ({msg.get_type()}).")
                break
            except TimeoutError as e:
                print(f"[WARN] {e} (try {attempt}/{MAX_RETRIES})")
                if attempt == MAX_RETRIES:
                    raise

    # send ACK received mission (algunos FC lo esperan)
    try:
        master.mav.mission_ack_send(target_system, target_component, mavutil.mavlink.MAV_MISSION_ACCEPTED)
    except Exception:
        pass

    return items

def to_qgc_wpl_110(items):
    """
     list MISSION_ITEM(_INT) to formato QGC WPL 110.
  
    """
    lines = []
    for i, msg in enumerate(items):
        t = msg.get_type()
        if t == 'MISSION_ITEM_INT':
            frame = int(msg.frame)
            command = int(msg.command)
            current = int(msg.current)
            autocontinue = int(msg.autocontinue)
            p1, p2, p3, p4 = float(msg.param1), float(msg.param2), float(msg.param3), float(msg.param4)
            x = float(msg.x) / 1e7  # lat
            y = float(msg.y) / 1e7  # lon
            z = float(msg.z)        # alt
        elif t == 'MISSION_ITEM':
            frame = int(msg.frame)
            command = int(msg.command)
            current = int(msg.current)
            autocontinue = int(msg.autocontinue)
            p1, p2, p3, p4 = float(msg.param1), float(msg.param2), float(msg.param3), float(msg.param4)
            x = float(msg.x)  # lat
            y = float(msg.y)  # lon
            z = float(msg.z)  # alt
        else:
            raise ValueError(f"waiting message type: {t}")

        # Para Mission Planner/QGC: 
                # index WAYPOINT  frame    command    p1        p2        p3        p4        x(LAT)    y(LON)    z(ALT)   autocontinue
        line = f"{i}\t{current}\t{frame}\t{command}\t{p1:.7f}\t{p2:.7f}\t{p3:.7f}\t{p4:.7f}\t{x:.10f}\t{y:.10f}\t{z:.3f}\t{autocontinue}"
        lines.append(line)
    return "\n".join(lines)

def save_to_file(text, filename):
    with open(filename, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"[OK] file saved on: {filename}")

def connect_and_download():
    print(f"[INFO] Connecting to {PORT} @ {BAUD} …")
    master = mavutil.mavlink_connection(PORT, baud=BAUD)

    # fija el modo lectura no bloqueante si deseas usar select/poll??
    # master.wait_heartbeat() sincro and  target_system/component
    try:
        items = download_mission(master)
        qgc_text = to_qgc_wpl_110(items)
        save_to_file(qgc_text, OUTPUT_FILE)

        # También mostramos un resumen por consola
        print("\n--- Mission resume ---")
        for i, msg in enumerate(items):
            cmd = int(msg.command)
            frame = int(msg.frame)
            if msg.get_type() == 'MISSION_ITEM_INT':
                lat = float(msg.x) / 1e7
                lon = float(msg.y) / 1e7
                alt = float(msg.z)
            else:
                lat = float(msg.x)
                lon = float(msg.y)
                alt = float(msg.z)
            print(f"{i:02d}: CMD={cmd} FRAME={frame} LAT={lat:.7f} LON={lon:.7f} ALT={alt:.2f}")
        print("\nHecho.")
    except Exception as e:
        print(f"[ERROR] {e}")
        sys.exit(1)
    finally:
        try:
            master.close()
        except Exception:
            pass

def geodetic_to_ecef(lat, lon, alt=0.0):
    """Convierte lat, lon, alt (grados, grados, m) a ECEF (X, Y, Z) en metros."""
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:4978", always_xy=True)
    x, y, z = transformer.transform(lon, lat, alt)
    return np.array([x, y, z])

def ecef_to_enu(x, y, z, x0, y0, z0, lat0, lon0):
    """
    Convierte un punto ECEF (x,y,z) a ENU relativo a un origen (x0,y0,z0)
    cuya posición geodésica es (lat0, lon0).
    """
    # Vector desde el origen al punto
    dx = x - x0
    dy = y - y0
    dz = z - z0

    lat0_rad = np.radians(lat0)
    lon0_rad = np.radians(lon0)

    sin_lat = np.sin(lat0_rad)
    cos_lat = np.cos(lat0_rad)
    sin_lon = np.sin(lon0_rad)
    cos_lon = np.cos(lon0_rad)

    # Matriz de rotación ECEF -> ENU (CORRECTA)
    east  = -sin_lon * dx + cos_lon * dy
    north = -sin_lat * cos_lon * dx - sin_lat * sin_lon * dy + cos_lat * dz
    up    =  cos_lat * cos_lon * dx + cos_lat * sin_lon * dy + sin_lat * dz

    return east, north, up

def latlon_to_enu(lat, lon, lat0, lon0, alt=0.0, alt0=0.0):
    """
    Convierte (lat, lon, alt) a coordenadas ENU (East, North, Up) en metros,
    relativas a (lat0, lon0, alt0).
    """
    # ECEF del punto objetivo
    ecef = geodetic_to_ecef(lat, lon, alt)
    # ECEF del origen
    ecef0 = geodetic_to_ecef(lat0, lon0, alt0)

    east, north, up = ecef_to_enu(
        ecef[0], ecef[1], ecef[2],
        ecef0[0], ecef0[1], ecef0[2],
        lat0, lon0
    )
    return east, north  # o (east, north, up)

def create_tragectory():
    # Cargar la misión descargada
    Tragectory = np.loadtxt('downloaded_mission.txt')
    
    # Usar el tercer waypoint (índice 2) como origen
    lat0 = Tragectory[2][8]
    lon0 = Tragectory[2][9]
    print(f"Origen (WP 2): lat0 = {lat0}, lon0 = {lon0}")
    
    # Lista para almacenar los puntos NED
    ned_points = []
    
    # Convertir waypoints desde el índice 2 en adelante (incluyendo el origen)
    waypoint = 2
    while waypoint < len(Tragectory):
        lat = Tragectory[waypoint][8]
        lon = Tragectory[waypoint][9]
        
        # Conversión a ENU
        east, north = latlon_to_enu(lat, lon, lat0, lon0)
        
        # Convertir a NED: X = North, Y = East
        X_NED = north
        Y_NED = east
        
        print(f"WP {waypoint}: lat={lat:.7f}, lon={lon:.7f} → N={X_NED:.2f} m, E={Y_NED:.2f} m")
        
        # Guardar en lista
        ned_points.append([X_NED, Y_NED])
        
        waypoint += 1
    
    # Guardar en archivo 'tragectory.txt' (dos columnas: X_NED Y_NED)
    np.savetxt('tragectory.txt', ned_points, fmt='%.6f', delimiter=' ')
    
    print("\n✅ Archivo 'tragectory.txt' guardado con coordenadas NED (North, East) en metros.")

#%%transformar las coordenadas a NED
PORT = "COM13"
BAUD = 115200
OUTPUT_FILE = "downloaded_mission.txt"
TIMEOUT_S = 5.0
MAX_RETRIES = 3

connect_and_download()
create_tragectory()
