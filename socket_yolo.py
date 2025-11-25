import os.path
import socket
import time
import cv2
import io
import threading
import queue
import struct
import multiprocessing as mp

from config import HOST, PORT, IMAGE_SCALE

class Socket:
    def __init__(self):
        # Задаем адрес и порт сервера
        self.host = HOST
        self.port = PORT
        # self.connection = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.flag_is_wait = mp.Value('i', 0)

        # Очереди, куда помещаются изображения и результаты 
        self.image_queue = mp.Queue(maxsize=2)
        self.coords_queue = mp.Queue(maxsize=2)

        self.process = mp.Process(target=self.run)
        self.stop_event = mp.Event()

        self.scale_percent = IMAGE_SCALE

        self._server_path = "../server/data/" # путь к папке сервера


    def start(self):
        self.process.start()

    def stop(self):
        self.stop_event.set()
        self.process.join()

    def send_image(self, filename, image, connection):
        '''
        self.connection.send((10).to_bytes(4, byteorder='big'))
        self.connection.send(b"SEND_IMAGE")
 
        # Кодируем изображение в PNG или JPEG
        encode_param = [int(cv2.IMWRITE_PNG_COMPRESSION), 3]  # можно сменить на JPEG
        result, imgencode = cv2.imencode('.png', image, encode_param) 
        data = imgencode.tobytes()
        # Отправляем длину байт (8 байт, big-endian)
        self.connection.sendall(len(data).to_bytes(8, byteorder='big'))

        # Отправляем сами байты
        self.connection.sendall(data)
        '''
        resized_shape = (int(image.shape[1] * self.scale_percent), int(image.shape[0] * self.scale_percent))
        resized_image = cv2.resize(image, resized_shape, interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(self._server_path, filename), resized_image)
        connection.sendall(filename.encode())
    
    def receive_result(self, connection):
        '''
        input = self.connection.recv(8)
        coord = []
        coord.append(int.from_bytes(input[0:4], byteorder='big'))
        coord.append(int.from_bytes(input[4:8], byteorder='big'))
        self.coords_queue.put(coord)
        return coord
        '''
        result_bytes = connection.recv(8)  # получаем ответ
        print(result_bytes)
        result = struct.unpack('ff', result_bytes)
        self.coords_queue.put(result)

    def run(self):
        while not self.stop_event.is_set():
            if not self.image_queue.empty():
                try:
                    filename, image = self.image_queue.get_nowait()
                except mp.queues.Empty:
                    continue
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.connect((self.host, self.port))
                    self.send_image(filename, image, s)
                    self.receive_result(s)
                    with self.flag_is_wait.get_lock():
                        self.flag_is_wait.value = 0
