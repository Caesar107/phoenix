"""Timestamp-aligned read-only ROS2 observations; no hardware SDK or command publishers."""
from collections import deque
import json
import os
from pathlib import Path
import threading
import time

import numpy as np

try:
    from contract import CONTRACT, IMAGE_KEYS, JOINT_NAMES, reorder_joints, resize_rgb
except ImportError:
    from joint26.contract import CONTRACT, IMAGE_KEYS, JOINT_NAMES, reorder_joints, resize_rgb


def image_rgb(message):
    channels = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4, 'mono8': 1}
    encoding = message.encoding.lower()
    if encoding not in channels:
        raise ValueError('Unsupported image encoding: '+encoding)
    height, width, count = int(message.height), int(message.width), channels[encoding]
    step = int(message.step)
    if height <= 0 or width <= 0 or step < width*count or len(message.data) < height*step:
        raise ValueError('Invalid image size/stride')
    array = np.frombuffer(message.data, np.uint8, count=height*step).reshape(height, step)
    array = array[:, :width*count].reshape(height, width, count)
    if count == 1:
        return np.repeat(array, 3, axis=2)
    rgb = array[:, :, :3]
    return rgb[:, :, ::-1] if encoding in ('bgr8', 'bgra8') else rgb


def stamp_ns(message):
    stamp = message.header.stamp
    value = int(stamp.sec)*1_000_000_000+int(stamp.nanosec)
    if value <= 0:
        raise ValueError('A positive source header timestamp is required')
    return value


class LiveObservations:
    def __init__(self, site_file, domain_id=None):
        self.site = json.loads(Path(site_file).read_text())
        if domain_id is not None:
            os.environ['ROS_DOMAIN_ID'] = str(domain_id)
        else:
            os.environ.setdefault('ROS_DOMAIN_ID', str(self.site['ros_domain_id']))
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image, JointState
        self.rclpy = rclpy
        rclpy.init()
        self.node = Node('vla_joint26_observations_readonly')
        self.lock = threading.Lock()
        self.states = deque(maxlen=128)
        self.images = {name:deque(maxlen=12) for name in IMAGE_KEYS}
        self.errors = {}
        self.last_timestamp = -1
        self.subscriptions = [self.node.create_subscription(JointState, self.site['joint_state_topic'], self._state, qos_profile_sensor_data)]
        for camera, topic in self.site['camera_topics'].items():
            self.subscriptions.append(self.node.create_subscription(Image, topic, self._camera(camera), qos_profile_sensor_data))
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()

    def _state(self, message):
        try:
            item = (stamp_ns(message), reorder_joints(list(message.name), list(message.position)))
            with self.lock:
                self.states.append(item)
                self.errors.pop('state', None)
        except Exception as error:
            with self.lock:
                self.errors['state'] = str(error)

    def _camera(self, camera):
        def receive(message):
            try:
                item = (stamp_ns(message), resize_rgb(image_rgb(message)))
                with self.lock:
                    self.images[camera].append(item)
                    self.errors.pop(camera, None)
            except Exception as error:
                with self.lock:
                    self.errors[camera] = str(error)
        return receive

    def _spin(self):
        while not self.stop.is_set() and self.rclpy.ok():
            self.rclpy.spin_once(self.node, timeout_sec=.02)

    def now_ns(self):
        return self.node.get_clock().now().nanoseconds

    def snapshot(self, task, timeout=20):
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            with self.lock:
                now = self.now_ns()
                for timestamp, waist in sorted(self.images['waist'], reverse=True, key=lambda x:x[0]):
                    if timestamp <= self.last_timestamp or not 0 <= now-timestamp <= self.site['max_observation_age_ms']*1e6:
                        continue
                    state = next((value for value in sorted(self.states, reverse=True, key=lambda x:x[0])
                                  if 0 <= timestamp-value[0] <= self.site['state_max_age_ms']*1e6), None)
                    if state is None:
                        continue
                    views = {'waist': (timestamp, waist)}
                    for camera in ('left', 'right'):
                        candidate = min(self.images[camera], key=lambda x:(abs(x[0]-timestamp),x[0]), default=None)
                        if candidate is not None and abs(candidate[0]-timestamp) <= self.site['camera_max_skew_ms']*1e6:
                            views[camera] = candidate
                    if len(views) != 3:
                        continue
                    self.last_timestamp = timestamp
                    obs = {IMAGE_KEYS[camera]: value[1].copy() for camera,value in views.items()}
                    obs.update({'observation/state': state[1].copy(), 'prompt':task,
                                'protocol': CONTRACT['protocol'], 'joint_names':JOINT_NAMES,
                                'observation_timestamp_ns':str(timestamp),
                                'source_timestamps_ns':{'joint_state':str(state[0]), **{camera:str(value[0]) for camera,value in views.items()}}})
                    return obs
            time.sleep(.01)
        with self.lock:
            diagnosis = {'frames':{key:len(value) for key,value in self.images.items()},
                         'states':len(self.states), 'errors':dict(self.errors),
                         'now_ns':str(self.now_ns()),
                         'latest_image_timestamps_ns':{key:str(value[-1][0]) if value else None for key,value in self.images.items()},
                         'latest_state_timestamp_ns':str(self.states[-1][0]) if self.states else None}
        raise TimeoutError('No fresh synchronized real observations; inspect site.json, ROS domain, camera topics and clocks: '+json.dumps(diagnosis))

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()
