from datetime import datetime
import os
import time
import gymnasium as gym
import gym_donkeycar
import random
import cv2
import numpy as np
import logging
logger = logging.getLogger(__name__)
import csv
import matplotlib.pyplot as plt
import torch
from collections import deque
from PIL import Image
from donkeycar.parts.models.noise_generator import ImageAugmentor

def is_exe(fpath):
    return os.path.isfile(fpath) and os.access(fpath, os.X_OK)


class DonkeyGymEnv(object):

    def __init__(self, sim_path, host="127.0.0.1", port=9091, headless=0, noise="default_noise",env_name="donkey-generated-track-v0", sync="asynchronous", conf={}, record_location=False, record_gyroaccel=False, record_velocity=False, record_lidar=False, record_orientation=False, record_action=False, delay=0, num_drop=0, brightness_coeff=1.0, name="", folder_name='', cmd_latency=0, mass_scale = 1.0, cam_pitch = 0.0, occlusion_fraction = .4, friction_scale = 1.0, drag_force = 0.0, blur_kernel = 7., one_wheel_friction_scale = 1.0, one_wheel_friction_index = -1, delayed_physics=False):

        if sim_path != "remote":
            if not os.path.exists(sim_path):
                raise Exception(
                    "The path you provided for the sim does not exist.")

            if not is_exe(sim_path):
                raise Exception("The path you provided is not an executable.")

        conf["exe_path"] = sim_path
        conf["host"] = host
        conf["port"] = port
        conf["guid"] = 0
        conf["frame_skip"] = 1
        self.timeout = conf.get('timeout', 3)
        self.timescale = conf.get('time_scale', 1)
        self.env = gym.make(env_name, conf=conf)
        print('debug', conf)
        print('debug 2', self.env)
        reset_result = self.env.reset()
        if isinstance(reset_result, tuple):
            self.frame, self.info = reset_result
        else:
            self.frame = reset_result
        
        # delayed_physics=True holds friction_scale and drag_force at their normal
        # values until request_physics_onset() is called (see update()). Unity's
        # physics_config handler resets any field it is not given, so every message
        # carries the full set of physics values.
        self.delayed_physics = delayed_physics
        self.physics_target = dict(mass_scale=mass_scale, friction_scale=friction_scale,
                                   cam_pitch=cam_pitch, drag_force=drag_force,
                                   one_wheel_friction_scale=one_wheel_friction_scale,
                                   one_wheel_friction_index=one_wheel_friction_index)
        self.physics_onset_pending = False
        self.physics_onset_info = {}
        initial = dict(self.physics_target)
        if delayed_physics:
            initial.update(friction_scale=1.0, drag_force=0.0)
        if (initial['friction_scale'] != 1.0 or initial['mass_scale'] != 1.0 or initial['cam_pitch'] != 0.0
                or initial['drag_force'] != 0.0 or initial['one_wheel_friction_index'] != -1):
            self._send_physics_config(initial)




        
        self.mass_scale = mass_scale
        self.action = [0.0, 0.0, 0.0]
        self.running = True
        self.info = {'pos': (0., 0., 0.),
                     'speed': 0,
                     'cte': 0,
                     'sim_time': None,
                     'gyro': (0., 0., 0.),
                     'accel': (0., 0., 0.),
                     'vel': (0., 0., 0.),
                     'lidar': [], 
                     'car': (0., 0., 0.)}
        self.delay = float(delay) / 1000
        self.record_location = record_location
        self.record_gyroaccel = record_gyroaccel
        self.record_velocity = record_velocity
        self.record_lidar = record_lidar
        self.record_orientation = record_orientation
        self.record_action = record_action
        self.cte_values = []
        self.abs_cte_values = []
        self.all_data = []
        self.buffer = []
        self.noise = noise
        self.augmentor = ImageAugmentor()
        self.num_drop = num_drop
        self.drop_counter = 0
        self.frozen_frame = None
        self.brightness_coeff = brightness_coeff
        self.occlusion_fraction = occlusion_fraction
        self.mud_center = None
        self.blur_kernel = blur_kernel
        self.cam_pitch = cam_pitch




        self.cmd_latency = cmd_latency
        if cmd_latency > 0:
            self.cmd_queue = deque()


        folder_path = folder_name + f"data_{env_name}_{noise}_{name}"
        self.data_folder = folder_path  # Store the folder name as an attribute
        os.makedirs(folder_path, exist_ok=True)
        self.V = None
        self.run_logger = None

        self.cumulative_cte = 0.0

        

    def _send_physics_config(self, values):
        msg = {"msg_type": "physics_config"}
        msg.update({key: str(value) for key, value in values.items()})
        print("sending physics_config", msg, flush=True)
        self.env.unwrapped.viewer.handler.blocking_send(msg)

    def request_physics_onset(self):
        """Ask update() to apply the delayed friction_scale/drag_force before its next step.

        Safe to call from the vehicle thread: it only sets a flag, so every message
        to Unity is still sent from the thread that steps the simulator.
        """
        if self.delayed_physics and not self.physics_onset_info:
            self.physics_onset_pending = True

    def delay_buffer(self, frame, info):
        now = time.time()
        buffer_tuple = (now, frame, info)
        self.buffer.append(buffer_tuple)

        # go through the buffer
        num_to_remove = 0
        for buf in self.buffer:
            if now - buf[0] >= self.delay:
                num_to_remove += 1
                self.frame = buf[1]
                # Added by Ethan K, just a note it might break
                self.info = buf[2]
            else:
                break

        # clear the buffer
        del self.buffer[:num_to_remove]

    def update(self):
        time_step = 0
        start_time = time.time()
        collision_start_time = None
        collision_timeout = self.timeout / self.timescale

        # File path in the dynamically created folder
        file_path = os.path.join(self.data_folder, 'cte_values.csv')

        # Open the file once outside the loop
        with open(file_path, mode='w', newline='') as file:
            self.cte_writer = csv.writer(file)
            self.cte_writer.writerow(['Time Step', "CTE"])  # Write the header

            try:
                # Exit when car collides for 3+ seconds
                while self.running:
                    # Track sustained collision/contact time. Older handlers only
                    # expose "hit"; newer Unity telemetry also exposes "contact".
                    contact = self.info.get('contact', self.info.get('hit', 'none'))
                    if contact != 'none':
                        break
                        # Changed from 3 Second Crash to 1 time
                        #if collision_start_time is None:
                        #    collision_start_time = time.time()
                        # Exit if collision has lasted 3+ seconds
                        #if time.time() - collision_start_time >= collision_timeout:
                        #    break
                    else:
                        # Reset collision timer if no longer colliding
                        collision_start_time = None

                    if self.physics_onset_pending:
                        self._send_physics_config(self.physics_target)
                        self.physics_onset_pending = False
                        self.physics_onset_info = dict(
                            physics_sent_step=time_step,
                            physics_sent_sim_time=self.info.get('sim_time'),
                            physics_sent_wall_time=time.time())

                    controller_data = {
                        'steering_cmd': self.action[0],
                        'throttle_cmd': self.action[1],
                        'brake_cmd': self.action[2]
                    }
                    if self.delay > 0.0:
                        current_frame, current_info = self._step_env()
                        self.delay_buffer(current_frame, current_info)
                    else:
                        self.frame, self.info = self._step_env()
                        cte_value = self.info["cte"]
                        self.cte_values.append(cte_value)
                        self.cte_writer.writerow([time_step, cte_value])
                        time_step += 1
            finally:
                print(f"Data saved in {file_path}")
                contact = self.info.get('contact', self.info.get('hit', 'none'))
                print('debug collision', contact)
                #if self.run_logger and self.info.get('hit', 'none') != 'none':
                # Changed from 3 second crash to a crash on contact.
                # if self.run_logger and collision_start_time and time.time() - collision_start_time >= collision_timeout:
                if self.run_logger and contact != 'none':
                    self.run_logger.set_outcome('CRASH')
                if self.V:
                    self.V.on = False
                self.env.close()




                
    def _step_env(self):
        step_result = self.env.step(self.action)
        if len(step_result) == 5:
            frame, _, _, _, info = step_result
        else:
            frame, _, _, info = step_result
        return frame, info


    def run_threaded(self, steering, throttle, brake=None):
        if steering is None or throttle is None:
            steering = 0.0 
            throttle = 0.0
        if brake is None:
            brake = 0.0

        

        #self.action = [steering, throttle, brake] replaced w below code to implement command latency
        if self.cmd_latency > 0:
            self.cmd_queue.append([steering, throttle, brake])
            if len(self.cmd_queue) > self.cmd_latency:
                self.action = self.cmd_queue.popleft()
        else:
            self.action = [steering, throttle, brake]

        if self.cam_pitch == 0:
            clean_frame = self.frame.copy()
        else:
            control_frame = self.info.get("image_b", self.frame).copy()
        
        if self.num_drop > 0:
            if self.drop_counter == 0:
                self.frozen_frame = self.frame.copy()
            self.drop_counter = (self.drop_counter + 1) % (self.num_drop)
            frame_out = self.frozen_frame
        else:
            frame_out = self.frame
        

        if "blur" in self.noise:
            frame_out = self.augmentor.add_defocus(frame_out, self.blur_kernel)
        if "brightness" in self.noise:
            frame_out = self.augmentor.change_brightness(frame_out, self.brightness_coeff)
        if "mud" in self.noise:                                                                                  
            if self.mud_center is None:
                h, w = frame_out.shape[:2]          
                total_pixels = h * w            
                covered_pixels = total_pixels * self.occlusion_fraction
                radius = int(np.sqrt(covered_pixels / np.pi))                                                    
                cx = np.random.randint(radius, w - radius) if radius < w // 2 else w // 2
                cy = np.random.randint(radius, h - radius) if radius < h // 2 else h // 2                        
                self.mud_center = (cx, cy)      
            frame_out = self.augmentor.add_mud_blob(frame_out, self.occlusion_fraction, center=self.mud_center)
        

        # Output Sim-car position information if configured
        if (self.cam_pitch == 0):
            outputs = [frame_out, clean_frame]
        else:
            outputs = [frame_out, control_frame]
        outputs += [self.info.get('sim_time')]
        outputs += [self.action[0], self.action[1]]
        if self.record_location:
            outputs += self.info['pos'][0],  self.info['pos'][1],  self.info['pos'][2],  self.info['speed'], self.info['cte']
        if self.record_gyroaccel:
            outputs += self.info['gyro'][0], self.info['gyro'][1], self.info['gyro'][2], self.info['accel'][0], self.info['accel'][1], self.info['accel'][2]
        if self.record_velocity:
            outputs += self.info['vel'][0],  self.info['vel'][1],  self.info['vel'][2]
        if self.record_lidar:
            outputs += [self.info['lidar']]
        if self.record_orientation:
            outputs += self.info['car'][0], self.info['car'][1], self.info['car'][2]
        
        outputs.append(self.running)
        outputs.append(self.info.get('hit', 'none'))

        if len(outputs) == 1:
            return frame_out
        else:
            return outputs

    def plot_cte_values(self, arr ,file_name):
        plt.figure()
        plt.plot(arr)
        plt.xlabel('Time Steps')
        plt.ylabel('CTE (Cross-Track Error)')
        plt.title('CTE Over Time')
        plt.savefig(file_name)

    def shutdown(self):
        self.running = False
        time.sleep(0.2)

        # Save the plots in the dynamically created folder
        cte_plot_path = os.path.join(self.data_folder, "cte_plot.png")
        # abs_cte_plot_path = os.path.join(self.data_folder, "abs_cte_plot.png")

        self.plot_cte_values(self.cte_values, cte_plot_path)
        # self.plot_cte_values(self.abs_cte_values, abs_cte_plot_path)

        print(f"Plots saved in directory: {self.data_folder}")
        self.env.close()

