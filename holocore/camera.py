"""Track the heading of a magnetically tethered fly with a camera

Ported from the camera module of magnocube
(https://github.com/jpcurrea/magnocube) to work with holocore. The
Camera class reads frames from a FLIR camera through PySpin, from a
video file, or from a synthetic 'dummy' fly, and measures the heading
of the fly in each frame with two concentric rings of pixels. The
TrackingTrial and VirtualObject classes turn that heading into the
angles and positions of stimuli for closed loop experiments, and
store everything in an h5 file.

All angles in this module are in radians, as in magnocube, so the
data files are the same as before. The stimuli and windows of
holocore take degrees, so the virtual objects also have
get_angle_deg, get_rot_deg and get_pos_rot_deg, and the camera has
get_heading_deg.

Only numpy and scipy are needed to track the heading. The rest is
optional and only needed for the parts that use it:

  PySpin           --- to read a FLIR camera
  ffmpeg, ffprobe  --- on the path, to read and write video files
  h5py             --- to save the tracking data (TrackingTrial)
  PyQt5, pyqtgraph --- for the live video display (video_player_server.py)
  PIL (pillow)     --- to show the stimulus wrapped around the video display
  cupy             --- to do the ring analysis on the GPU
  scikit-learn     --- only for PixelRing.get_angle_kmeans

The camera object needs to have the following methods:
__init__ : to initialize the specific camera
arm : arm the camera to be ready for capturing frames
capture : grab a frame from the camera feed
set_ring_values : set the two radii for head tracking
get_heading : get the heading using the two concentric rings
"""
import configparser
import copy
from datetime import datetime
import numpy as np
import scipy.signal
cupy_loaded = False
try:
    import cupy as cp
    cupy_loaded = True
except Exception:
    cp = np
import os
from scipy import spatial
import timeit

try:
    import PySpin
    pyspin_loaded = True
except Exception:
    pyspin_loaded = False

import scipy
import shutil
import struct
import json
import subprocess
import sys
import threading
import time
from queue import Queue, Empty
from collections import deque
import pickle

# optional, see above
try:
    import h5py
except ImportError:
    h5py = None
try:
    from PIL import Image
except ImportError:
    Image = None

from holocore import provenance
from holocore import camera_settings

# Key moments of an experiment, stored for each frame of the video (in
# video_frames/event of the data file). They are bit flags, so a frame
# can carry more than one: 3 is the start of the experiment and of a test
EVENTS = {'EXP_START': 1, 'TEST_START': 2, 'TEST_STOP': 4, 'EXP_STOP': 8, 'ABORT': 16}

# the PySpin system and its list of cameras, made the first time they are needed
system = None
cam_list = None


def get_camera_list():
    """List the cameras that PySpin can find.

    This used to happen when the module was imported. Now nothing
    touches the hardware until a camera is asked for.
    """
    global system, cam_list
    if not pyspin_loaded:
        return []
    if system is None:
        # Retrieve singleton reference to system object
        system = PySpin.System.GetInstance()
    if cam_list is None:
        # Retrieve list of cameras from the system
        cam_list = system.GetCameras()
    return cam_list


def require_h5py():
    """Complain clearly if h5py is missing, before any data are collected."""
    if h5py is None:
        raise ImportError("Saving the tracking data needs h5py, which is not "
                          "installed. Try: pip install h5py")


def find_ffmpeg(name='ffmpeg'):
    """Get the path to ffmpeg or ffprobe, or complain if it is not there."""
    path = shutil.which(name)
    if path is None:
        raise RuntimeError(f"Could not find {name}. Reading and writing videos "
                           "needs ffmpeg and ffprobe on the path.")
    return path


default_config = """[video_parameters]
thresh = 62
inner_r = 82
outer_r = 128
wing_r = 240
wing_about_hinges = False
invert = True
rotate270 = True
flipped = False
kalman_jerk_std = 300.0
kalman_noise = 3.0
time_scale = 10
heading_pad = 90
wing_diff_pad = 20

[experiment_parameters]
sex = female
genotype = PCF

[fly_markers]
wing_hinge_left = 65,35
wing_hinge_right = -65,35
neck = 0,120

[experiment_parameter_options]
sex = female,male
genotype = PCF,Empty Split Gal4,SS00096 UAS Kir2.1,SS00131 UAS Kir2.1,R4m Gal 4,GLNO1,GLNO2
"""


def write_default_config(config_fn):
    """Write the default tracking and display settings to a new config file."""
    with open(config_fn, 'w') as config_file:
        config_file.write(default_config)
    print(f"made a new tracking config file, {config_fn}")


class FFmpegReader():
    """Read the frames of a video file, one at a time, through an ffmpeg pipe.

    This replaces skvideo.io.FFmpegReader, which does not work with
    numpy 2. As before, each frame is the red channel of the RGB
    version of the video frame, with shape (height, width).

    Parameters
    ----------
    fn : str
        Path to the video file.

    Attributes
    ----------
    inputfps : float
        The frame rate of the video.
    playback_fps : float
        The rate at which Camera.capture should hand out the frames.
        As in magnocube, this is 30 whatever the video's frame rate,
        unless Camera.video_rate says otherwise.
    """
    def __init__(self, fn):
        if not os.path.exists(fn):
            raise FileNotFoundError(f"Cannot find the video file {fn}")
        self.fn = fn
        self.playback_fps = 30.
        # ask ffprobe for the size and the frame rate
        cmd = [find_ffmpeg('ffprobe'), '-v', 'error', '-select_streams', 'v:0',
               '-show_entries', 'stream=width,height,r_frame_rate',
               '-of', 'default=nw=1', fn]
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        info = dict(line.strip().split('=', 1) for line in out.splitlines() if '=' in line)
        self.width, self.height = int(info['width']), int(info['height'])
        num, _, den = info['r_frame_rate'].partition('/')
        self.inputfps = float(num) / float(den or 1)
        self.framesize = self.width * self.height * 3
        # and start decoding into a pipe
        cmd = [find_ffmpeg('ffmpeg'), '-loglevel', 'error', '-i', fn,
               '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
        self._proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL,
                                      stdout=subprocess.PIPE, bufsize=self.framesize)

    def __iter__(self):
        return self

    def __next__(self):
        if self._proc is None:
            raise StopIteration
        data = self._proc.stdout.read(self.framesize)
        if len(data) < self.framesize:
            raise StopIteration
        frame = np.frombuffer(data, dtype='uint8').reshape(self.height, self.width, 3)
        return np.array(frame[..., 0])

    def close(self):
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.kill()
            self._proc.stdout.close()
            self._proc.wait()
            self._proc = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class FFmpegWriter():
    """Write grayscale frames to a video file through an ffmpeg pipe.

    This replaces skvideo.io.FFmpegWriter. ffmpeg starts with the
    first frame, which sets the size of the video.

    Parameters
    ----------
    fn : str
        Path to the new video file.
    inputdict, outputdict : dict, default=None
        ffmpeg options, as {'-option': 'value'}, to place before the
        input and before the output file. The default output is h264.
    """
    def __init__(self, fn, inputdict=None, outputdict=None):
        self.fn = fn
        self.inputdict = {} if inputdict is None else dict(inputdict)
        if outputdict is None:
            outputdict = {'-c:v': 'libx264', '-pix_fmt': 'yuv444p'}
        self.outputdict = dict(outputdict)
        self._proc = None
        self.shape = None
        self.frames_written = 0

    def _start(self, shape):
        self.shape = tuple(shape)
        height, width = self.shape
        cmd = [find_ffmpeg('ffmpeg'), '-y', '-loglevel', 'error']
        for key, val in self.inputdict.items():
            cmd += [key, str(val)]
        cmd += ['-f', 'rawvideo', '-pix_fmt', 'gray', '-s', f'{width}x{height}', '-i', '-']
        for key, val in self.outputdict.items():
            cmd += [key, str(val)]
        cmd += [self.fn]
        self._cmd = cmd
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def writeFrame(self, frame):
        """Send one frame, with shape (height, width), to ffmpeg."""
        frame = np.ascontiguousarray(frame, dtype='uint8')
        if self._proc is None:
            self._start(frame.shape)
        if frame.shape != self.shape:
            raise ValueError('All images in a movie should have same size')
        self._proc.stdin.write(frame.tobytes())
        self.frames_written += 1

    def close(self):
        if self._proc is not None:
            try:
                self._proc.stdin.close()
            except OSError:
                pass
            self._proc.wait()
            self._proc = None


class SyntheticFly():
    """Frames of a make believe fly, to track without a camera.

    This stands in for the video reader, for developing and testing
    away from the rig: Camera('dummy'). Each frame has a dark,
    elongated body on a bright background, turning about the center
    of the frame. The short end, the head, crosses only the inner
    ring and the long end, the tail, crosses both rings, like the
    fly on the magnet, so the tracking works as it does on a real fly
    with the default settings (invert = True).

    Parameters
    ----------
    height, width : int
        The shape of the frames, by default that of the rig's camera.
    framerate : float, default=60.
        The frame rate of the make believe camera.
    heading_func : function, default=None
        The heading that update_heading should find, in radians, as a
        function of the time in seconds. By default the fly wanders
        back and forth and slowly drifts around.
    inner_r, outer_r : float
        The radii of the two rings used for tracking.
    noise : float, default=2.
        Standard deviation of the pixel noise.
    saccades : bool, default=False
        Turn in quick steps, a second or so apart, in place of
        wandering. Before each one the stroke of the outside wing
        grows and that of the inside wing shrinks, as in a fly: left
        - right is positive before a turn towards smaller headings.
    wings : bool, default=False
        Draw the wing strokes. They are always drawn with saccades.
    exposure : float, default=None
        The exposure of each frame in seconds. None for the whole
        frame period. Longer than a wingbeat, the strokes blur into
        wedges; shorter, each frame shows the wings where they were.
    wingbeat : float, default=200.
        Wingbeats a second.
    hinges : ((x, y), (x, y)), default=None
        Where the left and the right wing turn, in pixels in the frame
        of the fly: x towards its left wing and y towards its head (as
        the markers of the video display). None for wings that turn
        about the center of the frame.
    hinges_about : 'mass' or 'center', default='mass'
        Whether the hinges are given from the middle of the body, which
        is where the tracking finds the center of mass, or from the
        center of the frame, about which the fly turns.

    Attributes
    ----------
    heading : float
        The true heading of the newest frame (radians).
    wing_left, wing_right : float
        The true stroke amplitude of each wing in the newest frame
        (radians, from the tail, about its hinge), as WingTracker
        should find them.
    mass_offset : float
        How far the middle of the body is in front of the center of
        the frame, in pixels (it is behind: a negative number).
    """
    wing_lead = .01       # the wings change this long before the heading does (s)
    wing_rest = 115.      # the stroke amplitude when flying straight (degrees)
    wing_back = 25.       # where the stroke ends at the back (degrees from the tail)
    wing_steer = .03      # degrees of right - left for each degree a second towards larger headings
    wing_blade = 25.      # the width of a wing (degrees)
    wing_loss = .1        # how much darker a blurred stroke is than the background
    wing_bias = 0.        # degrees that the left stroke is always larger than the right

    def __init__(self, height=540, width=720, framerate=60., heading_func=None,
                 inner_r=82, outer_r=128, noise=2., seed=0, saccades=False, wings=False,
                 exposure=None, wingbeat=200., hinges=None, hinges_about='mass'):
        self.height, self.width = height, width
        self.inputfps = float(framerate)
        self.playback_fps = float(framerate)
        self.heading_func = heading_func
        self.frame_num = 0
        self.background_val, self.body_val = 200., 20.
        # the head ends between the two rings and the tail ends beyond both
        self.head_length = (inner_r + outer_r) / 2.
        self.tail_length = min(1.35 * outer_r, min(height, width) / 2. - 4)
        self.half_width = .14 * outer_r
        # only the box that can contain the fly needs to be drawn each frame
        reach = int(np.ceil(max(self.head_length, self.tail_length))) + 2
        self.y0, self.y1 = max(height // 2 - reach, 0), min(height // 2 + reach, height)
        self.x0, self.x1 = max(width // 2 - reach, 0), min(width // 2 + reach, width)
        ys = np.arange(self.y0, self.y1, dtype='float32') - height / 2.
        xs = np.arange(self.x0, self.x1, dtype='float32') - width / 2.
        self.xs, self.ys = np.meshgrid(xs, ys)
        # a few frames of background noise to cycle through
        rng = np.random.default_rng(seed)
        self.backgrounds = np.clip(
            self.background_val + noise * rng.standard_normal((4, height, width)),
            0, 255).astype('float32')
        self.heading = np.nan
        self.wing_left, self.wing_right = np.nan, np.nan
        self.saccades = bool(saccades)
        self.wings = bool(wings) or self.saccades
        self.exposure = 1. / self.inputfps if exposure is None else float(exposure)
        # as a camera has them (holocore.camera_settings): with the automatic
        # exposure the frame is exposed for the whole frame period, and gain
        # (dB) and gamma change how bright the frames are
        self.exposure_auto = exposure is None
        self.gain, self.gamma, self.gamma_enable = 0., 1., False
        self.wingbeat = float(wingbeat)
        if self.saccades:
            # ten minutes of saccades, then they start over
            count = 400
            self.saccade_times = np.cumsum(rng.uniform(.8, 2.2, count))
            self.saccade_sizes = np.radians(rng.uniform(20, 70, count)) * rng.choice([-1, 1], count)
            self.saccade_cycle = float(self.saccade_times[-1] + 1.)
            self.saccade_tau = .012     # the turn takes about 50 ms
        if self.wings:
            # the pixels that a wing can cover: beyond the body, within reach
            ys = np.arange(height, dtype='float32') - height / 2.
            xs = np.arange(width, dtype='float32') - width / 2.
            all_xs, all_ys = np.meshgrid(xs, ys)
            dist = np.hypot(all_xs, all_ys)
            self.wing_pixels = np.where((dist > 1.2 * self.half_width) & (dist < min(height, width) * .49))
            # the angle of each of them in the picture, in quarters of a degree
            angs = np.degrees(np.arctan2(all_ys[self.wing_pixels], all_xs[self.wing_pixels]))
            self.wing_bins = np.round(angs * 4).astype(int) % 1440
            # and how far each is from the center, in whole pixels
            self.wing_dists = np.round(dist[self.wing_pixels]).astype(int)
        # the body is a rod with round ends, so its center of mass is half way along
        self.mass_offset = (self.head_length - self.tail_length) / 2.
        self.set_hinges(hinges, hinges_about)

    def set_hinges(self, hinges=None, hinges_about='mass'):
        """Where the wings turn (see the parameters of the class)."""
        self.hinges = None if hinges is None else np.asarray(hinges, dtype=float).reshape(2, 2)
        self.hinges_about = hinges_about
        if not self.wings:
            return
        # a table for every place around the fly, by its angle from the
        # head (quarter degrees, towards the left wing) and its distance
        # from the center of the frame: the angle from the tail to that
        # place about each hinge, in quarter degrees
        angs = np.radians(np.arange(1440) / 4.)[:, None]
        dists = np.arange(self.wing_dists.max() + 1)[None]
        along, left = dists * np.cos(angs), dists * np.sin(angs)
        hinges = np.zeros((2, 2)) if self.hinges is None else self.hinges.copy()
        if self.hinges is not None and hinges_about == 'mass':
            hinges[:, 1] += self.mass_offset
        self.wing_tables = []
        for side, (hinge_x, hinge_y) in enumerate(hinges):
            ang = np.degrees(np.arctan2(along - hinge_y, left - hinge_x))
            from_tail = ang + 90. if side == 0 else 270. - ang
            self.wing_tables.append((np.round(from_tail * 4).astype(int) % 1440).ravel())
        self.wing_table_width = dists.shape[1]

    def saccade_terms(self, t):
        """The heading from the saccades (radians) and how fast it changes."""
        t = t % self.saccade_cycle
        near = (self.saccade_times > t - 1.) & (self.saccade_times < t + 1.)
        done = self.saccade_sizes[self.saccade_times <= t - 1.].sum()
        steps = 1. / (1. + np.exp(-(t - self.saccade_times[near]) / self.saccade_tau))
        heading = done + (self.saccade_sizes[near] * steps).sum()
        velocity = (self.saccade_sizes[near] * steps * (1 - steps)).sum() / self.saccade_tau
        return heading, velocity

    def get_heading(self, t):
        """The true heading (radians) at time t, between -pi and pi."""
        if self.heading_func is not None:
            heading = self.heading_func(t)
        elif self.saccades:
            heading = self.saccade_terms(t)[0] + .05 * np.sin(2 * np.pi * t / 3.1)
        else:
            heading = 1.2 * np.sin(2 * np.pi * t / 8.) + .4 * np.sin(2 * np.pi * t / 2.3) + .15 * t
        return (heading + np.pi) % (2 * np.pi) - np.pi

    def get_wings(self, t):
        """The true stroke amplitudes (degrees from the tail), left and right, at time t."""
        steer = 0.
        if self.saccades and self.heading_func is None:
            # the wings lead the turn
            steer = self.wing_steer * np.degrees(self.saccade_terms(t + self.wing_lead)[1])
        # turning towards larger headings is turning left, with the right wing outside
        steer = float(np.clip(self.wing_bias - steer, -50, 50))
        return self.wing_rest + steer / 2., self.wing_rest - steer / 2.

    def draw_wings(self, frame, heading, t):
        """Darken the frame where the wings were during the exposure."""
        left, right = self.get_wings(t)
        self.wing_left, self.wing_right = np.radians(left), np.radians(right)
        # how dark each quarter degree from the tail is, about the hinge
        # of the left wing and about that of the right
        shades = np.zeros((2, 1440), dtype='float32')
        # enough moments of the exposure for a smooth blur: 24 or more in each wingbeat
        steps = max(16, int(np.ceil(24 * self.exposure * self.wingbeat)))
        blade = int(self.wing_blade * 4)
        # a whole stroke blurs to wing_loss, so a wing that stands still
        # for the exposure is as much darker as the stroke is wider than it
        each = self.wing_loss * (self.wing_rest - self.wing_back) / self.wing_blade / steps
        for moment in t + self.exposure * (np.arange(steps) + .5) / steps:
            phase = .5 - .5 * np.cos(2 * np.pi * self.wingbeat * moment)
            for side, amp in enumerate((left, right)):
                # the front edge of the wing, in degrees from the tail
                front = self.wing_back + self.wing_blade + (amp - self.wing_back - self.wing_blade) * phase
                last = int(round(front * 4))
                shades[side, (last - np.arange(blade)) % 1440] += each
        # where each pixel is in the table: its angle from the head
        # (larger angles in the picture are towards the left wing) and
        # its distance from the center
        head = int(round((np.degrees(heading) + 90.) * 4))
        place = ((self.wing_bins - head) % 1440) * self.wing_table_width + self.wing_dists
        loss = shades[0][self.wing_tables[0][place]] + shades[1][self.wing_tables[1][place]]
        frame[self.wing_pixels] *= (1. - np.minimum(loss, .6))

    def render(self, heading):
        """Draw the frame for a given heading."""
        # update_heading subtracts 90 degrees from the angle of the head in the image
        ang = heading + np.pi / 2
        cosa, sina = np.float32(np.cos(ang)), np.float32(np.sin(ang))
        along = self.xs * cosa + self.ys * sina
        across = self.ys * cosa - self.xs * sina
        # distance to the long axis of the body, which has round ends
        along -= np.clip(along, -self.tail_length + self.half_width, self.head_length - self.half_width)
        dist = np.sqrt(along ** 2 + across ** 2)
        body = np.clip(self.half_width - dist + .5, 0, 1)
        frame = self.backgrounds[self.frame_num % len(self.backgrounds)].copy()
        if self.wings:
            self.draw_wings(frame, heading, self.frame_num / self.inputfps)
        box = frame[self.y0:self.y1, self.x0:self.x1]
        box += (self.body_val - box) * body
        if self.gain != 0. or (self.gamma_enable and self.gamma != 1.):
            frame *= np.float32(10. ** (self.gain / 20.))
            np.clip(frame, 0, 255, out=frame)
            if self.gamma_enable and self.gamma != 1.:
                frame = 255. * (frame / 255.) ** np.float32(self.gamma)
        return frame.astype('uint8')

    def set_framerate(self, framerate):
        """Change the frame rate. The fly carries on from where it is."""
        now = self.frame_num / self.inputfps
        self.inputfps = self.playback_fps = float(framerate)
        self.frame_num = int(round(now * self.inputfps))
        if self.exposure_auto:
            self.exposure = 1. / self.inputfps
        else:
            # a frame cannot be exposed for longer than it lasts
            self.exposure = min(self.exposure, 1. / self.inputfps)

    def __iter__(self):
        return self

    def __next__(self):
        self.heading = self.get_heading(self.frame_num / self.inputfps)
        frame = self.render(self.heading)
        self.frame_num += 1
        return frame

    def close(self):
        pass


# a class to transform a given image given the 4 corners of the destination
class TiltedPanel():
    def __init__(self, position=0, min_width=100, mirror_x=False, aspect_ratio=.5, img_shape=None):
        """Render an image as one of the panes in a simulated 3D cube.

        Parameters
        ----------
        position : int, default=0
            The position of the wall in the camera view. 0-3 correspond to
            bottom, right, top, and left respectively.
        min_width : int, default=100
            The resulting width of the smaller side of the panel, which will
            be adjacent to the original image. Normally, this will be equal to
            the side length of the image.
        mirror_x : bool, default=False
            Whether to flip the x-axis before doing the perspecive projection.
        aspect_ratio : float, default=.5
            The ratio of height to width before rotation.
        """
        pos_conv = np.array(['left', 'front', 'right', 'back'])
        if isinstance(position, str):
            ind = np.where(pos_conv == position)
            position = ind[0][0]
        self.position = position
        # convert string position to 0-3, 0=left, 1=front, 2=right, 3=back
        self.min_width = min_width
        self.mirror_x = mirror_x
        self.aspect_ratio = aspect_ratio
        self.img_shape = img_shape
        self.get_coords()

    def get_coords(self):
        """Prepare the coordinates needed for the PIL perspective projection."""
        # the input coords are the 4 corners of the original square image
        width = self.min_width
        height = width
        if self.img_shape is not None:
            height, width = self.img_shape[:2]
        self.input_coords = np.array([(0, 0), (width, 0), (width, height), (0, height)]).astype(int)
        # the output coordinates are the 4 corners of the resulting wedge
        length = 2 * self.aspect_ratio
        self.output_coords = np.array([[-1, 0], [1, 0], [length + 1, length], [-(length + 1), length]], dtype=float)
        self.output_coords *= float(self.min_width) / 2.
        # flip the x values if specified
        # if self.mirror_x:
        #     self.input_coords[:, 0] *= -1
        # rotate the output coords depending on the given position
        self.output_coords -= self.output_coords.mean(0)
        # self.output_coords = np.rot90(self.output_coords, k=self.position)
        if self.position > 0:
            self.output_coords = rotate(self.output_coords, angle=self.position * np.pi/2)
        # if positioned in the left or right panel, flip the x values
        # this can be generalized based on the x scale parameter in viewport.config
        # if self.position in [1, 3]:
        if self.mirror_x:
            self.input_coords = np.array([self.input_coords[1], self.input_coords[0], self.input_coords[3], self.input_coords[2]])
        self.output_coords -= self.output_coords.min(0)
        self.output_coords = self.output_coords.astype(int)
        self.new_width, self.new_height = np.round(self.output_coords.max(0)).astype(int)
        # use algorithm to find the coefficients needed for the transform
        self.find_coeffs()

    def find_coeffs(self):
        pa, pb = self.output_coords, self.input_coords
        # print(pa, pb)
        matrix = []
        for p1, p2 in zip(pa, pb):
            matrix.append([p1[0], p1[1], 1, 0, 0, 0, -p2[0]*p1[0], -p2[0]*p1[1]])
            matrix.append([0, 0, 0, p1[0], p1[1], 1, -p2[1]*p1[0], -p2[1]*p1[1]])

        A = np.matrix(matrix, dtype=np.float32)
        B = np.array(pb).reshape(8)

        res = np.dot(np.linalg.inv(A.T * A) * A.T, B)
        self.coeffs = np.array(res).reshape(8)

    def project_image(self, arr):
        """Use PIL to render the image as if it were a panel orthogonal to the viewer.

        Parameters
        ----------
        arr : numpy.ndarray
            The image to transform as an ndarray. Assumes that the array has
            shape = (self.min_width, self.min_width)
        """
        # if 'count' not in dir(self):
        #     self.count = 0
        # else:
        #     self.count += 1
        # if self.count == 100:
        #     breakpoint()
        # problem: the original shape does not always match arr.shape
        # resulting in distorted projections
        # solution: recalculate the input coords using the shape of arr
        if arr.shape[:2] != self.img_shape[:2]:
            self.img_shape = arr.shape[:2]
            self.get_coords()
        # make a PIL.Image out of the input image
        if not isinstance(arr, Image.Image):
            # todo: this is taking the longest portion of the
            # program. if we can avoid converting to PIL, we can speed
            # this program up by a lot.
            self.image = Image.fromarray(arr)
        else:
            self.image = arr
        # perform the transform
        # todo: replace with numpy matrix multiplication
        new_img = self.image.transform(
            (self.new_width, self.new_height), Image.Transform.PERSPECTIVE,
            self.coeffs, Image.Resampling.BILINEAR)
        # # test: plot the original and transformed versions
        # fig, axes = plt.subplots(nrows=2, sharex=True, sharey=True)
        # axes[0].imshow(np.array(self.image))
        # axes[1].imshow(np.array(new_img))
        # # get max size on each dimension
        # max_x, max_y = np.array([self.image.size, new_img.size]).max(0)
        # axes[1].set_xlim(max_x, 0)
        # axes[1].set_ylim(max_y, 0)
        # plt.show()
        # new_img.save(f"test_frame_{self.position}_{np.random.randint(0, 100000):5d}.png")
        return np.array(new_img)


class PixelRing():
    """A class to track pixel values and coordinates using a concentric ring.

    Parameters
    ----------
    pixel_inds : np.ndarray
        The indices of the pixels to be tracked.
    x_coords, y_coords : np.ndarray
        The x or y coordinates of each pixel.

    Attributes
    ----------
    pixel_inds : np.ndarray
        The indices of the pixels to be tracked.
    x_coords, y_coords : cupy.ndarray
        The x or y coordinates of each pixel.
    angles : cupy.ndarray
        The angle of each pixel.

    Methods
    -------
    get_angle(frames, thresh=100, invert=False)
        Get the angle of the pixels with values above the threshold.
    remove_half(thresh, angles, width=np.pi)
        Remove half of the pixels from self.thresh based on the given angle(s).
    """
    def __init__(self, pixel_inds, x_coords, y_coords):
        # store as cupy arrays
        self.pixel_inds = cp.array(pixel_inds)
        self.x_coords = cp.array(x_coords)
        self.y_coords = cp.array(y_coords)
        self.coords = cp.array([self.x_coords, self.y_coords]).T
        # calculate the angle of each pixel
        self.angles = cp.arctan2(self.y_coords, self.x_coords)

    def get_angle(self, frames, tail_angles=None, thresh=100, invert=False):
        """Get the angle of the pixels with values above the threshold.

        Parameters
        ----------
        frames : cupy.ndarray
            The frame(s) to be used for the angle calculation.
        tail_angles : cupy.ndarray, default=None
            The angle(s) to be removed from the calculation using self.remove_half.
        thresh : int, default=100
            The threshold value for the pixel values.
        invert : bool, default=False
            Whether to invert the threshold operation.
        """
        # get the subset of pixels corresponding to the ring
        frame_vals = frames[:, self.pixel_inds[0], self.pixel_inds[1]]
        # update the threshold mask
        if invert:
            self.thresh = frame_vals < thresh
        else:
            self.thresh = frame_vals > thresh
        # remove half of the pixels if specified by the tail_angles
        if tail_angles is not None:
            self.thresh = self.remove_half(self.thresh, tail_angles)
        # we want the center of mass by multiplying the threshold array by each of the x and y coords
        self.com = cp.sum(self.coords * self.thresh[:, :, None], axis=1) / cp.sum(self.thresh, axis=1)[:, None]
        # get the angle of the center of mass
        self.angle = cp.arctan2(self.com[:, 1], self.com[:, 0])
        return self.angle

    def get_angle_kmeans(self, frames, tail_angles=None, thresh=100, invert=False):
        """Get the angle of the pixels with the larger cluster using KMeans.

        Parameters
        ----------
        frames : cupy.ndarray
            The frame(s) to be used for the angle calculation.
        thresh : int, default=100
            The threshold value for the pixel values.
        invert : bool, default=False
            Whether to invert the threshold operation.
        """
        # get the subset of pixels corresponding to the ring
        frame_vals = frames[:, self.pixel_inds[0], self.pixel_inds[1]]
        # update the threshold mask
        if invert:
            self.thresh = frame_vals < thresh
        else:
            self.thresh = frame_vals > thresh
        # remove half of the pixels if specified by the tail_angles
        if tail_angles is not None:
            self.thresh = self.remove_half(self.thresh, tail_angles)
        # instead of using the center of mass, let's get the larger of two clusters
        # using KMeans and the previous cluster means as seeds
        # use the 2D coordinates of the pixels to get the cluster centers
        # check if kmeans instance is already stored
        # first_round = False
        # if 'kmeans' not in dir(self):
        import sklearn.cluster
        self.kmeans = sklearn.cluster.KMeans(n_clusters=2, n_init=1)
        # self.kmeans = sklearn.cluster.MiniBatchKMeans(n_clusters=2, n_init=1)
        first_round = True
        # get the cluster centers of self.coords, after applying the threshold
        centers = []
        for thresh in self.thresh:
            if cp.any(thresh):
                if cupy_loaded:
                    vals = self.coords[thresh].get()
                else:
                    vals = self.coords[thresh]
                self.kmeans.fit(vals)
                if first_round:
                    # in the first round, make the larger cluster the first cluster
                    if cp.sum(self.kmeans.labels_ == 0) < cp.sum(self.kmeans.labels_ == 1):
                        self.kmeans.labels_ = 1 - self.kmeans.labels_
                        self.kmeans.cluster_centers_ = self.kmeans.cluster_centers_[::-1]
                # make the next init seed be the first cluster and it's inverse (thus 180 degrees apart)
                self.kmeans.init = np.array([self.kmeans.cluster_centers_[0], -self.kmeans.cluster_centers_[0]])
                centers += [self.kmeans.cluster_centers_[0]]
            else:
                centers += [np.array([np.nan, np.nan])]
        self.com = cp.array(centers)
        # get the angle of the center of mass
        self.angle = cp.arctan2(self.com[:, 1], self.com[:, 0])
        return self.angle

    def remove_half(self, thresh, angles, width=np.pi):
        """Remove half of the pixels based on the given angle(s).

        Parameters
        ----------
        thresh : cupy.ndarray
            The threshold array.
        angles : cupy.ndarray
            The angle(s) to be used for the removal.
        width : float, default=np.pi
            The width of the angle to be removed. The default is np.pi, which
            will remove half of the pixels.
        """
        # let's use boolean logic to avoid taking differences and just use the lower and upper bounds
        # accounting for the wrap around
        lower, upper = angles - width/2, angles + width/2
        # if the upper bound is greater than pi, we need to include the wrap around
        if cp.any(upper > np.pi):
            upper_alt = upper - 2*np.pi
            # inds_to_remove = cp.where((self.angles[:, None] > lower[None, :]) + (self.angles[:, None] < upper_alt[None, :]))
            inds_to_remove = (self.angles[:, None] > lower[None, :]) + (self.angles[:, None] < upper_alt[None, :])
        elif cp.any(lower < -np.pi):
            lower_alt = lower + 2*np.pi
            # inds_to_remove = cp.where((self.angles[:, None] > lower_alt[None, :]) + (self.angles[:, None] < upper[None, :]))
            inds_to_remove = (self.angles[:, None] > lower_alt[None, :]) + (self.angles[:, None] < upper[None, :])
        else:
            # inds_to_remove = cp.where((self.angles[:, None] > lower[None, :]) * (self.angles[:, None] < upper[None, :]))
            inds_to_remove = (self.angles[:, None] > lower[None, :]) * (self.angles[:, None] < upper[None, :])
        # remove the pixels
        thresh[inds_to_remove.T] = False
        # test: scatterplot of the x and y coordinates include in the threshold
        # plt.figure()
        # plt.subplot(121)
        # plt.hist(self.angles[thresh[0]].get(), bins=100)
        # for x in [lower[0].get(), angles[0].get(), upper[0].get()]:
        #     plt.axvline(x, color='r')
        # # plot the angles with the new threshold
        # plt.subplot(122)
        # plt.hist(self.angles[inds_to_remove[:, 0]].get(), bins=100)
        # plt.show()
        return thresh


def as_numpy(arr):
    """An array as numpy has it, whether or not it sits on the GPU."""
    if cupy_loaded and isinstance(arr, cp.ndarray):
        return arr.get()
    return np.asarray(arr)


class Backdrop():
    """The picture without the fly, learned while the camera runs.

    It keeps the brightest value that each pixel had (the darkest, for
    a bright fly on a dark background) in the last stretch of time.
    The fly and its wings only ever darken a pixel, so this is the
    background wherever the fly has not sat still for that whole time.

    Parameters
    ----------
    invert : bool, default=True
        True for a dark fly on a bright background, as in the config.
    memory : float, default=1200.
        How far back it looks, in seconds. Slow changes of the lighting
        are followed in about this time.
    """
    parts = 4

    def __init__(self, invert=True, memory=1200.):
        self.invert = invert
        self.memory = float(memory)
        self.blocks = []        # (when it started, picture)
        self.image = None
        self.last = -np.inf

    def learn(self, frame, now=None):
        now = time.time() if now is None else now
        self.last = now
        frame = np.asarray(frame)
        if self.blocks and self.blocks[-1][1].shape != frame.shape:
            self.blocks = []
        if not self.blocks or now - self.blocks[-1][0] > self.memory / self.parts:
            self.blocks = (self.blocks + [(now, frame.copy())])[-self.parts:]
        elif self.invert:
            np.maximum(self.blocks[-1][1], frame, out=self.blocks[-1][1])
        else:
            np.minimum(self.blocks[-1][1], frame, out=self.blocks[-1][1])
        pictures = [block[1] for block in self.blocks]
        if len(pictures) == 1:
            image = pictures[0].copy()
        elif self.invert:
            image = np.max(pictures, axis=0)
        else:
            image = np.min(pictures, axis=0)
        self.image = image

    def reset(self):
        self.blocks, self.image = [], None


class WingTracker():
    """Find the front edge of each wing stroke on a ring around the fly.

    The ring should cross both wings and stay clear of the body. Where
    the wings pass, the picture is a little darker than without the
    fly (a little brighter, for a bright fly). On each side, going from
    the head towards the tail, the first lasting step in that
    difference is the front edge of the stroke.

    A long exposure blurs a whole wingbeat into a wedge, and its front
    edge is the stroke amplitude in every frame. A short exposure shows
    the wing wherever it was, so the amplitude is how far forwards the
    edge came during the last wingbeats: the window. Both are the same
    measurement here, with a window of one frame or of several.

    The amplitudes are angles from the tail to the front edge, so a
    wing that reaches further forwards has a larger one. With hinges,
    they are angles about the hinge of each wing: the place where the
    edge crosses the ring is put into the frame of the fly (from its
    center of mass, with the head up, as in the subjective view of the
    display) and seen from the hinge. That is the angle of the wing
    itself, and it does not change when the fly shifts on its pivot.
    Without hinges they are angles about the center of the ring, in
    which a change of the stroke shows as about two thirds of what it
    is.

    Left and right are those of the fly as the video display shows it,
    seen from below: the left wing is on the side of larger angles in
    the picture. A fly turns away from the wing with the larger
    stroke, so left - right is positive when it steers to its right,
    which is towards smaller headings in the data file (and larger
    ones in the display).

    Parameters
    ----------
    xs, ys : np.ndarray
        The coordinates of every pixel from the center of the frame.
    radius : float
        The radius of the ring, in pixels (wing_r in the config file).
    framerate : float
        Frames a second of the camera.
    invert : bool, default=True
        True for a dark fly on a bright background.
    window : float, default=.01
        The time over which the furthest forward edge is kept, in
        seconds: about two wingbeats. It is never less than one frame.
    thickness : float, default=9
        The width of the ring, in pixels.
    search : (float, float), default=(15, 140)
        Where an edge can be, in degrees from the head.
    width : int, default=12
        The edge is the place where the mean of this many degrees
        behind it most exceeds that of this many in front.
    despeckle : int, default=7
        Things narrower than about half of this (degrees), like a leg
        or a bristle, are taken out first.
    min_contrast : float, default=.025
        The least step that counts, as a part of the background
        brightness. Less than this and there is no edge (nan), as when
        the fly is not flying.
    solid : float, default=.5
        A step up to more than this is the body or a leg and not a
        wing, which lets most of the light through.
    jump : float, default=25.
        An edge this many degrees from the recent ones is left out,
        unless it stays there.
    hinges : ((x, y), (x, y)), default=None
        The hinge of the left and of the right wing (see set_hinges).
        None for angles about the center of the ring.
    """

    def __init__(self, xs, ys, radius, framerate, invert=True, window=.01, thickness=9.,
                 search=(15, 140), width=12, despeckle=7, min_contrast=.025, solid=.5, jump=25.,
                 hinges=None):
        xs, ys = np.asarray(xs), np.asarray(ys)
        self.shape = xs.shape
        self.radius, self.thickness = float(radius), float(thickness)
        dist = np.hypot(xs, ys)
        inds = np.where(np.abs(dist - radius) <= thickness / 2.)
        # the pixels in the order of their angle in the picture, one bin a degree
        bins = np.floor(np.degrees(np.arctan2(ys[inds], xs[inds])) % 360).astype(int)
        order = np.argsort(bins, kind='stable')
        self.rows, self.cols = inds[0][order], inds[1][order]
        counts = np.bincount(bins, minlength=360)
        self.missing = counts == 0       # a ring that leaves the frame
        self.counts = np.maximum(counts, 1)
        self.starts = np.minimum(np.concatenate([[0], np.cumsum(counts)[:-1]]), max(len(order) - 1, 0))
        self.usable = len(order) > 0
        self.invert = invert
        self.framerate = float(framerate)
        self.set_window(window)
        self.search = (int(search[0]), int(search[1]))
        self.width, self.despeckle = int(width), int(despeckle)
        self.min_contrast, self.solid, self.jump = min_contrast, solid, jump
        self.background = None
        self.hinges = None
        self.reset()
        self.set_hinges(hinges)

    def set_window(self, window):
        self.window = float(window)
        self.frames = max(int(round(self.window * self.framerate)), 1)

    def set_hinges(self, hinges=None):
        """Measure the strokes about the wing hinges, or about the center.

        Parameters
        ----------
        hinges : ((x, y), (x, y)) or None
            The hinge of the left and of the right wing, in pixels in
            the frame of the fly: from its center of mass (from the
            center of the picture when update gets no centers), with x
            towards its left wing and y towards its head. These are
            the wing hinge markers of the video display, which shows
            that frame in its subjective view (there the left wing is
            on the right). None for angles about the center of the
            ring.
        """
        if hinges is not None:
            hinges = np.asarray(hinges, dtype=float).reshape(2, 2)
            if not np.all(np.isfinite(hinges)):
                hinges = None
        changed = (hinges is None) != (self.hinges is None) or (
            hinges is not None and not np.array_equal(hinges, self.hinges))
        self.hinges = hinges
        if changed:
            # the amplitudes are other numbers now
            self.recent = [[], []]
            self.kept = [[], []]
            self.misses = [0, 0]

    def about_hinges(self, edges, headings, centers=None):
        """The stroke amplitudes for the edges that were found.

        Parameters
        ----------
        edges : np.ndarray, shape (n, 2)
            Degrees from the head to each edge, about the center of
            the ring (see edges).
        headings : np.ndarray, shape (n,)
            The headings that they were found with (radians).
        centers : np.ndarray, shape (n, 2), default=None
            The center of mass of the fly in each frame: x and y in
            the picture, from its center. None for the center itself.

        Returns
        -------
        amplitudes : np.ndarray, shape (n, 2)
            Degrees from the tail to the edge of the left and of the
            right wing, about its hinge (about the center of the ring
            when there are no hinges).
        """
        edges = np.asarray(edges, dtype=float)
        amps = 180. - edges
        if self.hinges is None or len(edges) == 0:
            return amps
        if centers is None:
            centers = np.zeros((len(edges), 2))
        else:
            centers = np.asarray(centers, dtype=float)
            centers = np.where(np.isfinite(centers), centers, 0.)
        # the head is a quarter turn further in the picture than the heading
        head = np.asarray(headings, dtype=float) + np.pi / 2
        cos, sin = np.cos(head), np.sin(head)
        for side, sign in enumerate((1, -1)):
            # where the edge crosses the ring, from the center of mass
            ang = head + sign * np.radians(edges[:, side])
            xs = self.radius * np.cos(ang) - centers[:, 0]
            ys = self.radius * np.sin(ang) - centers[:, 1]
            # in the frame of the fly: towards the head, and towards the
            # left wing (the side of larger angles in the picture)
            along = xs * cos + ys * sin
            left = ys * cos - xs * sin
            ang = np.degrees(np.arctan2(along - self.hinges[side, 1], left - self.hinges[side, 0]))
            amp = ang + 90. if side == 0 else 270. - ang
            amps[:, side] = (amp + 90.) % 360. - 90.
        return amps

    def reset(self):
        """Forget the wings (not the background), as when a test starts."""
        self.level = [0., 0.]           # the usual size of the step, each side
        self.recent = [[], []]          # the last edges that were kept
        self.misses = [0, 0]
        self.kept = [[], []]            # the amplitudes within the window
        self.last_heading = np.nan
        self.amplitudes = np.array([np.nan, np.nan])

    def profile(self, frames):
        """The mean brightness in each degree of the ring, for each frame."""
        vals = np.asarray(frames)[:, self.rows, self.cols].astype('float32')
        return np.add.reduceat(vals, self.starts, axis=1) / self.counts

    def set_background(self, image):
        """Use a picture without the fly (see Backdrop)."""
        if image is None or image.shape != self.shape or not self.usable:
            return
        self.background = self.profile(image[None])[0]

    def edges(self, frames, headings):
        """The angle from the head to the front edge of each stroke.

        Parameters
        ----------
        frames : np.ndarray, shape (n, height, width)
        headings : np.ndarray, shape (n,)
            The heading in each frame (radians), as update_heading
            measures it: the head is at a quarter turn more than this
            in the picture.

        Returns
        -------
        edges : np.ndarray, shape (n, 2)
            Degrees from the head to the edge, first on the side of
            larger angles in the picture and then on the other, or nan.
        """
        out = np.full((len(frames), 2), np.nan)
        if not self.usable:
            return out
        prof = self.profile(frames)
        if self.background is None:
            # nothing was learned yet: these frames are all there is to go by
            self.background = prof.max(axis=0) if self.invert else prof.min(axis=0)
        if self.invert:
            loss = 1. - prof / np.maximum(self.background, 1.)
        else:
            loss = (prof - self.background) / np.maximum(255. - self.background, 1.)
        np.clip(loss, 0, 1, out=loss)
        loss[:, self.missing] = 0
        if self.despeckle > 1:
            half = self.despeckle // 2
            wrapped = np.concatenate([loss[:, -half:], loss, loss[:, :half]], axis=1)
            # the middle one of each few neighbours (sorting is quicker than
            # numpy.median for windows this small)
            loss = np.sort(np.lib.stride_tricks.sliding_window_view(
                wrapped, 2 * half + 1, axis=1), axis=2)[:, :, half]
        w = self.width
        span = np.arange(self.search[0] - w, self.search[1] + w)
        k = np.arange(w, len(span) - w + 1)
        for num in range(len(frames)):
            if not np.isfinite(headings[num]):
                continue
            head = np.degrees(headings[num]) + 90.
            base = int(np.floor(head))
            frac = head - base
            for side, sign in enumerate((1, -1)):
                seg = loss[num, (base + sign * span + (sign < 0)) % 360]
                total = np.concatenate([[0.], np.cumsum(seg)])
                # the mean of the w values from each place on, less that of the w before it
                step = (total[k + w] - 2 * total[k] + total[k - w]) / w
                found = np.flatnonzero(step >= max(self.min_contrast, .5 * self.level[side]))
                if len(found) == 0:
                    self.level[side] *= .98
                    continue
                best = int(found[0])
                while best + 1 < len(step) and step[best + 1] >= step[best]:
                    best += 1
                place = k[best]
                before = (total[place] - total[place - w]) / w
                after = (total[place + w] - total[place]) / w
                if after > self.solid:
                    continue    # the body or a leg, and no wing in front of it
                self.level[side] += .05 * (step[best] - self.level[side])
                # where it passes half way, to a part of a degree
                half_way = (before + after) / 2.
                cross = place - .5
                for m in range(max(place - 4, 1), min(place + 4, len(seg))):
                    if seg[m - 1] < half_way <= seg[m]:
                        cross = m - 1 + (half_way - seg[m - 1]) / (seg[m] - seg[m - 1])
                        break
                # the bins start at whole degrees of the picture
                out[num, side] = span[0] + cross + ((.5 - frac) if sign > 0 else (frac - .5))
        return out

    def update(self, frames, headings, centers=None, average=True):
        """Measure the frames that came in since the last time.

        Parameters
        ----------
        frames : np.ndarray, shape (n, height, width)
        headings : np.ndarray, shape (n,)
            The heading of each frame as measured (radians, unwrapped),
            not smoothed: a smoothed heading lags in a fast turn, and
            twice that lag would show up in left - right.
        centers : np.ndarray, shape (n, 2), default=None
            The center of mass of the fly in each frame (x and y in
            the picture, from its center), which the hinges are given
            from. None for the center of the picture.
        average : bool, default=True
            Take each heading together with the one before it. False
            for frames that do not follow one another, as for a
            readout now and then.

        Returns
        -------
        amplitudes : np.ndarray, shape (n, 2)
            The stroke amplitude of the left and of the right wing in
            each frame, in radians, or nan where there is none.
        """
        headings = np.asarray(headings, dtype=float)
        # the mean of two headings takes out a flicker from one frame to the next
        before = np.append(self.last_heading, headings[:-1])
        refs = np.where(np.isfinite(before) & average, (headings + before) / 2., headings)
        if len(headings):
            self.last_heading = headings[-1]
        edges = self.edges(frames, refs)
        # as angles from the tail, about the hinges if there are any
        found = self.about_hinges(edges, refs, centers)
        out = np.full((len(edges), 2), np.nan)
        # the first side is that of larger angles in the picture: the left wing
        for col, side in ((0, 0), (1, 1)):
            kept, recent = self.kept[side], self.recent[side]
            for num, amp_now in enumerate(found[:, side]):
                # the furthest forwards that the edge came within the window
                kept.append(amp_now)
                del kept[:-self.frames]
                amp = max((val for val in kept if val == val), default=None)
                if amp is None:
                    continue
                # leave out one that is far from the recent ones, unless it stays there
                if (len(recent) >= 3 and abs(amp - sorted(recent)[len(recent) // 2]) > self.jump
                        and self.misses[side] < 5):
                    self.misses[side] += 1
                    continue
                if self.misses[side] >= 5:
                    recent.clear()
                self.misses[side] = 0
                recent.append(amp)
                del recent[:-9]
                out[num, col] = np.radians(amp)
        if len(out):
            self.amplitudes = out[-1]
        return out


class Kalman_Filter():
    '''
    2D Kalman filter, assuming constant acceleration.

    Use a 2D Kalman filter to return the estimated position of points given
    linear prediction of position assuming (1) fixed jerk, (2) gaussian
    jerk noise, and (3) gaussian measurement noise.

    Parameters
    ----------
    num_objects : int
        Number of objects to model as well to expect from detector.
    sampling_interval : float
        Sampling interval in seconds. Should equal (frame rate) ** -1.
    jerk : float
        Jerk is modeled as normally distributed. This is the mean.
    jerk_std : float
        Jerk distribution standard deviation.
    measurement_noise_x : float
        Variance of the x component of measurement noise.
    measurement_noise_y : float
        Variance of the y component of measurement noise.

    '''
    def __init__(self, num_objects, num_frames=None, sampling_interval=30**-1,
                 jerk=0, jerk_std=125,
                 measurement_noise_x=5, measurement_noise_y=5,
                 width=None, height=None):
        self.width = width
        self.height = height
        self.num_objects = num_objects
        self.num_frames = num_frames
        self.sampling_interval = sampling_interval
        self.dt = self.sampling_interval
        self.jerk = jerk
        self.jerk_std = jerk_std
        self.measurement_noise_x = measurement_noise_x
        self.measurement_noise_y = measurement_noise_y
        self.tkn_x, self.tkn_y = self.measurement_noise_x, self.measurement_noise_y
        # process error covariance matrix
        self.Ez = np.array(
            [[self.tkn_x, 0         ],
             [0,          self.tkn_y]])
        # measurement error covariance matrix (constant jerk)
        self.Ex = np.array(
            [[self.dt**6/36, 0,             self.dt**5/12, 0,             self.dt**4/6, 0           ],
             [0,             self.dt**6/36, 0,             self.dt**5/12, 0,            self.dt**4/6],
             [self.dt**5/12, 0,             self.dt**4/4,  0,             self.dt**3/2, 0           ],
             [0,             self.dt**5/12, 0,             self.dt**4/4,  0,            self.dt**3/2],
             [self.dt**4/6,  0,             self.dt**3/2,  0,             self.dt**2,   0           ],
             [0,             self.dt**4/6,  0,             self.dt**3/2,  0,            self.dt**2  ]])
        self.Ex *= self.jerk_std**2
        # set initial position variance
        self.P = np.copy(self.Ex)
        ## define update equations in 2D as matrices - a physics based model for predicting
        # object motion
        ## we expect objects to be at:
        # [state update matrix (position + velocity)] + [input control (acceleration)]
        self.state_update_matrix = np.array(
            [[1, 0, self.dt, 0,       self.dt**2/2, 0           ],
             [0, 1, 0,       self.dt, 0,            self.dt**2/2],
             [0, 0, 1,       0,       self.dt,      0           ],
             [0, 0, 0,       1,       0,            self.dt     ],
             [0, 0, 0,       0,       1,            0           ],
             [0, 0, 0,       0,       0,            1           ]])
        self.control_matrix = np.array(
            [self.dt**3/6, self.dt**3/6, self.dt**2/2, self.dt**2/2, self.dt, self.dt])
        # measurement function to predict next measurement
        self.measurement_function = np.array(
            [[1, 0, 0, 0, 0, 0],
             [0, 1, 0, 0, 0, 0]])
        self.A = self.state_update_matrix
        self.B = self.control_matrix
        self.C = self.measurement_function
        ## initialize result variables
        self.Q_local_measurement = []  # point detections
        ## initialize estimateion variables for two dimensions
        self.max_tracks = self.num_objects
        dimension = self.state_update_matrix.shape[0]
        self.Q_estimate = np.empty((dimension, self.max_tracks))
        self.Q_estimate.fill(np.nan)
        if self.num_frames is not None:
            self.Q_loc_estimateX = np.empty((self.num_frames, self.max_tracks))
            self.Q_loc_estimateX.fill(np.nan)
            self.Q_loc_estimateY = np.empty((self.num_frames, self.max_tracks))
            self.Q_loc_estimateY.fill(np.nan)
        else:
            self.Q_loc_estimateX = []
            self.Q_loc_estimateY = []
        self.num_tracks = self.num_objects
        self.num_detections = self.num_objects
        self.frame_num = 0

    def get_prediction(self):
        '''
        Get next predicted coordinates using current state and measurement information.

        Returns
        -------
        estimated points : ndarray
            approximated positions with shape.
        '''
        ## kalman filter
        # predict next state with last state and predicted motion
        self.Q_estimate = self.A @ self.Q_estimate + (self.B * self.jerk)[:, None]
        # predict next covariance
        self.P = self.A @ self.P @ self.A.T + self.Ex
        # Kalman Gain
        self.K = self.P @ self.C.T @ np.linalg.inv(self.C @ self.P @ self.C.T + self.Ez)
        ## now assign the detections to estimated track positions
        # make the distance (cost) matrix between all pairs; rows = tracks and
        # cols = detections
        self.estimate_points = self.Q_estimate[:2, :self.num_tracks]
        # np.clip(self.estimate_points[0], -self.height/2, self.height/2, out=self.estimate_points[0])
        # np.clip(self.estimate_points[1], -self.width/2, self.width/2, out=self.estimate_points[1])
        return self.estimate_points.T  # shape should be (num_objects, 2)
        # except:
        #     breakpoint()
        #     return np.array([np.nan, np.nan])


    def add_starting_points(self, points):
        assert points.shape == (self.num_objects, 2), print("input array should have "
                                                           "shape (num_objects X 2)")
        self.Q_estimate.fill(0)
        self.Q_estimate[:2] = points.T
        if self.num_frames is not None:
            self.Q_loc_estimateX[self.frame_num] = self.Q_estimate[0]
            self.Q_loc_estimateY[self.frame_num] = self.Q_estimate[1]
        else:
            self.Q_loc_estimateX.append(self.Q_estimate[0])
            self.Q_loc_estimateY.append(self.Q_estimate[1])
        self.frame_num += 1

    def add_measurement(self, points):
        ## detections matrix
        assert points.shape == (self.num_objects, 2), print("input array should have "
                                                           "shape (num_objects X 2)")
        self.Q_loc_meas = points
        # find nans, exclude from the distance matrix
        # no_nans_meas = np.isnan(self.Q_loc_meas[:, :self.num_tracks]) == False
        # no_nans_meas = no_nans_meas.max(1)
        # assigned_measurements = np.empty((self.num_tracks, 2))
        # assigned_measurements.fill(np.nan)
        # self.est_dist = scipy.spatial.distance_matrix(
        #     self.estimate_points.T,
        #     self.Q_loc_meas[:self.num_tracks][no_nans_meas])
        # use hungarian algorithm to find best pairings between estimations and measurements
        # if not np.any(np.isnan(self.est_dist)):
        # try:
        #     asgn = scipy.optimize.linear_sum_assignment(self.est_dist)
        # except:
        #     print(self.est_dist)
        # for num, val in zip(asgn[0], asgn[1]):
        #     assigned_measurements[num] = self.Q_loc_meas[no_nans_meas][val]
        # remove problematic cases
        # close_enough = self.est_dist[asgn] < 25
        # no_nans = np.logical_not(np.isnan(assigned_measurements)).max(1)
        # good_cases = np.logical_and(close_enough, no_nans)
        # if self.width is not None:
        #     in_bounds_x = np.logical_and(
        #         assigned_measurements.T[1] > 0,
        #         assigned_measurements.T[1] < self.width)
        # if self.height is not None:
        #     in_bounds_y = np.logical_and(
        #         assigned_measurements.T[0] > 0,
        #         assigned_measurements.T[0] < self.height)
        # good_cases = no_nans
        # good_cases = no_nans * in_bounds_x * in_bounds_y
        # apply assignemts to the update
        # for num, (good, val) in enumerate(zip(good_cases, assigned_measurements)):
        #     if good:
        #         self.Q_estimate[:, num] = self.Q_estimate[:, num] + self.K @ (
        #             val.T - self.C @ self.Q_estimate[:, num])
        #         self.track_strikes[num] = 0
        #     else:
        #         self.track_strikes[num] += 1
        #         self.Q_estimate[2:, num] = 0
        self.Q_estimate = self.Q_estimate + self.K @ (self.Q_loc_meas - self.C @ self.Q_estimate)
        # update covariance estimation
        self.P = (np.eye((self.K @ self.C).shape[0]) - self.K @ self.C) @ self.P
        ## store data
        if self.num_frames is not None:
            self.Q_loc_estimateX[self.frame_num] = self.Q_estimate[0]
            self.Q_loc_estimateY[self.frame_num] = self.Q_estimate[1]
        else:
            self.Q_loc_estimateX.append(self.Q_estimate[0])
            self.Q_loc_estimateY.append(self.Q_estimate[1])
        self.frame_num += 1

    def update_vals(self, **kwargs):
        """Allow for replacing parameters like jerk_std and noise estimates."""
        for key, val in kwargs.items():
            self.__setattr__(key, val)


class KalmanAngle(Kalman_Filter):
    """A special instance of the Kalman Filter for single object, 1D data."""
    def __init__(self, **kwargs):
        super().__init__(num_objects=1, measurement_noise_y=0, width=0, **kwargs)
        self.last_point = 0
        self.revolutions = 0
        self.record = []
        # print key parameters
        # print(f"jerk std={self.jerk_std}, noise std={self.measurement_noise_x}")

    def store(self, point):
        """Converts single point to appropriate shape for the 2D filter.

        Note: keep the point and last point variables in wrapped format and
        unwrap just for when adding the measurement.
        """
        point = np.copy(point)
        if point is np.nan:
            point = self.last_point
            self.last_point = np.copy(point)
        # store the point
        self.record += [point]
        # add 0 for second dimension to match original 2D filter
        point = np.array([point, 0])[np.newaxis]
        if self.frame_num == 0:
            self.add_starting_points(point)
        else:
            if 'K' not in dir(self):
                self.predict()
            self.add_measurement(point)

    def predict(self):
        self.last_prediction = self.get_prediction()[0, 0]
        # self.last_prediction %= 2*np.pi
        # if self.last_prediction >= np.pi:
        #     self.last_prediction -= 2*np.pi
        return self.last_prediction


class Camera():
    def __init__(self, camera=None, invert_rotations=True, kalman=True,
                 window=None, plot_stimulus=True, config_fn='video_player.config',
                 video_player_fn=None, com_correction=True,
                 saccade_trigger=True, acceleration_thresh=1000, wing_analysis=False):
        """Read from a BlackFly Camera via USB allowing GPIO triggers.


        Parameters
        ----------
        camera : PySpin.CameraBase, str, or None, default=None
            The Camera instance from which to capture frames. Note: To run this
            using a pre-recorded video, replace this with the path to the video,
            or with 'dummy' to track a synthetic fly ('dummy-saccades' for one
            that turns in saccades and has wings), or with 'auto' to use the
            first camera that PySpin finds. With None, nothing is set up until
            start or setup is called, so that making this object (as hc.py does)
            needs no hardware.
        invert_rotations : bool, default=True
            Whether to apply a 90 degree rotation of the video before
            displaying.
        kalman : bool, default=True
            Whether to apply a Kalman filter to the heading data.
        window : holocore.windows.Holocube_Window, default=None
            Option to provide a window instance for grabbing stimulus parameters
        plot_stimulus : bool, default=True
            Whether to add the stimulus to the border of the display.
        config_fn : str, default='video_player.config'
            Path to the config file used for configuring the video display.
            A default one is made if it does not exist.
        video_player_fn : str, default=None
            Path to the video player server file, by default the
            video_player_server.py next to this module.
        com_correction : bool, default=False
            Whether to apply a correction to the heading based on the center of
            mass of the stimulus.
        saccade_trigger : bool, default=True
            Whether to use the saccade trigger to start and stop recording.
        acceleration_thresh : float, default=1
            The threshold acceleration for detecting saccades.
        wing_analysis : bool, default=False
            Whether to measure the stroke amplitude of each wing (see
            WingTracker). It can be switched later with set_wing_analysis.
        """
        # import the camera and setup the GenICam nodemap for PySpin
        self.frame_num = 0
        self.frames_stored = 0
        self.buffer_start, self.buffer_stop = 0, 0
        self.buffer_ind = 0
        self.frames_to_process = []
        self.wing_analysis = wing_analysis
        # the tracker of the wing strokes and the picture without the fly
        # that it needs, while wing_analysis is on (see set_wing_analysis)
        self.wings = None
        self.backdrop = None
        self.wing_window = .01          # seconds (wing_window in the config, in ms)
        self.wing_thickness = 9.        # pixels (wing_thickness in the config)
        # the strokes are angles about the center of the wing ring, or
        # about the wing hinge markers of the display if this is set
        # (wing_about_hinges and [fly_markers] in the config)
        self.wing_about_hinges = False
        self.wing_hinges = None
        self.config_time = None         # when the config file had been saved, as it was last read
        self.measured_shift = None      # the center of mass that measure_heading found
        self.wing_left, self.wing_right = np.nan, np.nan
        # the angle of the head to the body and the heading from a pose
        # model, if one runs (holocore.pose_tracker.PoseThread sets them)
        self.pose = None
        self.head_angle, self.pose_heading = np.nan, np.nan
        # how fast the heading changes (radians a second), from the
        # headings of the last velocity_window seconds
        self.velocity_window = .025     # velocity_window in the config, in ms
        self.angular_velocity = 0.
        self.recent_headings = []
        self.saccade_trigger = saccade_trigger
        self.acceleration_thresh = acceleration_thresh
        self.speed_thresh = 0
        self.is_saccading = False
        self.com_correction = com_correction
        self.com_shift = [0, 0]
        self.kalman = kalman
        self.camera = None
        self.window = window
        self.plot_stimulus = plot_stimulus
        self.background = None
        self.background_image = None
        self.config_fn = os.path.abspath(config_fn)
        if video_player_fn is None:
            video_player_fn = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                           'video_player_server.py')
        self.video_player_fn = video_player_fn
        self.panels = []
        self.panel_names = []
        self.frame = None
        self.save_fn = None
        self.source = None
        self.dummy_heading_func = None
        # more arguments for the synthetic fly, like {'exposure': .001}
        self.dummy_options = {}
        # how fast a video file is handed out: None for 30 frames a second
        # as in magnocube, 'own' for the frame rate of the file, or a number
        self.video_rate = None
        # exposure, frame rate, gain and gamma of the camera, kept in a file
        # and set from the camera menu of the GUI (holocore.camera_settings)
        self.settings = camera_settings.CameraSettings(self)
        self.video_output_dict = None
        self.writer_failed = False
        self.last_update = 0
        # when each frame in the buffer arrived, and the record of the
        # stored frames and of the events of the experiment (see log_frames)
        self.buffer_times = None
        self.reset_frame_log()
        # a function that takes what the video display would get, for a
        # display that is not the video_player_server (see attach_display)
        self.display_sink = None
        # set while a recording is played back (holocore.playback): then the
        # headings come from the data file and nothing is captured or stored
        self.playback = None
        # track whether the camera is currently capturing, storing, and playing
        self.capturing = False
        self.storing = False
        self.playing = False
        self.dummy = False
        # set default heading parameter
        self.heading = np.nan
        self.heading_smooth = np.nan
        self.north = 0
        self.offset = 0
        self.headings = []
        self.headings_unwrapped = []
        if self.kalman:
            self.headings_smooth = []
        else:
            self.headings_smooth = None
        # set whether to invert the rotations
        self.invert_rotations = invert_rotations
        self.gain = 1
        self.offset = 0
        # as in magnocube, a camera or video given here is set up right away
        if camera is not None:
            self.setup(camera)

    def setup(self, camera='auto'):
        """Connect to the source of the frames and get ready to track.

        Parameters
        ----------
        camera : PySpin.CameraBase or str, default='auto'
            'auto' (or None) for the first camera that PySpin finds, 'dummy'
            for a synthetic fly, the path to a video file, or a PySpin camera.
            'none' for a rig without a camera, like a phone that is the
            display of a fly that is held still: a synthetic fly that does
            not turn, at a few frames a second, stands in for it, so that
            whatever asks the camera for something still gets an answer,
            and `absent` is set, by which holocore.build knows to leave
            the heading out of the experiment.
        """
        if self.capturing:
            self.capture_stop()
        self.absent = isinstance(camera, str) and camera == 'none'
        if camera is None or (isinstance(camera, str) and camera == 'auto'):
            if not pyspin_loaded:
                raise RuntimeError(
                    "PySpin is not installed, so there is no camera to read. "
                    "Use 'dummy' or the path to a video to run without one.")
            cameras = get_camera_list()
            if len(cameras) == 0:
                raise RuntimeError(
                    "PySpin found no cameras. "
                    "Use 'dummy' or the path to a video to run without one.")
            camera = cameras[0]
        self.camera = camera
        self.dummy = False
        if 'dummy_fn' in dir(self):
            del self.dummy_fn
        # the tracking parameters come from the config file
        if not os.path.exists(self.config_fn):
            write_default_config(self.config_fn)
        if isinstance(self.camera, str):
            self.source = self.camera
            self.dummy_setup()
        elif pyspin_loaded:
            self.source = 'camera'
            if isinstance(self.camera, PySpin.PySpin.CameraPtr):
                self.camera.Init()
                self.nodemap = self.camera.GetNodeMap()
                # set the acquisition mode to continuous
                acquisition_mode = PySpin.CEnumerationPtr(
                    self.nodemap.GetNode('AcquisitionMode'))
                ## check if acuisition mode node is writable
                is_writable = (PySpin.IsAvailable(acquisition_mode) and
                            PySpin.IsWritable(acquisition_mode))
                assert is_writable, "Unable to write node acquisition mode. Aborting..."
                ## check if continuous mode node is readable
                node_continuous = acquisition_mode.GetEntryByName('Continuous')
                is_readable = (PySpin.IsAvailable(node_continuous) and
                            PySpin.IsReadable(node_continuous))
                assert is_readable, "Unable to read node for continuous mode. Aborting..."
                ## set the acquisition mode
                continuous_val = node_continuous.GetValue()
                acquisition_mode.SetIntValue(continuous_val)
                # print('Acquisition mode set to continuous...')
                # exposure, frame rate and so on as they were last set from
                # the camera menu, while everything can still be written
                try:
                    self.settings.connect()
                    self.settings.apply_saved()
                except Exception as err:
                    print(f"the stored camera settings were not set: {err!r}")
                # now arm the camera
                self.arm()
        if self.camera is not None or self.dummy:
            # if the camera is loaded
            self.get_video_params()
            # get camera information
            self.camera_info()
            # load the ring analysis parameters
            self.import_config()
            # setup the kalman filter
            if self.kalman:
                self.kalman_setup()

    def start(self, camera='auto', display=True, buffer_size=100):
        """Set up the camera, open the video display, and start capturing.

        This is the setup, display_start and capture_start of a magnocube
        run script in one call, like the start of the other hc objects.

        Parameters
        ----------
        camera : PySpin.CameraBase or str, default='auto'
            'auto' for the first camera that PySpin finds, 'dummy' for a
            synthetic fly, the path to a video file, or a PySpin camera.
        display : bool, default=True
            Whether to open the live video display (needs PyQt5 and pyqtgraph).
        buffer_size : int, default=100
            The number of frames in the buffer between capturing and tracking.
        """
        self.setup(camera)
        if display:
            self.display_start()
        self.capture_start(buffer_size=buffer_size)

    def get_source_name(self):
        """What the frames come from: 'camera', 'dummy', or the path to a video."""
        return self.source

    def dummy_setup(self):
        if 'dummy_fn' not in dir(self):
            self.dummy_fn = copy.copy(self.camera)
        self.dummy = True
        self.camera = None
        if 'video' in dir(self):
            self.video.close()
        if self.dummy_fn in ('dummy', 'dummy-saccades', 'none'):
            # a synthetic fly, sized to the rings in the config file
            info = configparser.ConfigParser()
            info.read(self.config_fn)
            inner_r = info.getfloat('video_parameters', 'inner_r', fallback=82)
            outer_r = info.getfloat('video_parameters', 'outer_r', fallback=128)
            options = dict(self.dummy_options)
            # for trying things out: HOLOCUBE_DUMMY={"exposure": 0.001}
            if os.environ.get('HOLOCUBE_DUMMY'):
                options.update(json.loads(os.environ['HOLOCUBE_DUMMY']))
            bias = options.pop('wing_bias', None)
            if self.dummy_fn == 'dummy-saccades':
                # it turns in saccades, with wings that show them coming
                options.setdefault('saccades', True)
            if self.wing_analysis:
                options.setdefault('wings', True)
            # its wings turn about the hinge markers, like the tracking has it
            hinges = self.read_hinges(info)
            if hinges is not None and info.get('video_parameters', 'wing_about_hinges', fallback='False') == 'True':
                options.setdefault('hinges', hinges)
                options.setdefault('hinges_about', 'mass' if self.com_correction else 'center')
            heading_func = self.dummy_heading_func
            if self.dummy_fn == 'none':
                # no camera: a fly that faces straight ahead, at next to no cost
                options.setdefault('framerate', 5.)
                options.update(noise=0., saccades=False)
                heading_func = lambda seconds: 0.
            self.video = SyntheticFly(inner_r=inner_r, outer_r=outer_r,
                                      heading_func=heading_func, **options)
            if bias is not None:
                self.video.wing_bias = float(bias)
        else:
            # load the video one frame at a time
            self.video = FFmpegReader(self.dummy_fn)
            if self.video_rate is not None:
                own = str(self.video_rate) == 'own'
                self.video.playback_fps = float(self.video.inputfps if own else self.video_rate)
        # the settings of the synthetic fly, as they were last set
        self.settings.connect()
        self.settings.apply_saved()
        self.framerate = float(self.video.inputfps)
        self.save_fn = None


    def kalman_setup(self):
        self.kalman_filter = KalmanAngle(jerk_std=self.kalman_jerk_std, measurement_noise_x=self.kalman_noise)

    def change_while_stopped(self, change):
        """Make a change to the camera that it does not take while it
        streams, like a new frame rate: stop capturing, change, start
        again, and set the tracking up for the new frame rate.

        Parameters
        ----------
        change : function
            What to do while the camera is stopped. It takes nothing.
        """
        assert not self.storing, "the camera is not stopped while a test is recorded"
        was_capturing = self.capturing
        size = len(self.buffer) if was_capturing else 100
        if was_capturing:
            self.capture_stop()
        streaming = not self.dummy and self.is_armed()
        if streaming:
            self.disarm()
        try:
            change()
        finally:
            if streaming:
                self.arm()
            if self.dummy:
                self.framerate = float(self.video.inputfps)
            else:
                self.camera_info()
            # the tracking counts in frames: the windows of the wing strokes
            # and of the angular velocity, and the Kalman filter
            self.recent_headings = []
            if 'img_dists' in dir(self) and 'wing_r' in dir(self):
                self.wing_setup()
            if self.kalman and 'kalman_jerk_std' in dir(self):
                self.kalman_setup()
            if was_capturing:
                self.capture_start(buffer_size=size)

    def set_wing_analysis(self, on=True):
        """Start or stop measuring the wing strokes.

        The ring that they are measured on has the radius wing_r of the
        config file. The newest amplitudes are in wing_left and
        wing_right (radians, nan when there is none), and their
        difference in get_wing_diff.
        """
        self.wing_analysis = bool(on)
        if 'img_dists' in dir(self) and 'wing_r' in dir(self):
            self.wing_setup()

    def wing_setup(self):
        """Make the wing tracker for the ring in the config file, or keep
        the one there is if nothing about it changed."""
        if not self.wing_analysis:
            self.wings = None
            self.wing_left, self.wing_right = np.nan, np.nan
            return
        framerate = float(getattr(self, 'framerate', 60.))
        old = self.wings
        if (old is None or old.radius != float(self.wing_r) or old.invert != self.invert
                or old.framerate != framerate or old.shape != tuple(self.img_dists.shape)
                or old.thickness != float(self.wing_thickness)):
            self.wings = WingTracker(as_numpy(self.img_xs), as_numpy(self.img_ys), self.wing_r,
                                     framerate, invert=self.invert, window=self.wing_window,
                                     thickness=self.wing_thickness)
            if self.backdrop is None or self.backdrop.invert != self.invert:
                self.backdrop = Backdrop(invert=self.invert)
            self.wings.set_background(self.backdrop.image)
        else:
            old.set_window(self.wing_window)
        self.wings.set_hinges(self.wing_hinges if self.wing_about_hinges else None)

    def read_hinges(self, info):
        """The wing hinge markers in a config that was read: the left one
        and the right one, each x and y in the frame of the fly (see
        WingTracker.set_hinges). None if they are not both there."""
        try:
            return tuple(tuple(float(val) for val in info['fly_markers'][f'wing_hinge_{side}'].split(','))[:2]
                         for side in ('left', 'right'))
        except (KeyError, ValueError):
            return None

    def get_wing_diff(self):
        """Left less right stroke amplitude (radians): positive when the
        fly steers to its right, which is towards smaller headings.
        nan without both wings."""
        return self.wing_left - self.wing_right

    def get_wing_sum(self):
        """Left plus right stroke amplitude (radians)."""
        return self.wing_left + self.wing_right

    def update_velocity(self, headings):
        """Work out how fast the fly turns from the newest headings.

        It is the slope of a line through the headings of the last
        velocity_window seconds (at least three frames), which is less
        thrown by one odd frame than the difference of two.
        """
        recent = self.recent_headings
        recent.extend(float(val) for val in headings)
        framerate = float(getattr(self, 'framerate', 60.))
        keep = max(int(round(self.velocity_window * framerate)) + 1, 3)
        del recent[:-keep]
        vals = np.array(recent)
        ok = np.isfinite(vals)
        if ok.sum() < 3:
            self.angular_velocity = 0.
            return
        xs = np.arange(len(vals))[ok] - np.arange(len(vals))[ok].mean()
        ys = vals[ok] - vals[ok].mean()
        self.angular_velocity = float((xs * ys).sum() / (xs * xs).sum() * framerate)

    def close(self, timeout=100):
        if "save_thread" in dir(self):
            if self.save_thread.is_alive():
                self.save_thread.join(timeout)
        # finish any video that is still being stored
        if self.storing:
            try:
                self.storing_stop()
            except Exception as err:
                print(f"problem while closing the video file: {err}")
        if getattr(self, 'pose', None) is not None:
            self.pose.stop()
            self.pose = None
        if "capturing" in dir(self):
            if self.capturing:
                self.capture_stop()
        if "video_player" in dir(self):
            self.display_stop()
        if self.is_armed():
            self.disarm()
        if 'video' in dir(self):
            self.video.close()
        # let go of the camera. this can be called more than once
        self.camera = None

    def camera_info(self):
        """Use PySpin to get camera device information"""
        if not self.dummy:
            self.nodemap_device = self.camera.GetTLDeviceNodeMap()
            # get device information node
            self.device_info_node = PySpin.CCategoryPtr(
                self.nodemap_device.GetNode('DeviceInformation'))
            # assume that the device info is available and readable
            is_readable = (PySpin.IsAvailable(self.device_info_node)
                        and PySpin.IsReadable(self.device_info_node))
            assert is_readable, "Device control information not available"
            # print key information about the camera
            features = self.device_info_node.GetFeatures()
            # print("\nDevice Information:")
            # for feature in features:
            #     node_feature = PySpin.CValuePtr(feature)
            #     if PySpin.IsReadable(node_feature):
            #         print(f"{node_feature.GetName()}: {node_feature.ToString()}")
            # get the framerate from the camera settings
            node_acquisition_framerate = PySpin.CFloatPtr(self.nodemap.GetNode('AcquisitionFrameRate'))
            is_readable = (PySpin.IsAvailable(node_acquisition_framerate) and
                        PySpin.IsReadable(node_acquisition_framerate))
            assert is_readable, "Unable to get camera framerate"
            self.framerate = node_acquisition_framerate.GetValue()
        print(f"fps = {self.framerate}")

    def get_video_params(self):
        """Grab important parameters of the video."""
        # get frame data by capturing one frame
        if self.camera is None:
            self.first_frame = self.video.__next__()
            if self.first_frame.ndim > 2:
                self.first_frame[..., 0]
        else:
            self.first_frame = self.grab_frames()[0]
        # check the frame shape
        self.shape = self.first_frame.shape
        # self.frame = mp.Array('i', self.first_frame.flatten())
        self.frame = np.copy(self.first_frame)
        self.height, self.width = self.first_frame.shape[:2]
        # use the inner and outer radii to get the ring indices
        self.img_xs = np.arange(self.width) - self.width/2
        self.img_ys = np.arange(self.height) - self.height/2
        self.img_xs, self.img_ys = np.meshgrid(self.img_xs, self.img_ys)
        # convert to cupy arrays
        self.img_xs, self.img_ys = cp.array(self.img_xs), cp.array(self.img_ys)
        self.img_coords = cp.array([self.img_xs, self.img_ys]).transpose(1, 2, 0)
        self.img_dists = cp.array(cp.sqrt(self.img_xs**2 + self.img_ys**2))
        # make a circular inclusion mask to get the img_coords within the biggest fitting circle
        self.img_within_circle = self.img_dists < min(self.width, self.height)/2
        # self.img_angs = np.arctan2(self.img_ys, self.img_xs)

    def arm(self):
        """Arm the camera for frame acquisition."""
        # start acquiring frames
        self.camera.BeginAcquisition()

    def is_armed(self):
        if self.camera is None:
            return False
        else:
            return self.camera.IsStreaming()

    def disarm(self):
        """Disarm and release the camera."""
        # stop acquiring frames
        self.camera.EndAcquisition()

    def grab_frames(self, num_frames=1, timeout=1000):
        """Simply grab a number of frames from the camera."""
        if not self.dummy:
            assert self.is_armed(), ("The camera is not armed. Try running "
                                    + "{self.arm} first.")
        # check if there are any capturing threads
        if self.capturing:
            self.capture_stop()
        # make an empty buffer to store all of the frames
        # self.buffer = np.zeros((num_frames, self.width, self.height))
        self.buffer = []
        for num in range(num_frames):
            # retrieve the latest
            frame = self.camera.GetNextImage(timeout).GetNDArray()
            self.buffer += [frame]
        # concatenate the buffer into an ndarray
        self.buffer = cp.array(self.buffer)
        return self.buffer

    def capture(self, timeout=1000):
        """Simple loop for collecing frames. Alternative using list append."""
        # until stop signal, capture frames in the buffer
        self.frame_num = 0
        self.buffer_start, self.buffer_stop = 0, 0
        # figure out the frame-to-data interval
        frame_ratio = self.framerate // 120.
        # when the next frame of a dummy camera is due
        next_time = time.perf_counter()
        while self.capturing:
            # retrieve the next frame
            if self.dummy:
                # for i in range(3):
                #     try:
                #         frame = self.video.__next__()
                #     except:
                #         pass
                try:
                    frame = self.video.__next__()
                except:
                    self.clear_headings()
                    self.reset_display()
                    self.reset_data()
                    self.dummy_setup()
                    self.vid_frame_num = 0
                    frame = self.video.__next__()
                # Hand the frames out at the playback rate, by the clock.
                # magnocube slept a whole frame period after each frame,
                # which runs slow by the time it takes to make the frame,
                # and by much more whenever the sleep overshoots (on
                # Windows that can halve the frame rate).
                period = 1.0 / self.video.playback_fps
                next_time += period
                delay = next_time - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                elif delay < -max(4 * period, .05):
                    # too far behind to catch up, so count again from now.
                    # A sleep on Windows can overshoot by 10 ms or more: at
                    # 200 frames a second that is two frames, which are made
                    # up for by handing out the next ones without a wait
                    next_time = time.perf_counter()
            else:
                # self.frame = self.camera.GetNextImage(timeout).GetData().reshape((self.height, self.width))
                # instead, grab the raw data and convert into
                frame = self.camera.GetNextImage(200).GetNDArray()
            # when this frame arrived
            self.buffer_times[self.buffer_stop % len(self.buffer)] = provenance.clock()
            # convert to cupy array if not
            if not isinstance(frame, cp.ndarray):
                frame = cp.array(frame)
            if frame.ndim > 2:
                self.frame = frame[..., 0]
            else:
                self.frame = frame
            # store
            self.buffer[self.buffer_stop % len(self.buffer)] = self.frame
            # in one step, so update_heading never sees an index off the end
            self.buffer_stop = (self.buffer_stop + 1) % len(self.buffer)
            # ten times a second, add to the picture without the fly
            backdrop = self.backdrop
            if self.wing_analysis and backdrop is not None:
                now = time.time()
                if now - backdrop.last >= .1:
                    backdrop.learn(as_numpy(self.frame), now)
                    wings = self.wings
                    if wings is not None:
                        wings.set_background(backdrop.image)
            # for dummy videos, call update_heading normally if the video isn't being stored
            # if self.dummy and not self.storing and self.vid_frame_num % frame_ratio == 0:
            #     self.update_heading()

    def capture_start(self, buffer_size=100):
        """Begin capturing, processing, and storing frames in a Thread.

        Note: uses CUDA to speed up the frame capture process.
        """
        assert self.camera is not None or self.dummy, (
            "There is no camera yet. Try running start or setup first.")
        self.frames = Queue()
        # make an array buffer to temporarily store frames
        # self.buffer = np.zeros((buffer_size, self.height, self.width), dtype='uint8')
        # make a CUDA array buffer to temporarily store frames
        self.buffer = cp.zeros((buffer_size, self.height, self.width), dtype='uint8')
        self.buffer_times = np.zeros(buffer_size, dtype=float)
        # self.buffer = cuda.to_device(np.zeros((buffer_size, self.height, self.width), dtype='uint8'))
        # self.buffer_ind = 0
        self.buffer_start = 0
        self.buffer_stop = 0
        # self.img_coords = np.repeat(self.img_coords[np.newaxis], buffer_size, axis=0)
        if not self.dummy:
            # assume the camera is armed
            assert self.is_armed(), ("The camera is not armed. Try running "
                                    + "{self.arm} first.")
        # stop thread if still running and delete buffer
        if self.capturing:
            self.capture_stop()
        # we can stop the capture loop by setting self.capturing to False
        self.capturing = True
        self.storing = False
        # before capturing, update the ring parameters
        self.import_config()
        if self.dummy:
            # grab several frames to test the update_heading function
            for rep in range(8):
                self.vid_frame_num = 0
                self.frame = self.video.__next__()
                if self.frame.ndim > 2:
                    self.frame = self.frame[..., 0]
                assert self.buffer_stop < len(self.buffer), "Buffer is too small to store frames at this framerate"
                cp.copyto(self.buffer[self.buffer_stop], cp.array(self.frame))
                self.buffer_times[self.buffer_stop] = provenance.clock()
                # self.buffer[self.buffer_stop] = self.frame
                self.buffer_stop += 1
            self.playing = True
            self.update_heading()
        # start a thread to update the video frame
        self.capture_thread = threading.Thread(
            target=self.capture, daemon=True)
        # start the thread
        self.capture_thread.start()


    def storing_start(self, duration=-1, dirname="./", save_fn=None, capture_online=True):
        if self.playback is not None:
            return
        self.frames = Queue()
        self.frame_num = 0
        self.frames_stored = 0
        self.headings = []
        self.headings_smooth = []
        self.headings_unwrapped = []
        self.heading_smooth = self.heading
        self.reset_frame_log()
        self.mark_event('EXP_START')
        self.storing = True
        # import the gui-set configuration before storing frames
        self.import_config()
        # if not self.dummy and self.capturing:
        if self.capturing:
            if save_fn is None:
                save_fn = f"{timestamp()}.mp4"
                save_fn = os.path.join(dirname, save_fn)
            self.save_fn = save_fn
            # the video is sealed with the data when the experiment ends
            provenance.recorder.add_output(save_fn, 'video')
            if capture_online:
                self.writer_failed = False
                # without a GPU, encode on the CPU
                input_dict = {'-r': str(round(self.framerate))}
                output_dict = {'-r': str(round(self.framerate)), '-c:v': 'libx264', '-preset': 'veryfast', '-crf': '18', '-pix_fmt': 'yuv444p'}
                if cupy_loaded:
                    input_dict = {'-r': str(round(self.framerate)), '-hwaccel': 'cuda', '-hwaccel_output_format': 'cuda'}
                    output_dict = {'-r': str(round(self.framerate)), '-c:v': 'h264_nvenc', '-preset':'slow', '-vf':'hue=s=0'}
                    # output_dict = {'-r': str(round(self.framerate)), '-c:v': 'h264_nvenc', '-preset':'p7', '-vf':'hue=s=0'}
                    # output_dict = {'-r': str(round(self.framerate)), '-c:v': 'h264_nvenc', '-preset':'lossless', '-vf':'hue=s=0'}
                # set video_output_dict to use other ffmpeg output options
                if self.video_output_dict is not None:
                    output_dict = self.video_output_dict
                self.video_writer = FFmpegWriter(save_fn, inputdict=input_dict, outputdict=output_dict)
                self.storing_thread = threading.Thread(target=self.store_frames, daemon=True)
                self.storing_thread.start()
            else:
                self.frames = []
            if duration > 0 and save_fn is not None:
                time.sleep(duration)
                self.storing_stop()
        self.reset_display()
        self.reset_data()

    def get_save_fn(self):
        if self.playback is not None:
            return self.playback.video_fn
        return self.save_fn

    def store_frames(self):
        """A thread to send frames to the ffmpeg writer"""
        print("start storing frames")
        while self.storing:
            self.store_frame()
            time.sleep(.0001)

    def store_frame(self):
        """Store the next frame."""
        if self.frames_stored < self.frame_num:
            # don't wait forever for a frame that another thread already took
            try:
                frames = self.frames.get(timeout=.1)
            except Empty:
                return
            frame = frames.reshape(self.height, self.width)
            frame = frame.astype('uint8')
            if cupy_loaded:
                frame = cp.asnumpy(frame)
            try:
                self.video_writer.writeFrame(frame)
            except Exception as err:
                # keep emptying the queue even if ffmpeg stopped
                if not self.writer_failed:
                    print(f"problem writing frames to {self.save_fn}: {err}")
                self.writer_failed = True
            self.frames_stored += 1

    def storing_stop(self):
        if self.playback is not None:
            return
        self.storing = False
        if 'storing_thread' in dir(self):
            # cancel = False
            # resp = input("press <c> to cancel recording or do nothing to continue: ")
            # if resp == 'c':
            #     cancel = True
            # if not cancel:
            # let the storing thread finish its frame, then store the rest here
            if self.storing_thread.is_alive() and self.storing_thread is not threading.current_thread():
                self.storing_thread.join(5)
            while self.frames_stored < self.frame_num:
                if not isinstance(self.frames, Queue) or self.frames.empty():
                    break
                self.store_frame()
                print_progress(self.frames_stored, self.frame_num)
#        if "save_fn" in dir(self) and not self.dummy:
        if "save_fn" in dir(self):
            if 'video_writer' in dir(self):
                self.video_writer.close()
                del self.video_writer
                print(f"{self.frames_stored} frames saved in {self.save_fn}")
            elif not isinstance(self.frames, Queue):
                self.save_frames(self.save_fn)
                # self.frames = np.array(self.frames, dtype=)
                # io.vwrite(self.save_fn, self.frames,
                #     inputdict = {'-r': str(int(round(self.framerate)))},
                #     outputdict = {'-r': str(int(round(self.framerate)))})
                self.frames_stored = len(self.frames)
                # self.storing_thread = threading.Thread(target=self.store_frames)
                # self.storing_thread.start()
            # if cancel:
            #     if self.frames_stored > 0:
            #         self.video_writer.close()
            #     os.remove(self.save_fn)
        # elif 'video_writer' in dir(self) and cancel:
        #     try:
        #         self.video_writer.close()
        #     except:
        #         pass
            # os.remove(self.save_fn)
        # assume the camera has frames stored
        # assert len(self.frames) > 0, ("No frames stored! First try running "
        #                               +f"{self.storing_start}")
        # if save_fn is not None:
        #     # make a Thread to save the files in parallel
        #     self.save_thread = threading.Thread(
        #         target=self.save_frames, kwargs={'new_fn': save_fn})
        #     self.save_thread.start()
        self.reset_data()

    def capture_stop(self, save_fn=None):
        """Stop capturing frames and store the file."""
        # assume the camera currently capturing frames
        assert self.capturing, ("No capture thread to stop! First try running "
                                +f"{self.capture_start}")
        # stop the thread by setting the signal, self.capturing, to False
        self.capturing = False
        self.capture_thread.join(1000)
        # if the thread is still alive, there's a problem
        assert not self.capture_thread.is_alive(), "There was a problem closing the capture thread"

    def display_start(self):
        """Start the video_player_server.py subprocess to run in background."""
        self.frames = Queue()
        self.frame_num = 0
        self.frames_stored = 0
        self.headings = []
        self.headings_unwrapped = []
        self.revolution = 0
        self.headings_smooth = []
        self.heading_smooth = self.heading
        # make a dictionary to keep track of data to be PIPEd to the video player
        self.display_data = {'heading': [], 'heading_smooth': [], 'com_shift': [],
                             'wing_left': [], 'wing_right': [], 'head_angle': [],
                             'left_haltere': [], 'right_haltere': []}
        assert self.camera is not None or self.dummy, (
            "There is no camera yet. Try running start or setup first.")
        # start the player, with the same python that is running this. the
        # display is the centered square of the frame, so both sides are the height
        args = [sys.executable, self.video_player_fn, "-h", str(self.height),
                "-w", str(self.height), "-config_fn", str(self.config_fn),
                "-wingbeat", str(self.wing_analysis)]
        self.video_player = subprocess.Popen(args, stdin=subprocess.PIPE)
        self.playing = True
        # use a thread to update the frame and heading
        self.frame_updater = threading.Thread(
            target=self.display, daemon=True)
        self.frame_updater.start()

    def attach_display(self, sink):
        """Send the data for a display to a function, in place of
        starting the video_player_server with display_start.

        Parameters
        ----------
        sink : function
            Called with keyword arguments: reset=True when the plots should
            start over. The headings and the other tracking data since the
            last time are in self.display_data, for whoever takes the frames
            (see holocore.gui_link).
        """
        self.display_data = {'heading': [], 'heading_smooth': [], 'com_shift': [],
                             'wing_left': [], 'wing_right': [], 'head_angle': [],
                             'left_haltere': [], 'right_haltere': []}
        self.display_sink = sink

    def display_stop(self):
        assert 'video_player' in dir(self), "No dislay to stop!"
        self.playing = False
        if self.video_player.poll() is None:
            self.video_player.kill()
        if 'frame_updater' in dir(self):
            if self.frame_updater.is_alive() and self.frame_updater is not threading.current_thread():
                self.frame_updater.join(2)

    def display(self, framerate=60.):
        """Save frame and heading for video_player_server.py to display."""
        # note: there were problems due to stray threads continuously running
        interval = 1/framerate
        diff = self.width - self.height
        start = diff//2
        end = self.width - start
        self.display_width = self.height
        checked = time.time()
        while self.playing:
            # wait for the first frame
            if self.frame is None:
                time.sleep(interval)
                continue
            # settings that were changed in the display
            if time.time() - checked > .5:
                checked = time.time()
                try:
                    self.config_changed()
                except Exception as err:
                    print(f"could not read the changed settings: {err!r}")
            # crop the frame to be a centered square
            # print(self.frame.shape)
            if self.frame.ndim == 1:
                frame_cropped = self.frame.reshape(self.height, self.width).T
            elif self.frame.ndim > 2:
                frame_cropped = self.frame[..., 0].T
            else:
                frame_cropped = np.copy(self.frame).T
            frame_cropped = frame_cropped[start:end, :end-start]
            # invert vals if specified
            # if self.invert:
            #     frame_cropped[..., :3] = 255 - frame_cropped[..., :3]
            # grab stimulus frame and wrap around the cropped frame
            offset = 0
            img = None
            if self.background is not None and self.plot_stimulus:
                try:
                    img = self.get_border()
                except Exception as err:
                    # carry on with just the video
                    print(f"cannot show the stimulus around the video display: {err}")
                    self.plot_stimulus = False
            if img is not None:
                offset = min(self.panels[0].new_height, self.panels[0].new_width)
                # fix min_width to make the final border dimensions correctly
                if isinstance(frame_cropped, cp.ndarray) and cupy_loaded:
                    img[offset:offset + self.height, offset:offset + self.height] = frame_cropped[..., None].get()
                else:
                    img[offset:offset + self.height, offset:offset + self.height] = frame_cropped[..., None]
                frame_cropped = img
            elif isinstance(frame_cropped, cp.ndarray) and cupy_loaded:
                frame_cropped = frame_cropped.get()
            # self.signal_display(img=frame_cropped, heading=self.heading, heading_smooth=self.heading_smooth, com_shift=self.com_shift)
            self.signal_display(img=frame_cropped, **self.display_data)
            self.reset_data()
            # np.save(self.buffer_fn, frame_cropped)
            time.sleep(interval)

    def signal_display(self, **signal):
        """Use PIPE to send data to the video server."""
        if self.display_sink is not None:
            self.display_sink(**signal)
            return
        if self.video_player.poll() is not None:
            # the display was closed, or never opened
            if self.playing:
                print("the video display has closed. tracking carries on without it")
            self.playing = False
            return
        data_bytes = pickle.dumps(signal)
        try:
            self.video_player.stdin.flush()
            # first, send the length of the data_bytes for safe reading
            length_prefix = struct.pack('I', len(data_bytes))
            self.video_player.stdin.write(length_prefix)
            # then, send the data
            self.video_player.stdin.write(data_bytes)
            self.video_player.stdin.flush()
        except (OSError, ValueError):
            if self.playing:
                print("the video display has closed. tracking carries on without it")
            self.playing = False

    def reset_display(self):
        """Clear the plotted data and plots.

        By default, PIPEing trial data to the server will append it to a list
        for each parameter. This function instructs the server to clear these
        lists.
        """
        self.reset_data()
        if 'video_player' in dir(self) or self.display_sink is not None:
            self.signal_display(reset=True)
        if self.kalman and 'kalman_jerk_std' in dir(self):
            self.kalman_setup()
        self.background = self.blank_background()
        self.background_image = None

    def blank_background(self):
        """A black stand in for the stimulus frame, the size of the window.

        Returns None if there is no window or the stimulus is not shown.
        """
        if self.window is None or not self.plot_stimulus:
            return None
        try:
            width, height = self.window.get_framebuffer_size()
        except Exception:
            return None
        return np.zeros((height, width, 4), dtype='uint8')

    def display_running(self):
        """Whether the video display is open."""
        return 'video_player' in dir(self) and self.video_player.poll() is None

    def get_background(self, img):
        """Keep the current frame of the stimulus window for the display.

        The display wraps it around the video of the fly. Without the
        display there is no use for it, so then nothing is read.

        Parameters
        ----------
        img : pyglet image or function
            The frame of the window, such as window.get_frame returns, or a
            function that returns it.
        """
        if self.playback is not None:
            return
        if not self.plot_stimulus or not self.display_running():
            return
        if self.display_sink is not None:
            # that display gets the stimulus from the window by itself
            return
        if callable(img):
            img = img()
        if img is None:
            return
        background = img.get_image_data()
        if background is self.background_image:
            # the window has not read a newer frame yet
            return
        self.background_image = background
        height, width = background.height, background.width
        if 'get_bytes' in dir(background):
            data = background.get_bytes('RGBA', width * 4)
        else:
            data = background.get_data('RGBA', width * 4)
        self.background = np.frombuffer(data, dtype='uint8').reshape(height, width, 4)

    def get_border(self):
        """Wrap the stimulus in each viewport around the edge of the display.

        Only viewports named left, front, right and back are used. Returns
        None if there are none, or if PIL is not there to project them.
        """
        if Image is None:
            if self.plot_stimulus:
                print("PIL (pillow) is not installed, so the stimulus is left out of the video display")
            self.plot_stimulus = False
            return None
        # grab the whole window
        img_window = self.background
        # make a list of all of the images
        imgs = []
        panels = []
        for num, viewport in enumerate(self.window.viewports):
            if viewport.name not in ['left', 'front', 'right', 'back']:
                continue
            # get the pixels for the viewport
            left, bottom, width, height = viewport.coords[0], viewport.coords[1], viewport.coords[2], viewport.coords[3]
            right, top = left + width, bottom + height
            panel_img = img_window[max(bottom, 0):top, max(left, 0):right]
            # skip any viewport that is off the edge of the window
            if panel_img.shape[0] == 0 or panel_img.shape[1] == 0:
                continue
            # make a TiltedPanel object from this
            if viewport.name not in self.panel_names:
                # mirror_x = viewport.name in ['front', 'back']
                mirror_x = viewport.scale_factors[0] > 0
                panel = TiltedPanel(position=viewport.name, mirror_x=mirror_x, aspect_ratio=.25, min_width=self.display_width, img_shape=panel_img.shape[:2])
                self.panels += [panel]
                self.panel_names += [viewport.name]
            imgs += [np.ascontiguousarray(panel_img)]
            panels += [self.panels[self.panel_names.index(viewport.name)]]
        if len(panels) == 0:
            return None
        # make the border
        return combine_panels(panels, imgs)

    def reset_display_headings(self):
        self.reset_display()
        self.reset_data()
        if self.kalman:
            self.kalman_setup()
        if 'headings_fn' in dir(self):
            np.save(self.headings_fn, np.array([]))

    def save_frames(self, new_fn):
        """Save the captured frames as a new video."""
        if self.storing and not self.dummy:
            self.frames = np.concatenate(self.frames)
            self.frames = self.frames.reshape((self.frame_num, self.height, self.width))
            input_dict = {'-r': str(round(self.framerate)), '-hwaccel': 'cuda', '-hwaccel_output_format': 'cuda'}
            output_dict = {'-r': str(round(self.framerate)), '-c:v': 'h264_nvenc', '-preset':'slow', '-vf':'hue=s=0'}
            writer = FFmpegWriter(new_fn, inputdict=input_dict, outputdict=output_dict)
            for frame in self.frames:
                writer.writeFrame(frame)
            writer.close()
            print(f"{self.frame_num} frames saved in {new_fn}")

    def config_changed(self):
        """Read the config file again if the display saved it since it was
        last read. Not while frames are stored: during an experiment the
        settings change at the start of the next test, as they always
        did. Between experiments this makes a ring or a wing hinge that
        was moved in the display count right away.

        Returns True if it was read again.
        """
        if self.storing or self.playback is not None:
            return False
        try:
            saved = os.path.getmtime(self.config_fn)
        except OSError:
            return False
        if saved == self.config_time:
            return False
        self.import_config()
        return True

    def import_config(self, ring_thickness=3):
        """Read the tracking parameters that the video display saves."""
        if self.playback is not None:
            return
        try:
            self.config_time = os.path.getmtime(self.config_fn)
        except OSError:
            self.config_time = None
        try:
            self.read_config(ring_thickness=ring_thickness)
        except (configparser.Error, KeyError, ValueError) as err:
            # the display may be in the middle of writing the file. if there
            # are older values, keep using them
            if 'inner_ring' not in dir(self):
                raise
            print(f"could not read {self.config_fn} ({err!r}), so the tracking parameters stay as they were")

    def read_config(self, ring_thickness=3):
        # if 'last_imported' not in dir(self):
        #     self.last_import = 0
        # if os.path.getmtime(self.config_fn) > self.last_import:
        if True:
            # get the stored ring radii, threshold, and whether to invert
            info = configparser.ConfigParser()
            info.read(self.config_fn)
            if 'video_parameters' in info.keys():
                vid_params = info['video_parameters']
                vals = {}
                for key, dtype in zip(['thresh', 'inner_r', 'outer_r', 'wing_r', 'invert', 'flipped', 'kalman_jerk_std', 'kalman_noise'],
                                        [int, float, float, float, bool, bool, float, float]):
                    if dtype == bool:
                        val = vid_params[key] == 'True'
                    elif dtype == int:
                        val = int(float(vid_params[key]))
                    else:
                        val = dtype(vid_params[key])
                    vals[key] = val
                # set them once they have all been read
                self.vid_params = vid_params
                for key, val in vals.items():
                    setattr(self, key, val)
                # make a PixelRing object for the inner, outer, and wing rings
                # inner ring:
                inner_inds = self.img_dists <= (self.inner_r + ring_thickness/2.)
                inner_inds *= self.img_dists > (self.inner_r - ring_thickness/2.)
                inner_inds = cp.where(inner_inds)
                self.inner_ring = PixelRing(pixel_inds=inner_inds, x_coords=self.img_xs[inner_inds], y_coords=self.img_ys[inner_inds])
                # outer ring:
                outer_inds = self.img_dists <= (self.outer_r + ring_thickness/2.)
                outer_inds *= self.img_dists > (self.outer_r - ring_thickness/2.)
                outer_inds = cp.where(outer_inds)
                self.outer_ring = PixelRing(outer_inds, x_coords=self.img_xs[outer_inds], y_coords=self.img_ys[outer_inds])
                # the ring for the wings, if they are tracked. Two optional
                # settings, in milliseconds: wing_window and velocity_window
                try:
                    self.wing_window = float(vid_params.get('wing_window', self.wing_window * 1000.)) / 1000.
                    self.velocity_window = float(vid_params.get('velocity_window', self.velocity_window * 1000.)) / 1000.
                except ValueError:
                    pass
                # and one in pixels: how wide the ring for the wings is
                try:
                    thickness = float(vid_params.get('wing_thickness', self.wing_thickness))
                    if 1 <= thickness <= 200:
                        self.wing_thickness = thickness
                except ValueError:
                    pass
                # the hinges, and whether the strokes are measured about them
                self.wing_about_hinges = vid_params.get('wing_about_hinges', 'False') == 'True'
                hinges = self.read_hinges(info)
                if hinges is not None and all(len(hinge) == 2 for hinge in hinges):
                    self.wing_hinges = hinges
                self.wing_setup()
                # update the kalman filter if values changed
                if 'kalman_filter' in dir(self):
                    std_changed = self.kalman_filter.jerk_std != self.kalman_jerk_std
                    noise_changed = self.kalman_filter.measurement_noise_x != self.kalman_noise
                    if std_changed or noise_changed:
                        self.kalman_setup()
            # import user-chosen experiment parameterstoo
            if "experiment_parameters" in info.keys():
                self.exp_params = info['experiment_parameters']

    def update_heading(self):
        """Update the heading of the fly using the inner and outer rings."""
        if self.playback is not None:
            # the heading that was measured at this moment of the recording
            heading = self.playback.heading()
            self.heading = heading
            self.headings = np.append(self.headings, heading)
            return heading
        self.last_update = time.time()
        # read the position of the newest frame just once, since the capture
        # thread keeps moving it. Reading it again further down could skip frames
        buffer_stop = self.buffer_start
        if self.capturing:
            buffer_stop = self.buffer_stop % len(self.buffer)
        if self.capturing and buffer_stop != self.buffer_start:
            # 0. grab current value of pertinent variabls
            thresh, invert = self.thresh, self.invert
            if buffer_stop < self.buffer_start:
                include = cp.append(cp.arange(self.buffer_start, len(self.buffer)), cp.arange(0, buffer_stop))
            else:
                include = cp.arange(self.buffer_start, buffer_stop)
            # grab the current frames and update the buffer start
            frames = self.buffer[include]
            self.buffer_start = buffer_stop
            # 1. get the tail angle using the outer ring
            # todo: add a new function to outer_ring to get the tail angle even if the head
            # is accidentally included in the outer ring
            # tail_dir = self.outer_ring.get_angle(frames, None, thresh=thresh, invert=invert)
            # if len(self.headings) < 10:
            #     tail_dir = self.outer_ring.get_angle_kmeans(frames, None, thresh=thresh, invert=invert)
            # else:
            # last_heading = self.headings[-1]
            # tail_dir = self.outer_ring.get_angle(frames, np.repeat(last_heading, len(frames)), thresh=thresh, invert=invert)
            if self.flipped:
                tail_dir = np.nan
            else:
                tail_dir = self.outer_ring.get_angle(frames, None, thresh=thresh, invert=invert)
            center_x, center_y = self.width/2, self.height/2
            # 2a. if flipped, treat tail_dir as if it's the head_dir
            # if self.flipped:
            #     headings = tail_dir
            # 2b. if not flipped but we generated a tail direction, get the head angle using the inner ring by omitting the tail angle
            if not cp.all(cp.isnan(tail_dir)):
                nans = cp.isnan(tail_dir)
                if cp.any(nans):
                    # replace NaNs with the mean of the non-nan values
                    mean_val = cp.mean(tail_dir[~nans])
                    tail_dir[nans] = mean_val
                headings = self.inner_ring.get_angle(frames, tail_dir, thresh=thresh, invert=invert)
            else:
                headings = self.inner_ring.get_angle(frames, thresh=thresh, invert=invert)
            # 3. Use the center of mass to improve head_dir
            if self.com_correction:
                if invert:
                    frame_mask = frames < thresh
                else:
                    frame_mask = frames > thresh
                # let's use matrix operations to get the center of mass for all thresholded frames at once
                # diffs = (self.img_coords[None] * frame_mask[..., None]).sum((1, 2)) / frame_mask.sum((1, 2))[..., None]
                if cupy_loaded:
                    diffs = (self.img_coords[self.img_within_circle][None] * frame_mask[:, self.img_within_circle, None]).sum(1) / frame_mask[:, self.img_within_circle].sum(1)[..., None]
                else:
                    # the same numbers, about 100 times faster without a GPU
                    diffs = self.center_of_mass(frame_mask)
                diffs = -diffs[: , [1,0]]
                # convert from heading angle to head position for each heading
                heading_pos = self.inner_r * cp.array([cp.sin(headings), cp.cos(headings)]).T
                # calculate direction vector between the center of the fly and the head
                direction = heading_pos + diffs
                headings = cp.arctan2(direction[:, 0], direction[:, 1])
                if not np.any(np.isnan(direction[-1])):
                    # store the shift in the center of mass for plotting
                    self.com_shift = cp.around(diffs[-1]).astype(int)
                else:
                    self.com_shift = cp.zeros(2)
            else:
                self.com_shift = np.zeros(2)
                diffs = np.zeros((len(headings), 2))
            # center and wrap the heading
            # decrease by 90 degrees to make the heading point to the head
            headings -= np.pi/2
            # # wrap the heading to be between -pi and pi
            # headings[headings < -np.pi] += 2 * np.pi
            ## replace NaNs with the last non-nan value in self.headings
            ## actually, we should fix NaNs at a later stage. these heading values should
            ## represent exactly what the camera sees
            # nans = np.isnan(headings)
            # if np.all(nans):
            #     # find the previous value in self.headings that is not a NaN
            #     if len(self.headings) > 0:
            #         non_nan_inds = cp.where(cp.isnan(self.headings) == False)
            #         if len(non_nan_inds) > 0:
            #             headings = np.repeat(self.headings[max(non_nan_inds)], len(headings))
            # elif np.any(nans):
            #     # for each nan heading value, replace it with the previous non-nan value
            #     if len(self.headings) > 0:
            #         non_nan_inds = np.where(np.isnan(headings) == False)
            #         for ind in non_nan_inds:
            #             non_nans = ~np.isnan(headings)
            #             if np.any(non_nans):
            #                 headings[ind] = headings[non_nans][-1]
            #             else:
            #                 headings[ind] = 0
            # if np.any(np.isnan(headings)):
            #     print(headings)
            #     breakpoint()
            # unwrap the heading by starting with the previous unwrapped value
            # the problem with not replacing nans is that the unwrapping will break
            # todo: temporarily replace nans with the last value before unwrapping
            headings_fixed = cp.copy(headings)
            if np.all(np.isnan(headings)):
                # use as many as the last 100 frames
                past_vals = np.copy(self.headings[-100:])
                non_nans = np.isnan(past_vals) == False
                if np.any(non_nans):
                    headings_fixed = cp.repeat(past_vals[non_nans][-1], len(headings))
                else:
                    headings_fixed = cp.zeros(len(headings))
            elif np.any(np.isnan(headings)):
                # replace each nan with the mean of the non-nan values
                non_nans = cp.isnan(headings) == False
                mean_heading = cp.median(headings[non_nans])
                for ind in cp.where(cp.isnan(headings))[0]:
                    headings_fixed[ind] = mean_heading
            if len(self.headings_unwrapped) > 0:
                last_heading = self.headings_unwrapped[-1]
                headings_unwrapped = np.append(last_heading, headings_fixed)
                headings_unwrapped = cp.unwrap(headings_unwrapped)
                headings_unwrapped = headings_unwrapped[1:]
            else:
                headings_unwrapped = cp.unwrap(headings_fixed)
            self.headings_unwrapped = np.append(self.headings_unwrapped, headings_unwrapped[-1:])
            # now wrap the unwrapped heading by subtracting 180, taking the modulo, and adding 180
            headings = (headings_unwrapped + np.pi) % (2 * np.pi) - np.pi
            self.heading = copy.copy(headings[-1])
            self.headings = np.append(self.headings, headings[-1:])
            # 4. (optional) smooth the heading using a kalman filter
            if self.kalman:
                headings_smooth = []
                # go through each heading value and do the following:
                if cupy_loaded:
                    headings_unwrapped = headings_unwrapped.get()
                for heading in headings_unwrapped:
                    if np.isnan(heading):
                        # use the last prediction as a measurement
                        print("guessing!")
                        # self.kalman_filter.store(self.kalman_filter.last_prediction)
                        self.kalman_setup()
                    else:
                        # use the heading as a measurement
                        self.kalman_filter.store(heading)
                    # predict the next heading using the kalman filter
                    prediction = self.kalman_filter.predict()
                    headings_smooth += [prediction]
                # once they're all processed, check for saccades:
                headings_smooth = np.array(headings_smooth)
                self.headings_smooth = np.append(self.headings_smooth, headings_smooth[-1:])
                # if the record is long enough, check if acceleration is above a threshold
                # if len(self.kalman_filter.record) > 10:
                #     # calculate the acceleration in real units
                #     speed = abs(np.diff(np.unwrap(self.kalman_filter.record[-4:], axis=0)))
                #     speed *= self.framerate
                #     acceleration = abs(np.diff(speed))
                #     acceleration *= self.framerate
                #     if np.any(np.isnan(speed)):
                #         self.kalman_setup()
                #         self.is_saccading = False
                #     else:
                #         speed = np.nanmean(speed)
                #         acceleration = np.nanmean(acceleration)
                #         # if sacccading, then check if the acceleration is below a threshold and switch
                #         if self.is_saccading:
                #             if (speed < .5*self.speed_thresh) and (self.frame_num - self.saccade_frame > 10):
                #                 self.is_saccading = False
                #                 self.kalman_setup()
                #             elif speed > self.speed_thresh:
                #                 self.speed_thresh = speed
                #         # when not saccading, check if the acceleration is above a threshold and switch
                #         else:
                #             # heading_smooth = self.kalman_filter.predict()
                #             self.heading = headings_smooth[-1]
                #             if acceleration > self.acceleration_thresh:
                #                 self.speed_thresh = speed
                #                 if 'saccade_num' not in dir(self):
                #                     self.saccade_num = 0
                #                 self.saccade_num += 1
                #                 self.is_saccading = True
                #                 self.saccade_frame = np.copy(self.frame_num)
                #                 # print(f'saccade # {self.saccade_num}, frame {self.frame_num}')
                # else:
                #     for heading in headings_unwrapped[-1:].get():
               #         headings_smooth += [heading]
                    # headings_smooth = np.array(headings_smooth)
            # how fast the fly is turning, from the headings as measured
            raw_headings = as_numpy(headings_unwrapped).astype(float)
            self.update_velocity(raw_headings)
            if not self.kalman:
                headings_smooth = raw_headings    # for the display, below
            # optional: the stroke amplitude of each wing
            amplitudes = None
            wings = self.wings
            if self.wing_analysis and wings is not None:
                # the hinges are given from the center of mass, which is
                # the negative of diffs with x and y the other way around
                centers = -as_numpy(diffs)[:, ::-1] if self.com_correction else None
                amplitudes = wings.update(as_numpy(frames), raw_headings, centers)
                self.wing_left, self.wing_right = float(amplitudes[-1, 0]), float(amplitudes[-1, 1])
            if 'display_data' in dir(self):
                if amplitudes is not None:
                    self.display_data['wing_left'] += [amplitudes[:, 0]]
                    self.display_data['wing_right'] += [amplitudes[:, 1]]
                self.display_data['heading'] += [headings_unwrapped]
                self.display_data['heading_smooth'] += [headings_smooth]
                # if np.any(abs(headings_unwrapped.get() - headings_smooth) > np.pi/2):
                #     print(headings_unwrapped.get(), headings_smooth)
                #     while True:
                #         pass
                if self.com_correction:
                    if cupy_loaded:
                        diffs = diffs.get()
                    self.display_data['com_shift'] += [diffs]
            # now add the frames to the queue for recording data
            # for frame in np.copy(frames):
            if self.storing:
                self.log_frames(include)
            for frame in frames:
                if self.storing:
                    self.frames.put(frame)
                    self.frame_num += 1
            if self.kalman:
                return headings_smooth[-1]
            else:
                return headings[-1]
        else:
            # there is no new frame, so predict the heading
            if self.kalman and 'kalman_filter' in dir(self) and self.kalman_filter.frame_num > 0:
                # not wrapped, like the smoothed heading that a new frame
                # gives: a heading that is wrapped only now and then makes
                # a stimulus with a gain that is not a whole number jump
                heading = self.kalman_filter.predict()
                self.headings = np.append(self.headings, (heading + np.pi) % (2 * np.pi) - np.pi)
                # every call adds one entry to each of the three lists, so that
                # they stay in step with the frames of the display. Without a
                # new frame there is no measurement: the prediction, which is
                # what the stimuli are turned with, stands in for it
                self.headings_smooth = np.append(self.headings_smooth, heading)
                self.headings_unwrapped = np.append(self.headings_unwrapped, heading)
                return heading
            elif not self.kalman and len(self.headings) > 0:
                heading = self.headings[-1]
            else:
                # the filter can only predict once it has a measurement, and it
                # is empty right after each reset, as at the start of a test.
                # Until then the last measured heading is the best guess (it is
                # nan only before the very first frame)
                heading = self.heading
            heading = (heading + np.pi) % (2 * np.pi) - np.pi
            self.headings = np.append(self.headings, heading)
            # one entry in each list for this call too (see above)
            if self.kalman:
                self.headings_smooth = np.append(self.headings_smooth, heading)
            self.headings_unwrapped = np.append(self.headings_unwrapped, heading)
            return heading

    def get_heading(self):
        return self.heading

    def reset_frame_log(self):
        """Start a new record of the stored frames and of the events."""
        self.frame_log = {'time': [], 'event': [], 'test': [], 'sample': []}
        self.sync_events = []    # (time, code, test number) of each event
        self.event_pos = 0       # the events before this one are in the log
        self.log_test = -1       # the test that is running, for the log

    def mark_event(self, event, test=None):
        """Note a key moment, like the start of a test, for the video.

        The event is flagged on the first stored frame that arrived at or
        after this moment, so that the video can be lined up with the
        tracking data afterwards. The scheduler marks the start and stop
        of each test by itself, and storing_start marks EXP_START.

        Parameters
        ----------
        event : str or int
            One of EVENTS, like 'TEST_START', or its code.
        test : int, default=None
            For TEST_START, the number of the test in the order that the
            tests run. The frames up to the next TEST_STOP get this number.
        """
        code = EVENTS[event] if isinstance(event, str) else int(event)
        if not self.storing and len(self.sync_events) > 10000:
            # nothing is being stored, so nothing reads these
            self.reset_frame_log()
        self.sync_events.append((provenance.clock(), code, -1 if test is None else int(test)))

    def log_frames(self, inds):
        """Add the frames that are about to be stored to the record.

        For each one: when it arrived, the events since the frame before
        it, the test that was running (-1 between tests), and which of the
        headings of that test it went into.
        """
        if self.buffer_times is None:
            return
        if cupy_loaded:
            inds = cp.asnumpy(inds)
        sample = len(self.headings) - 1
        log = self.frame_log
        for stamp in self.buffer_times[np.asarray(inds, dtype=int)]:
            log['time'].append(stamp)
            log['event'].append(self.pop_events(stamp))
            log['test'].append(self.log_test)
            log['sample'].append(sample)

    def pop_events(self, until):
        """The flags of the events up to a time that are not in the log yet."""
        flags = 0
        while self.event_pos < len(self.sync_events) and self.sync_events[self.event_pos][0] <= until:
            _, code, test = self.sync_events[self.event_pos]
            flags |= code
            if code & EVENTS['TEST_START']:
                self.log_test = test
            if code & (EVENTS['TEST_STOP'] | EVENTS['ABORT'] | EVENTS['EXP_STOP']):
                self.log_test = -1
            self.event_pos += 1
        return flags

    def get_frame_log(self):
        """Get the record of the stored frames and events, as arrays.

        Call this when the experiment is over (TrackingTrial.save does).
        Events after the last stored frame are flagged on that frame, and
        so is EXP_STOP.

        Returns
        -------
        log : dict of np.ndarray
            With one entry per stored frame: 'time' (seconds since the
            epoch), 'event' (the sum of the EVENTS codes), 'test' and
            'sample'. And with one entry per event: 'event_time',
            'event_code' and 'event_test'.
        """
        self.mark_event('EXP_STOP')
        log = self.frame_log
        if len(log['event']) > 0:
            log['event'][-1] |= self.pop_events(np.inf)
        events = list(self.sync_events)
        return {'time': np.array(log['time'], dtype=float),
                'event': np.array(log['event'], dtype='uint8'),
                'test': np.array(log['test'], dtype='int16'),
                'sample': np.array(log['sample'], dtype='int32'),
                'event_time': np.array([event[0] for event in events], dtype=float),
                'event_code': np.array([event[1] for event in events], dtype='uint8'),
                'event_test': np.array([event[2] for event in events], dtype='int16')}

    def center_of_mass(self, frame_mask):
        """Get the center of mass of the masked pixels within the circle.

        This gives the same numbers as the array expression that update_heading
        uses on the GPU, but one frame at a time, which is far quicker in numpy.

        Parameters
        ----------
        frame_mask : np.ndarray, shape (frames, height, width), bool
            The thresholded frames.

        Returns
        -------
        coms : np.ndarray, shape (frames, 2)
            The mean x and y coordinates, relative to the center of the frame,
            or nans for a frame with no pixels in the mask.
        """
        xs, ys = self.img_xs.ravel(), self.img_ys.ravel()
        coms = np.empty((len(frame_mask), 2), dtype=float)
        for num, mask in enumerate(frame_mask):
            inds = np.flatnonzero(mask & self.img_within_circle)
            count = np.float64(len(inds))
            coms[num] = xs[inds].sum() / count, ys[inds].sum() / count
        return coms

    def measure_heading(self, frame=None):
        """Measure the heading in one frame, by default the newest one.

        This is the measurement of steps 1 to 3 of update_heading, but it
        stores nothing and leaves the buffer and the Kalman filter alone, so
        it is safe to use for a live readout at any time.

        Returns
        -------
        heading : float
            The heading in radians, between -pi and pi, or nan.
        """
        if frame is None:
            frame = self.frame
        if frame is None or 'inner_ring' not in dir(self):
            return np.nan
        frames = cp.asarray(frame)
        if frames.ndim > 2:
            frames = frames[..., 0]
        frames = frames[None]
        thresh, invert = self.thresh, self.invert
        with np.errstate(invalid='ignore', divide='ignore'):
            # the tail angle from the outer ring
            if self.flipped:
                tail_dir = np.nan
            else:
                tail_dir = self.outer_ring.get_angle(frames, None, thresh=thresh, invert=invert)
            # the head angle from the inner ring, leaving out the tail
            if not cp.all(cp.isnan(tail_dir)):
                headings = self.inner_ring.get_angle(frames, tail_dir, thresh=thresh, invert=invert)
            else:
                headings = self.inner_ring.get_angle(frames, thresh=thresh, invert=invert)
            # and the center of mass correction
            if self.com_correction:
                if invert:
                    frame_mask = frames < thresh
                else:
                    frame_mask = frames > thresh
                if cupy_loaded:
                    diffs = (self.img_coords[self.img_within_circle][None] * frame_mask[:, self.img_within_circle, None]).sum(1) / frame_mask[:, self.img_within_circle].sum(1)[..., None]
                else:
                    diffs = self.center_of_mass(frame_mask)
                diffs = -diffs[: , [1,0]]
                heading_pos = self.inner_r * cp.array([cp.sin(headings), cp.cos(headings)]).T
                direction = heading_pos + diffs
                headings = cp.arctan2(direction[:, 0], direction[:, 1])
                # where the center of mass was, for measure_wings and the display
                self.measured_shift = as_numpy(diffs[-1]).astype(float)
            else:
                self.measured_shift = np.zeros(2)
        heading = float(headings[-1]) - np.pi/2
        return (heading + np.pi) % (2 * np.pi) - np.pi

    def measure_wings(self, heading, frame=None):
        """Measure the wing strokes in one frame, by default the newest one.

        For a readout between experiments, when update_heading does
        not run: the display shows the strokes while the wing ring and
        the hinges are set. Call measure_heading for the same frame
        first, which finds the center of mass that the hinges are
        given from.

        Parameters
        ----------
        heading : float
            The heading in that frame (radians), from measure_heading.

        Returns
        -------
        left, right : float
            The stroke amplitudes in radians, or nan (also when the
            wings are not tracked).
        """
        wings = self.wings
        if frame is None:
            frame = self.frame
        if not self.wing_analysis or wings is None or frame is None or not np.isfinite(heading):
            return np.nan, np.nan
        frame = as_numpy(frame)
        if frame.ndim > 2:
            frame = frame[..., 0]
        if frame.shape != wings.shape:
            return np.nan, np.nan
        center = None
        if self.com_correction and self.measured_shift is not None:
            center = -np.asarray(self.measured_shift, dtype=float)[::-1][None]
        amps = wings.update(frame[None], np.array([float(heading)]), center, average=False)
        self.wing_left, self.wing_right = float(amps[-1, 0]), float(amps[-1, 1])
        return self.wing_left, self.wing_right

    def get_heading_deg(self):
        """Get the newest heading in degrees, for a live readout.

        While an experiment is calling update_heading, this is its latest
        heading. Otherwise the heading is measured from the newest frame.
        """
        if not self.capturing:
            return np.nan
        if time.time() - self.last_update < .25:
            heading = self.heading
        else:
            heading = self.measure_heading()
        try:
            return float(np.degrees(float(heading)))
        except (TypeError, ValueError):
            return np.nan

    def reset_data(self):
        # if self.kalman:
        #     self.kalman_setup()
        if 'display_data' in dir(self):
            for key in self.display_data.keys():
                if key != 'img':
                    self.display_data[key] = []

    def update_north(self, north):
        self.north = north

    def get_headings(self):
        ret = np.copy(self.headings)
        self.headings = []
        return ret

    def get_headings_smooth(self):
        ret = np.copy(self.headings_smooth)
        self.headings_smooth = []
        return ret

    def get_headings_unwrapped(self):
        ret = np.copy(self.headings_unwrapped)
        self.headings_unwrapped = []
        return ret

    def clear_headings(self):
        self.headings = []
        self.headings_smooth = []
        self.headings_unwrapped = []
        self.reset_data()
        self.reset_display()


class TrackingTrial():
    def __init__(self, camera, window, dirname, kalman=False, gui_config_fn="video_server.config"):
        """Store the relevant variables into an h5 dataset.

        This object should help to connect the 1) the camera settings, like
        framerate, height, and width; 2) online tracking data from the camera;
        3) the online yaw data from the holocube display; and 4) any relevant
        DAQ data (to-do).

        Parameters
        ----------
        camera : Camera
            Camera instance (from this script) used to capture the fly
            heading.
        window : holocube.windows.Holocube_window
            Holocube_window instance from which to grab the relevant
            recorded data.
        dirname : str, path
            Path to the directory where to store the dataset.
        kalman : bool, default=False
            Whether to apply a Kalman filter to the processed heading.
        gui_config_fn : str, default="video_server.config"
            Filename of the config file for the GUI. This is used to
            save experimental parameters selected by the user.
        """
        self.config_fn = os.path.abspath(gui_config_fn)
        self.camera = camera
        self.window = window
        self.dirname = dirname
        self.kalman = kalman
        # make a filename for storing the dataset later
        if not os.path.isdir(self.dirname) and camera.playback is None:
            os.makedirs(self.dirname)
        # store a list of virtual objects to track
        self.virtual_objects = {}
        # setup a virtual fly heading object
        self.add_virtual_object(name='fly_heading', start_angle=0, motion_gain=-1)
        # and reset all of the trial data
        self.reset_trial_data()

    def h5_setup(self, save_fn=None):
        if self.camera.playback is not None:
            return   # a recording is being played back, so nothing is stored
        require_h5py()
        # if self.camera.capturing:   # this was here to avoid saving dummy data
        if save_fn is None:
            self.fn = os.path.join(self.dirname, timestamp() + ".h5")
        else:
            self.fn = os.path.join(self.dirname, save_fn)
        if not os.path.exists(self.fn):
            temp_file = h5py.File(self.fn, 'w')
            temp_file.close()
        self.h5_file = h5py.File(self.fn, 'w')
        # the data file is sealed when the experiment ends
        provenance.recorder.add_output(self.fn, 'data')

    def reset_trial_data(self):
        """Reset all of the trial data, such as heading and timestamp data."""
        # make an empty list for test data
        self.tests = []
        self.yaws = []  # the list of yaw arrays per test from holocube
        self.headings = []  # the list of headings per test from the camera
        self.headings_smooth = []  # the list of headings per test from the camera
        self.headings_unwrapped = []  # the list of unwrapped headings per test from the camera
        self.heading = 0
        self.virtual_headings_test = []  # the list of headings per test from the camera
        self.virtual_headings = []  # the list of headings per test from the camera
        self.realtime = []   # list of timestamps for each stored frame
        self.test_info = {}  # the experiment parameters per test


    def store_camera_settings(self):
        """Store the camera settings for analysis later."""
        if self.camera.capturing:
            # self.camera.camera_info()
            info = {'framerate' : self.camera.framerate,
                    'height' : self.camera.height,
                    'width' : self.camera.width}
            # set camera info
            for key, item in info.items():
                self.h5_file.attrs[key] = item
            # note where the frames came from: 'camera', 'dummy', or a video file
            self.h5_file.attrs['camera_source'] = str(self.camera.get_source_name())
            # exposure, gain and so on, as the camera has them now
            settings = getattr(self.camera, 'settings', None)
            if settings is not None:
                try:
                    for name, val in settings.values().items():
                        self.h5_file.attrs[f'camera_{name}'] = val
                except Exception as err:
                    print(f"the camera settings were not stored: {err!r}")
            # set the ring GUI info, as the camera read it from the config file.
            # (bool() of the text in the file was True even for 'False')
            for key, dtype in zip(['thresh', 'inner_r', 'outer_r', 'invert'],
                                [int, float, float, bool]):
                self.h5_file.attrs[key] = dtype(getattr(self.camera, key))
            # how the wing strokes were measured, if they were
            if getattr(self.camera, 'wing_analysis', False):
                self.h5_file.attrs['wing_r'] = float(self.camera.wing_r)
                tracker = self.camera.wings
                if tracker is not None:
                    self.h5_file.attrs['wing_thickness'] = float(tracker.thickness)
                hinges = None if tracker is None else tracker.hinges
                self.h5_file.attrs['wing_angles_about'] = 'center' if hinges is None else 'hinges'
                if hinges is not None:
                    self.h5_file.attrs['wing_hinge_left'] = hinges[0]
                    self.h5_file.attrs['wing_hinge_right'] = hinges[1]
            # store the experiment parameters saved in video_server.config
            if "exp_params" in dir(self.camera):
                for key, val in self.camera.exp_params.items():
                    self.h5_file.attrs[key] = val


    def set_test_params(self, params):
        """Set the list of parameter keys to store per test.

        Parameters
        ----------
        params : list
            The list of parameter labels to expect per test.
        """
        self.tests = []
        for param in params:
            # make empty lists to start appending
            self.test_info[param] = []

    def add_test_data(self, arr, info=None, is_test=True):
        """Update the list of test data and info and camera-based tracking.

        Parameters
        ----------
        arr : array-like or function
            The array of heading data to store per test or a function returning
            the same.
        info : dict, default=None
            The dictionary of parameters to store alongside the heading data.
            Each parameter can be either a single number or an array of numbers
            with length = len(arr).
        is_test : bool, default=True
            Whether this entry is a test (as opposed to a rest period).

        Attributes
        ----------
        yaws : list
            The list of yaws corresponding to the virtual heading of the fly. If
            the fly is in closed loop, yaw should not change. If in open loop,
            yaw should equal the fly's heading.
        """
        if self.camera.capturing:
            if callable(arr):
                arr = arr()
            self.yaws += [arr[0]]
            if len(arr) > 1:
                self.realtime += [arr[1]]
            self.headings += [self.camera.get_headings()]
            self.headings_smooth += [self.camera.get_headings_smooth()]
            self.headings_unwrapped += [self.camera.get_headings_unwrapped()]
            self.tests += [is_test]
            if info is not None:
                for param, value in info.items():
                    if param not in self.test_info.keys():
                        self.test_info[param] = []
                    if callable(value):
                        value = value()
                    self.test_info[param] += [value]

    def get_exp_attr(self, key):
        """Get the experimental parameter from the H5 dataset.

        Parameters
        ----------
        key : str
            The label of the experimental parameter to retrieve.

        Returns
        -------
        value : array-like
            The array of experimental parameters stored in the H5 dataset.
        """
        return self.h5_file.attrs[key]

    def add_exp_attr(self, key, value):
        """Update the list of test data and info and camera-based tracking.

        Parameters
        ----------
        data : dict
            The dictionary of experimental parameters to store alongside the
            dataset. Each parameter can be either a single number or an array of numbers
            with length = len(arr).
        """
        if self.camera.playback is not None:
            return
        # if self.camera.capturing and not self.camera.dummy:
        # if self.camera.capturing:
        if callable(value):
            value = value()
        try:
            self.h5_file.attrs[key] = value
            print(f"stored {key} = {value}")
        except:
            print(f"failed to store {key} = {value}")

    def save(self):
        """Store the test data and information into the H5 dataset."""
        if self.camera.playback is not None:
            return
        # if self.camera.capturing and not self.camera.dummy:
        # if self.camera.capturing:
        # store the two heading measurements
        # if len(self.virtual_headings) > 0:
        #     max_len = max([len(test) for test in self.virtual_headings])
        #     new_virtual_headings = np.empty((len(self.virtual_headings), max_len), dtype=float)
        #     new_virtual_headings.fill(np.nan)
        #     for test, row in zip(self.virtual_headings, new_virtual_headings):
        #         row[:len(test)] = test
        #     self.virtual_headings = new_virtual_headings
        for vals, label in zip(
                [self.yaws, self.realtime, self.headings, self.headings_smooth, self.headings_unwrapped],
                ['yaw', 'realtime', 'camera_heading', 'camera_heading_smooth', 'camera_heading_unwrapped']):
            # remove any empty dimensions
            if len(vals) > 1:
                # convert the camera and display headings into 2D arrays
                # get the maximum length array and pad the others
                max_len = max([len(test) for test in vals])
                # make an nans array and store the values
                # dimensions: test X frame
                arr = np.empty((len(vals), max_len), dtype=float)
                arr[:] = np.nan
                if arr.size > 0:
                    for num, test in enumerate(vals):
                        if isinstance(test, cp.ndarray) and cupy_loaded:
                            test = test.get()
                        elif isinstance(test, (list, tuple)):
                            test = np.array(test)
                        arr[num, :len(test)] = test
            else:
                if cupy_loaded:
                    arr = cp.array(vals)
                    arr = arr.get()
                else:
                    arr = np.array(vals)
            arr = np.squeeze(arr)
            # store the values in the h5 dataset
            self.h5_file.create_dataset(label, data=arr)
        # store indicator of whether the trial is a test or rest
        self.h5_file.create_dataset("is_test", data=np.array(self.tests))
        # store each test parameter as a dataset
        for param in self.test_info.keys():
            vals = self.test_info[param]
            # if elements are functions, replace with output
            functions = [callable(test) for test in vals]
            new_vals = []
            if any(functions):
                for test in vals:
                    if callable(test):
                        new_vals += [test()]
                    else:
                        new_vals += [test]
                vals = new_vals
            # let's try a simple conversion to a numpy array. if it fails, then do what's here
            try:
                arr = np.squeeze(np.array(vals))
                self.h5_file.create_dataset(param, data=arr)
            except Exception:
                try:
                    self.store_ragged(param, vals)
                except Exception as err:
                    # the rest of the data are worth more than this one
                    print(f"PROBLEM: could not store {param} in the data file: {err!r}")
        # new_fn = self.fn.replace(".h5", "_fail.h5")
        # new_dataset = h5py.File(new_fn, 'w')
        # # store all of the datasets
        # for key in self.h5_file.keys():
        #     self.h5_file.copy(self.h5_file[key], new_dataset[key])
        # # and attributes from self.h5_file to new_dataset
        # for key in self.h5_file.attrs.keys():
        #     vals = self.h5_file[key]
        #     new_dataset[key] = vals
        # # now try closing the old dataset and check if it exists
        self.store_frame_log()
        if provenance.recorder.active:
            try:
                provenance.recorder.write_h5(self.h5_file)
            except Exception as err:
                print(f"provenance  - PROBLEM: could not store the record of this run: {err!r}")
        self.h5_file.close()
        time.sleep(1)
        if os.path.exists(self.fn):
            print(f"data file stored at {self.fn}")
        else:
            print(f"data failed to save {self.fn}")
            # # now try closing the copy and check if that still exists
            # new_dataset.clos()
            # time.sleep(1)
            # if os.path.exists(new_fn):
            #     print(f"data file successfully stored at {new_fn}")
        self.reset_trial_data()
        self.camera.clear_headings()

    def store_ragged(self, param, vals):
        """Store a parameter whose values do not make a plain array: lists
        of different lengths (padded), or text."""
        # if each val is an array
        if isinstance(vals[0], (list, np.ndarray, tuple)):
            # get the maximum length array and pad the others
            max_len = max([len(val) for val in vals])
        else:
            max_len = 1
        # what one value is, from the first test that has any (a test that
        # was stopped before its first frame has none)
        rows = (list, tuple, np.ndarray)
        first = next((val for val in vals if not isinstance(val, rows) or len(val) > 0), vals[0])
        sub_val = first
        while isinstance(sub_val, rows) and len(sub_val) > 0:
            sub_val = sub_val[0]
        if isinstance(sub_val, str):
            str_length = max([len(val) for val in vals])
            dtype = ('S', str_length)
        else:
            dtype = type(sub_val)
        if isinstance(first, rows) and len(first) > 0 and isinstance(first[0], rows):
            num_channels = len(first[0])
            arr = np.empty((len(vals), max_len, num_channels), dtype=dtype)
        else:
            arr = np.empty((len(vals), max_len), dtype=dtype)
        if np.issubdtype(dtype, np.floating):
            arr[:] = np.nan
        elif np.issubdtype(dtype, np.integer):
            arr[:] = 0
        else:
            arr[:] = None
        for num, test in enumerate(vals):
            if isinstance(test, (list, np.ndarray, tuple)):
                arr[num, :len(test)] = test
            else:
                arr[num] = test
        # store the values in the h5 dataset
        self.h5_file.create_dataset(param, data=np.squeeze(arr))

    def store_frame_log(self):
        """Store what lines the video up with the rest of the data.

        The group video_frames gets one entry per frame of the video:
        time (when the frame arrived, in seconds since the epoch), event
        (the sum of the codes in the attribute event_codes: the start and
        stop of each test and of the experiment), test (the row of the
        test in the other datasets, -1 between tests) and sample (the
        column in that row that the frame went into). The group events
        has the exact time of each event.
        """
        if not self.camera.capturing or self.camera.save_fn is None:
            return
        if len(self.camera.frame_log['time']) == 0 and not self.camera.storing:
            return
        log = self.camera.get_frame_log()
        self.camera.reset_frame_log()
        # the scheduler numbers the tests. When the rests store data too,
        # the row of a test in the datasets is further down
        stored = np.asarray(self.tests, dtype=bool)
        rows = np.flatnonzero(stored)
        if len(rows) < len(stored):
            for key in ('test', 'event_test'):
                nums = np.array(log[key])
                known = (nums >= 0) & (nums < len(rows))
                later = nums >= len(rows)
                nums[later] = len(stored) + nums[later] - len(rows)
                nums[known] = rows[nums[known]]
                log[key] = nums
        grp = self.h5_file.create_group('video_frames')
        for key in ('time', 'event', 'test', 'sample'):
            grp.create_dataset(key, data=log[key])
        grp.attrs['event_codes'] = json.dumps(EVENTS)
        grp.attrs['video_fn'] = os.path.basename(str(self.camera.save_fn))
        grp = self.h5_file.create_group('events')
        for key in ('time', 'code', 'test'):
            grp.create_dataset(key, data=log['event_' + key])
        grp.attrs['event_codes'] = json.dumps(EVENTS)

    def add_virtual_object(self, name, motion_gain=-1, start_angle=None):
        # allow for passing functions as variables
        if callable(start_angle):
            start_angle = start_angle()
        if callable(motion_gain):
            motion_gain = motion_gain()
        # orientations with different gains
        self.position_gain = motion_gain + 1
        if start_angle is None:
            start_angle = self.heading
        # make a virtual object instance to keep track of other objects
        self.virtual_objects[name] = VirtualObject(start_angle, motion_gain, name)

    def update_objects(self, heading):
        self.heading = heading
        playback = self.camera.playback
        for lbl, object in self.virtual_objects.items():
            # in a playback, an object whose angles were stored gets the
            # stored angle of this moment, which is exactly what was shown
            stored = None if playback is None else playback.object_angle(object)
            if stored is not None:
                object.set_angle(stored, self.heading)
            else:
                object.update_angle(self.heading)
            place = None if playback is None else playback.object_position(object)
            if place is not None:
                # where it was in the recording, in place of working it out again
                object.virtual_pos = np.array(place, dtype=float)
                object.past_positions += [object.virtual_pos.tolist()]
            else:
                object.update_position()
            # test: print the current position
            # print(object.virtual_pos)

    def get_object_heading(self, lbl):
        """Get the fly heading and store for later."""
        return self.virtual_objects[lbl].get_angle()

    def record_timestamp(self, lbl=None):
        """Simply store the current timestamp for later."""
        if 'timestamps' not in dir(self):
            self.timestamps = {}
        if lbl is not None:
            self.timestamps[lbl] = time.time()
        else:
            self.timestamp = time.time()

    def get_timestamp(self, lbl=None):
        if lbl is not None:
            return self.timestamps[lbl]
        else:
            return self.timestamp

    def reset_virtual_object_motion(self):
        for lbl, object in self.virtual_objects.items():
            object.clear_motion()

    def get_heading(self):
        return self.heading

class VirtualObject():
    def __init__(self, start_angle=0, yaw_gain=-1, name=None):
        """Keep track of the angular location of a virtual object.

        Parameters
        ----------
        start_angle : float, default=0
            The original orientation of the object.
        motion_gain : float, default=-1
            The motion gain to apply to the heading transformation.
        """
        self.set_motion_parameters(yaw_gain, start_angle, restart_count=True)
        self.virtual_angle = self.start_angle
        self.yaw, self.pitch, self.roll = 0, 0, 0
        self.virtual_pos = np.array([0, 0, 0], dtype=float)
        self.revolution = 0
        self.past_angles = []
        self.past_headings = []
        self.past_positions = []
        self.past_angles_wrapped = []
        self.frame_num = 0
        self.name = name

    def set_motion_parameters(self, yaw_gain, start_angle=0, offset=0, restart_count=True):
        # check if the motion_gain and start_angle values changed
        if 'orientation_gain' not in dir(self):
            update = True
        self.orientation_gain = yaw_gain
        self.position_gain = yaw_gain + 1
        if start_angle is None:
            start_angle = self.virtual_angle
        elif callable(start_angle):
            start_angle = start_angle()
        self.start_angle = start_angle
        self.offset = offset
        # print(f"position_gain: {self.position_gain}, orientation_gain: {self.orientation_gain}, start_angle: {self.start_angle}, offset: {self.offset}")
        if restart_count:
            # reset revolution count and frame number
            self.revolution = 0
            self.frame_num = 0
            self.heading_unwrapped = None

    def update_motion_parameters(self, yaw_gain):
        """Updates the motion parameters maintaining a continuous yaw motion."""
        update = self.orientation_gain != yaw_gain
        if update:
            # to update the gain without shifting the virtual angle,
            # we need to change the start angle such that the next virtual angle
            # remains the same
            # self.virtual_angle = self.position_gain * (
            #         heading_unwrapped - self.start_angle) + self.start_angle + self.offset
            # assuming current_angle - new_angle = 0, we can solve for the new start angle
            # new_start_angle = (self.position_gain)
            current_angle = self.virtual_angle
            start_angle = self.start_angle
            new_pos_gain = yaw_gain + 1
            if new_pos_gain != 1:
                new_start_angle = (self.position_gain - new_pos_gain) * current_angle + (1 + self.position_gain) * start_angle
                new_start_angle /= (1 - new_pos_gain)
                self.start_angle = new_start_angle
            else:
                new_start_angle = 0
            new_angle = new_pos_gain * (self.heading - new_start_angle) + new_start_angle
            # update the motion parameters
            self.offset = current_angle - new_angle
            new_angle = new_pos_gain * (current_angle - new_start_angle) + new_start_angle + self.offset
            self.start_angle = new_start_angle
            self.orientation_gain = yaw_gain
            self.position_gain = new_pos_gain

    def change_gain(self, yaw_gain):
        """Give the object another gain from now on, without moving it.

        The angle is gain * (heading - start) + start + offset, so the
        offset takes up what the new gain would have moved it by: the
        object carries on from where it is.
        """
        new_gain = yaw_gain + 1
        heading = getattr(self, 'heading_unwrapped', None)
        if heading is not None and np.isfinite(heading):
            self.offset += (self.position_gain - new_gain) * (heading - self.start_angle)
        self.orientation_gain = yaw_gain
        self.position_gain = new_gain

    def update_position(self, pos=None, subjective=True):
        """Move the object by its step of this frame (closed loop
        translation, as for optic flow).

        A step is how far the world slides past the fly in one frame,
        along the axes of the fly: x to its right, y up and z to its
        back. So [0, 0, .1] is what a fly sees that flies forwards by
        .1 a frame, [-.1, 0, 0] one that slips to its right, and
        [0, -.1, 0] one that climbs.

        How a step becomes a change of the position
        -------------------------------------------
        The stimulus of this object is drawn moved by its position p
        and then turned about the fly by its angle a: a point q of it
        is seen at R(a) (q + p), where R(a) turns about the vertical
        axis. (That is a stimulus with observer_frame set, which
        holocore.build does for everything that it moves. Without it
        a stimulus is turned about its own middle and then moved,
        which is wrong for a world that turns about the fly.)

        A fly with the heading h faces R(h) (0, 0, -1) in the arena,
        which is why a stimulus that is turned by h stays in front of
        it. So for the world to slide by the step s along the axes of
        the fly, what is seen has to move by R(h) s, and the position
        has to change by

            R(-a) R(h) s  =  R(h - a) s

        With this the fly steers: the world slides back from wherever
        it faces now, whatever the gain of the rotation is. With
        relative_translation off (see add_motion) the heading at the
        start of the test takes the place of h, and the world slides
        one way in the arena whatever the fly does.

        Parameters
        ----------
        pos : array-like, shape (3,), default=None
            The step of this frame, in place of the one from
            add_motion.
        subjective : bool, default=True
            False leaves the angle of the object out of it: the
            position then changes by R(h) s.
        """
        step = pos
        offsets = getattr(self, 'position_offsets', None)
        if offsets is not None:
            if callable(offsets):
                step = offsets()
            elif isinstance(offsets, (int, float)):
                step = [0., 0., offsets]
            else:
                # update_angle has counted this frame already
                step = offsets[max(self.frame_num - 1, 0) % len(offsets)]
        if step is not None:
            step = np.array(step, dtype=float)
            heading = self.heading
            moves = step.shape == (3,) and np.all(np.isfinite(step)) and np.any(step != 0)
            # without a heading there is nothing to steer by in this frame, so stay put
            if moves and heading is not None and np.isfinite(heading):
                if getattr(self, 'relative_translation', True):
                    angle = float(heading) - (float(self.virtual_angle) if subjective else 0.)
                else:
                    angle = float(self.start_angle) - float(self.virtual_angle)
                across, back = rotate(step[[0, 2]], angle)
                self.virtual_pos += np.array([across, step[1], back], dtype=float)
        self.past_positions += [self.virtual_pos.tolist()]

    def reset_position(self):
        self.virtual_pos = np.array([0, 0, 0], dtype=float)

    def update_angle(self, heading):
        # print(f"position_gain: {self.position_gain}, orientation_gain: {self.orientation_gain}, start_angle: {self.start_angle}, offset: {self.offset}")
        # check if the start angle is nan. if so, replace with the current heading
        self.heading = copy.copy(heading)
        self.past_headings += [self.heading]
        # is_nan = heading == np.nan
        is_nan = np.isnan(heading)
        is_none = heading is None
        # if np.isnan(self.start_angle) and not (is_nan or is_none):
        #     self.start_angle = heading
        if is_nan or is_none:
            # use last angle that is not nan
            past_no_nans = np.isnan(self.past_angles) == False
            if np.any(past_no_nans):
                last_non_nan = np.where(past_no_nans)[0][-1]
                self.virtual_angle = self.past_angles[last_non_nan]
            else:
                self.virtual_angle = 0
            #     self.virtual_angle = self.heading
        else:
            if len(self.past_angles) > 1:
                last_angle = self.past_angles_wrapped[-1]
                # two cases: clockwise and counterclockwise
                # if counterclockwise:
                if (last_angle > np.pi/2) and (heading < -np.pi/2):
                    self.revolution += 1
                # if clockwise:
                elif (last_angle < -np.pi/2) and (heading > np.pi/2):
                    self.revolution -= 1
            # unwrap the heading data based on the number of revolutions
            heading_unwrapped = heading + self.revolution * 2 * np.pi
            self.heading_unwrapped = heading_unwrapped
            # calculate the virtual heading
            mod = 1
            # self.virtual_angle = mod * self.orientation_gain * (
            #         heading_unwrapped - self.start_angle) + self.start_angle
            self.virtual_angle = mod * self.position_gain * (
                    heading_unwrapped - self.start_angle) + self.start_angle + self.offset
            # if self.frame_num == 0:
            #     print(f"virtual_angle: {self.virtual_angle}, heading: {heading}, start_angle: {self.start_angle}, past_angles: {self.past_angles}, past_angles_wrapped: {self.past_angles_wrapped}")
            #     breakpoint()
            # todo: add breakpoints at key points for the start_angle because it seems to be getting re-defined


            # if np.isnan(self.virtual_angle):
            #     breakpoint()
        # self.virtual_angle = mod * self.position_gain * headinge
        # check for any predefined motion
        if 'angle_offsets' in dir(self):
            offset = self.angle_offsets[self.frame_num % len(self.angle_offsets)]
            if isinstance(offset, (list, np.ndarray)):
                if len(offset) == 3:
                    self.pitch, self.yaw, self.roll = offset
                    offset = self.yaw
                else:
                    offset = offset[0]
            self.virtual_angle += offset
        # elif self.name == 'pts':
        #     print("no angle offsets")
        # if np.isnan(self.virtual_angle):
            # print all of the important variables here
            # breakpoint()
            # print(f"virtual_angle: {self.virtual_angle}, heading: {heading}, start_angle: {self.start_angle}, past_angles: {self.past_angles}, past_angles_wrapped: {self.past_angles_wrapped}")
        self.past_angles += [self.virtual_angle]
        self.past_angles_wrapped += [heading]
        # update frame counter
        self.frame_num += 1

    def set_angle(self, angle, heading=np.nan):
        """Put the object at an angle (radians) that is already known, as
        in a playback, in place of working it out from the heading."""
        self.heading = copy.copy(heading)
        self.past_headings += [self.heading]
        self.virtual_angle = float(angle)
        self.past_angles += [self.virtual_angle]
        self.past_angles_wrapped += [heading]
        self.frame_num += 1

    def clear_angles(self):
        self.past_angles = []
        self.past_angles_wrapped = []

    def clear_positions(self):
        self.past_positions = []

    def get_angle(self):
        return self.virtual_angle

    def get_angle_deg(self):
        """The virtual angle in degrees, as holocore stimuli take it (set_ry)."""
        return float(np.degrees(float(self.virtual_angle)))

    def get_rot(self):
        # todo: figure out how to properly incorporate other rotations
        # if 'yaw' in dir(self):
        #     # calculate a 3D rotation matrix based on the stored pitch, yaw, and roll
        #     # make the 3 rotation matrices
        #     sint, cost = np.sin(self.virtual_angle), np.cos(self.virtual_angle)
        #     yaw_mat = np.array([[cost, 0, sint], [0, 1, 0], [-sint, 0, cost]])
        #     sint, cost = np.sin(self.pitch), np.cos(self.pitch)
        #     pitch_mat = np.array([[1, 0, 0], [0, cost, -sint], [0, sint, cost]])
        #     sint, cost = np.sin(self.roll), np.cos(self.roll)
        #     roll_mat = np.array([[cost, -sint, 0], [sint, cost, 0], [0, 0, 1]])
        #     # multiply them together
        #     # rot = np.dot(np.dot(yaw_mat, pitch_mat), roll_mat)
        #     rot = np.dot(np.dot(pitch_mat, roll_mat), yaw_mat)
        #     return rot
        # else:
        #     sint, cost = np.sin(self.virtual_angle), np.cos(self.virtual_angle)
        #     yaw_mat = np.array([[cost, 0, sint], [0, 1, 0], [-sint, 0, cost]])
        #     return yaw_mat
        self.yaw = self.virtual_angle
        rot = np.array([self.pitch, self.yaw, self.roll])
        return rot

    def get_dir_vector(self):
        return np.array([np.sin(self.virtual_angle), np.cos(self.virtual_angle), 0])

    def get_position(self):
        return self.virtual_pos

    def get_pos(self):
        return self.virtual_pos

    def get_pos_rot(self):
        pos = self.get_pos()
        rot = self.get_rot()
        return pos, rot

    def get_rot_deg(self):
        """The pitch, yaw and roll in degrees, as holocore stimuli take them (set_rot)."""
        return np.degrees(np.array(self.get_rot(), dtype=float))

    def get_pos_rot_deg(self):
        """The position and the rotation in degrees, for set_pos_rot of a holocore stimulus."""
        return self.get_pos(), self.get_rot_deg()

    def get_positions(self):
        ret = self.past_positions
        self.clear_positions()
        return ret

    def get_angles(self):
        ret = self.past_angles
        self.clear_angles()
        return ret

    def virtual_to_camera(self, virtual_angles):
        """Convert virtual coordinates to the corresponding camera coordinates.

        real angle = self.position_gain * (virtual angle - start angle) + start angle
        => heading = (virtual angle - start_angle)/position gain + start_angle

        Parameters
        ----------
        virtual_angles : float or array-like, default=0
            The heading or array of angles in virtual coordinates to convert.
        """
        if self.orientation_gain == 0:
            real_angle = self.start_angle
        else:
            real_angle = (virtual_angles - self.start_angle) / self.orientation_gain + self.start_angle
        return real_angle

    def add_motion(self, angle_offsets=None, position_offsets=None, relative_translation=True):
        """Add motion to the virtual object.

        Parameters
        ----------
        angle_offsets : float or array-like
            The value(s) to add to the virtual angle. Can be a single value or
            an array of values. If a function is passed, it will be called to
            get the value(s) to add.

            TODO: Optional: pass an array with
            shape=(N, 3) for rotation about all 3 axes. Based on the position orientations,
            these should be in the order of [pitch, yaw, roll].
        position_offsets : float or array-like, shape = (N, 3), default=None
            How far the world slides past the fly on each frame, along
            the axes of the fly: x to its right, y up, z to its back
            (see update_position). One number is a thrust, [0, 0,
            number]: the fly flies forwards by that much a frame. One
            step is used for every frame, and a series of them is gone
            through over and over.
        relative_translation : bool, default=True
            Whether the fly steers: the steps follow its heading of
            each frame, or (False) keep to its heading at the start
            of the test.
        """
        self.clear_motion()
        if angle_offsets is not None:
            if callable(angle_offsets):
                # get the function output
                angle_offsets = angle_offsets()
            if isinstance(angle_offsets, (int, float)):
                # assume this is a thrust velocity
                angle_offsets = np.array([angle_offsets])
            elif isinstance(angle_offsets, list):
                # make into an array
                angle_offsets = np.array(angle_offsets)
            # check that it is a 2D array with shape (N, 3)
            if angle_offsets.ndim != 1:
                angle_offsets = np.squeeze(angle_offsets)
            self.angle_offsets = angle_offsets
        if position_offsets is not None:
            if callable(position_offsets):
                # get the function output
                position_offsets = position_offsets()
            if isinstance(position_offsets, (int, float)):
                # assume this is a thrust velocity
                position_offsets = np.array([[0, 0, position_offsets]])
            elif isinstance(position_offsets, list):
                # make into an array
                position_offsets = np.array(position_offsets)
            # check that it is a 2D array with shape (N, 3)
            if position_offsets.ndim == 1:
                position_offsets = np.array([position_offsets])
            self.position_offsets = position_offsets
        self.relative_translation = relative_translation

    def clear_motion(self):
        for var in ['angle_offsets', 'position_offsets']:
            if var in dir(self):
                delattr(self, var)
        self.frame_num = 0


def rotate(arr, angle=np.pi/2):
    """Use matrix multiplication to rotate the 2-D vectors by the specified amount.

    Parameters
    ----------
    arr : np.ndarray
        The vector of 2-D values to be rotated by the specified amount.
    angle : float, default=np.pi/2
        The angle to rotate the vectors.
    """
    rot_matrix = np.array([[np.cos(angle), -np.sin(angle)],
                           [np.sin(angle),  np.cos(angle)]])
    return np.dot(arr, rot_matrix)

def combine_panels(panels, imgs, output=None):
    """Combine 4 TiltedPanel objects into the border of a square image.

    note that the position is based on this conversion:
        pos_conv = np.array(['left', 'front', 'right', 'back'])
    """
    # make an empty image if it wasn't provided
    if output is None:
        side_length = max([max(panel.new_width, panel.new_height) for panel in panels])
        output = np.zeros((side_length, side_length, 4), dtype='uint8')
    # add the projected panel values for each panel to the image
    for panel, img in zip(panels, imgs):
        height, width = panel.new_height, panel.new_width
        # breakpoint()
        if panel.position in [0, 1]:
            output[-height:, -width:] += panel.project_image(img)
        else:
            output[:height, :width] += panel.project_image(img)
    # fill the diagonal lines with 0
    output[np.arange(side_length), -np.arange(side_length) - 1] = 0
    output[np.arange(side_length), np.arange(side_length)] = 0
    return output

def print_progress(part, whole):
    import sys
    prop = float(part) / float(whole)
    sys.stdout.write('\r')
    sys.stdout.write('[%-20s] %d%%' % ('=' * int(20 * prop), 100 * prop))
    sys.stdout.flush()

def timestamp():
    now = datetime.now()
    return now.strftime("%Y_%m_%d_%H_%M_%S")


if __name__ == "__main__":
    # track for a while and print the heading. give 'dummy' (the default),
    # 'auto' for the first camera, or the path to a video
    source = sys.argv[1] if len(sys.argv) > 1 else 'dummy'
    cam = Camera()
    cam.start(source, display=False)
    try:
        for num in range(600):
            time.sleep(1/60.)
            heading = cam.update_heading()
            if num % 30 == 0:
                print(f"heading = {np.degrees(float(heading)):7.2f} degrees")
    finally:
        cam.close()
