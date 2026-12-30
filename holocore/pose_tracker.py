"""Body and head from a pose model, next to the tracking by the rings.

The heading that closes the loop is found on the two rings, on the
CPU, in well under a millisecond a frame. A pose model (DeepLabCut,
run by DeepLabCut-live) finds points on the fly instead: the ends of
the body and of the head. From them come a second measure of the
heading and, what the rings cannot give, the angle of the head to the
body. It is slower, and how much slower depends on the graphics card,
so it runs here in a thread of its own on the newest frame, and the
closed loop does not wait for it:

    camera.pose = PoseThread(camera, DLCPose('path/to/exported_model'))
    camera.pose.start()

Then camera.head_angle and camera.pose_heading (radians, nan when the
model is not sure) are the newest values, and in a script made with
holocore.build the signals head_angle and pose_heading can be
recorded or used in a trigger:  exp.record('head_angle').

THIS IS A SKELETON. What is here was run with a stand-in for the model
(FakePose, which knows where the synthetic fly points). The part that
calls DeepLabCut-live (DLCPose) has not run: there was no model and no
graphics card for it when it was written (2026-12-26).

PLACEHOLDER(user): to finish it, these are needed from you:
  - the exported super_fly model (the folder that DeepLabCut-live
    loads), and a computer with the graphics card to run it
  - the names of its points for the four ends below (POINTS)
  - whether the heading of the model should be able to close the loop
    in place of the rings (now it is only measured and recorded)

To find out how fast the model is on a computer, before anything else:

    python -m holocore.pose_tracker benchmark path/to/exported_model fly.mp4

prints how many frames a second it does, which answers whether 120 a
second is within reach there.
"""
import sys
import threading
import time

import numpy as np

# PLACEHOLDER(user): the names of the points of the super_fly model. These
# are guesses. The body axis runs from body_back to body_front, the axis
# of the head from head_back to head_front.
POINTS = {'body_back': 'abdomen', 'body_front': 'thorax',
          'head_back': 'neck', 'head_front': 'head'}
# a point that the model is less sure of than this counts as not found
MIN_LIKELIHOOD = .6


def wrap(angle):
    """An angle between -pi and pi."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def axis_angle(back, front):
    """The direction from one point to another in the picture (radians),
    counted as the ring tracking counts the heading: the direction of
    the head in the picture less a quarter turn."""
    return wrap(np.arctan2(front[1] - back[1], front[0] - back[0]) - np.pi / 2)


def angles_from_points(points, min_likelihood=MIN_LIKELIHOOD):
    """The heading and the head angle from the points of one frame.

    Parameters
    ----------
    points : dict
        For each of body_back, body_front, head_back and head_front:
        (x, y, likelihood) in pixels of the frame.
    min_likelihood : float
        Below this a point counts as not found.

    Returns
    -------
    heading : float
        The direction of the body axis (radians), as the ring tracking
        counts it, or nan.
    head_angle : float
        The direction of the head less that of the body (radians,
        between -pi and pi; positive is the same way round as a growing
        heading), or nan.
    """
    def found(*names):
        return all(name in points and points[name][2] >= min_likelihood for name in names)
    heading, head_angle = np.nan, np.nan
    if found('body_back', 'body_front'):
        heading = float(axis_angle(points['body_back'], points['body_front']))
        if found('head_back', 'head_front'):
            head = axis_angle(points['head_back'], points['head_front'])
            head_angle = float(wrap(head - heading))
    return heading, head_angle


class FakePose():
    """A stand-in for the model, for the synthetic fly: it puts the
    points where the fly is, with the head turned by a known angle.

    Parameters
    ----------
    video : holocore.camera.SyntheticFly
    head_turn : function, default=None
        The angle of the head to the body (radians) as a function of
        the time in seconds. By default it swings by 10 degrees.
    delay : float, default=0.
        How long each frame takes it, in seconds, to play a slow model.
    """
    def __init__(self, video, head_turn=None, delay=0.):
        self.video = video
        self.head_turn = head_turn or (lambda t: np.radians(10.) * np.sin(2 * np.pi * .5 * t))
        self.delay = delay

    def points(self, frame):
        video = self.video
        heading = video.heading
        if not np.isfinite(heading):
            return {}
        if self.delay:
            time.sleep(self.delay)
        cx, cy = video.width / 2., video.height / 2.
        ang = heading + np.pi / 2            # the direction of the head in the picture
        ahead = np.array([np.cos(ang), np.sin(ang)])
        turn = self.head_turn(video.frame_num / video.inputfps)
        head_dir = np.array([np.cos(ang + turn), np.sin(ang + turn)])
        neck = np.array([cx, cy]) + .7 * video.head_length * ahead
        return {'body_back': (*(np.array([cx, cy]) - .8 * video.tail_length * ahead), 1.),
                'body_front': (*neck, 1.),
                'head_back': (*neck, 1.),
                'head_front': (*(neck + .3 * video.head_length * head_dir), 1.)}


class DLCPose():
    """The points of a frame from a DeepLabCut model, through
    DeepLabCut-live. Not run yet (see the top of this file).

    Parameters
    ----------
    model_path : str
        The folder of the exported model.
    points : dict, default=POINTS
        The name that the model has for each of body_back, body_front,
        head_back and head_front.
    **options
        More arguments for dlclive.DLCLive, like resize=.5 or
        cropping=[x1, x2, y1, y2], which make it quicker.
    """
    def __init__(self, model_path, points=None, **options):
        try:
            from dlclive import DLCLive
        except ImportError as err:
            raise RuntimeError("DeepLabCut-live is not installed (pip install deeplabcut-live), "
                               "so the pose model cannot run") from err
        self.names = dict(POINTS if points is None else points)
        self.model = DLCLive(model_path, display=False, **options)
        self.started = False
        self.index = None

    def points(self, frame):
        frame = np.asarray(frame)
        if frame.ndim == 2:
            # the models are trained on pictures with three colors
            frame = np.repeat(frame[..., None], 3, axis=2)
        if not self.started:
            self.model.init_inference(frame)
            self.started = True
            parts = list(self.model.cfg['all_joints_names'])
            missing = [name for name in self.names.values() if name not in parts]
            if missing:
                raise ValueError(f"the model has no point called {', '.join(missing)}. It has: {', '.join(parts)}. "
                                 "Set POINTS in holocore/pose_tracker.py, or give points=")
            self.index = {key: parts.index(name) for key, name in self.names.items()}
        pose = self.model.get_pose(frame)       # one row for each point: x, y, likelihood
        return {key: tuple(float(val) for val in pose[num]) for key, num in self.index.items()}


class PoseThread():
    """Runs a pose model on the newest frame of the camera, over and
    over, and keeps the newest angles on the camera.

    Parameters
    ----------
    camera : holocore.camera.Camera
    model : DLCPose or FakePose
        Anything with points(frame).

    Attributes
    ----------
    rate : float
        How many frames a second the model has done lately.
    """
    def __init__(self, camera, model):
        self.camera, self.model = camera, model
        self.rate = 0.
        self.running = False
        self.thread = None
        camera.head_angle, camera.pose_heading, camera.pose_time = np.nan, np.nan, 0.

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        camera = self.camera
        last, done, since = None, 0, time.perf_counter()
        while self.running:
            frame = camera.frame
            if frame is None or frame is last:
                time.sleep(.001)      # no new frame yet
                continue
            last = frame
            try:
                heading, head_angle = angles_from_points(self.model.points(frame))
            except Exception as err:
                print(f"the pose model stopped: {err}")
                self.running = False
                break
            camera.pose_heading, camera.head_angle, camera.pose_time = heading, head_angle, time.time()
            done += 1
            now = time.perf_counter()
            if now - since >= 1.:
                self.rate, done, since = done / (now - since), 0, now

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(2.)
        self.camera.head_angle, self.camera.pose_heading = np.nan, np.nan


def benchmark(model_path, video_fn, frames=300, **options):
    """How fast the model is on this computer: frames a second over the
    first frames of a video. Not run yet (it needs the model)."""
    from holocore.camera import FFmpegReader
    model = DLCPose(model_path, **options)
    reader = FFmpegReader(video_fn)
    model.points(next(reader))           # loading the model is not counted
    times = []
    for num, frame in zip(range(frames), reader):
        start = time.perf_counter()
        model.points(frame)
        times.append(time.perf_counter() - start)
    reader.close()
    times = np.array(times)
    print(f"{len(times)} frames of {reader.width} x {reader.height}: {1 / np.median(times):.0f} frames a second "
          f"(median {1000 * np.median(times):.1f} ms a frame, slowest {1000 * times.max():.1f} ms)")
    return times


if __name__ == '__main__':
    if len(sys.argv) >= 4 and sys.argv[1] == 'benchmark':
        benchmark(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)
