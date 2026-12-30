"""The link from the program that shows the stimulus to the GUI.

run_gui.py opens the GUI, which starts run_magno.py as its own
process and listens for it. Over this link go, about 30 times a
second, the newest video frame of the fly, the tracking data, a small
picture of each viewport and what the scheduler is doing. Commands
come back: start an experiment, abort, quit.

Everything here runs in the stimulus program. Sending is done in a
thread, so a slow GUI cannot hold up a frame of the stimulus.

In an experiment, hc.gui.set(surround='ring', traces='vertical')
sets display options of the GUI. Without a GUI it does nothing.
"""
import os
import threading
import time

import numpy as np


class GuiLink():
    def __init__(self):
        self.conn = None
        self.lost = False
        self.lock = threading.Lock()
        self.options = {}
        self.rate = 30.
        self.texture_size = 192
        self.idle_heading = None
        self.idle_extra = {}
        self.config_checked = 0.

    def connected(self):
        return self.conn is not None

    def start(self, address, camera, window, scheduler, rate=30., texture_size=192):
        """Connect to the GUI and start sending.

        Parameters
        ----------
        address : str
            Where the GUI listens, like '127.0.0.1:50123'. The key for it is
            in the environment variable HOLOCUBE_GUI_KEY.
        camera, window, scheduler
            The hc objects.
        rate : float, default=30.
            How many times a second to send.
        texture_size : int, default=192
            The side of the small picture of each viewport.
        """
        from multiprocessing.connection import Client
        import pyglet
        host, port = address.rsplit(':', 1)
        key = os.environ.get('HOLOCUBE_GUI_KEY', '').encode('ascii') or None
        self.camera, self.window, self.scheduler = camera, window, scheduler
        self.rate, self.texture_size = float(rate), int(texture_size)
        self.conn = Client((host, int(port)), authkey=key)
        camera.attach_display(self.signal)
        self.send(hello=self.describe())
        if self.options:
            self.send(options=dict(self.options))
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        pyglet.clock.schedule_interval(self.poll, 1 / 30.)

    def describe(self):
        """What the GUI needs to know once, to set itself up."""
        camera = self.camera
        return {'height': int(camera.height), 'width': int(camera.width),
                'framerate': float(camera.framerate),
                'config_fn': str(camera.config_fn),
                'wing_analysis': bool(camera.wing_analysis),
                'source': str(camera.get_source_name()),
                'camera_settings': camera.settings.describe(),
                'viewports': self.window.viewport_info(),
                'texture_size': self.texture_size,
                'experiments': [exp.name for exp in self.scheduler.exps]}

    def send(self, **message):
        """Send a message to the GUI. Returns whether it went."""
        with self.lock:
            if self.conn is None:
                return False
            try:
                self.conn.send(message)
                return True
            except (OSError, EOFError, ValueError):
                self.conn = None
                self.lost = True
                return False

    def signal(self, **signal):
        """What the camera calls with news for the display, like reset=True."""
        self.send(**signal)

    def set(self, **options):
        """Set display options of the GUI, as in
        hc.gui.set(surround='ring', subjective=True). They are kept if
        the GUI is not connected yet, and ignored if there is none."""
        self.options.update(options)
        self.send(options=options)

    def video_frame(self):
        """The newest frame as the display shows it: turned on its
        side and cut to the square in the middle."""
        from holocore.camera import cp, cupy_loaded
        camera = self.camera
        frame = camera.frame
        if frame is None:
            return None
        if frame.ndim == 1:
            frame = frame.reshape(camera.height, camera.width)
        elif frame.ndim > 2:
            frame = frame[..., 0]
        start = (camera.width - camera.height) // 2
        frame = frame.T[start:camera.width - start, :camera.width - 2 * start]
        if cupy_loaded and isinstance(frame, cp.ndarray):
            frame = cp.asnumpy(frame)
        return np.ascontiguousarray(frame)

    def tracking_data(self):
        """The headings and so on since the last time, as arrays."""
        from holocore.camera import cp, cupy_loaded
        data = {}
        store = self.camera.display_data
        for key in list(store.keys()):
            vals, store[key] = store[key], []
            if cupy_loaded:
                vals = [cp.asnumpy(val) if isinstance(val, cp.ndarray) else val for val in vals]
            data[key] = [np.atleast_1d(np.asarray(val)) for val in vals]
        # between experiments nothing tracks the fly, so show the heading
        # that poll measured in the newest frame
        heading = self.idle_heading
        if len(data.get('heading', [])) == 0 and heading is not None and np.isfinite(heading):
            data['heading'] = [np.array([heading])]
            data['heading_smooth'] = [np.array([heading])]
            extra = self.idle_extra
            if extra.get('com_shift') is not None:
                data['com_shift'] = [np.array([extra['com_shift']], dtype=float)]
            if extra.get('wings') is not None:
                data['wing_left'] = [np.array([extra['wings'][0]])]
                data['wing_right'] = [np.array([extra['wings'][1]])]
        return data

    def state(self):
        """What the scheduler is doing."""
        sched = self.scheduler
        exp = sched.running_exp
        test = sched.test_list[0] if sched.test_list else None
        return {'experiment': exp.name if exp is not None else None,
                'test': int(sched.test_num),
                'num_tests': int(exp.num_tests) if exp is not None else 0,
                'kind': getattr(test, 'kind', ''),
                'frame': int(sched.frame),
                'storing': bool(self.camera.storing),
                'time': time.time()}

    def run(self):
        """Keep sending frames until the link is gone."""
        interval = 1. / self.rate
        while self.conn is not None:
            started = time.perf_counter()
            try:
                message = {'frame': self.video_frame(), 'data': self.tracking_data(),
                           'strip': self.window.grab_viewports(self.texture_size),
                           'state': self.state()}
            except Exception as err:
                # never let the display stop an experiment
                print(f"problem collecting data for the GUI: {err!r}")
                time.sleep(1)
                continue
            if message['frame'] is not None:
                self.send(**message)
            time.sleep(max(interval - (time.perf_counter() - started), .001))

    def poll(self, dt=0):
        """Carry out the commands of the GUI. Called by the pyglet
        clock, so that they run between the frames of the stimulus."""
        if self.lost:
            # the GUI is gone, and with it the way to stop this program
            self.lost = False
            print("the GUI has closed")
            self.scheduler.quit_all()
            return
        # settings that were changed in the display count right away
        # between experiments (during one, from the next test on)
        now = time.time()
        if now - self.config_checked > .5:
            self.config_checked = now
            try:
                self.camera.config_changed()
            except Exception as err:
                print(f"could not read the changed settings: {err!r}")
        # a heading for the display while no experiment is tracking the fly.
        # It is measured here, between frames, and not in the thread
        camera = self.camera
        if camera.capturing and time.time() - camera.last_update > .25:
            heading = camera.measure_heading()
            # the wing strokes too, so that the wing ring and the hinges
            # can be set while looking at them
            self.idle_extra = {'com_shift': camera.measured_shift, 'wings': None}
            if camera.wing_analysis:
                self.idle_extra['wings'] = camera.measure_wings(heading)
            self.idle_heading = heading
        else:
            self.idle_heading = None
        while self.conn is not None:
            try:
                if not self.conn.poll():
                    break
                command = self.conn.recv()
            except (OSError, EOFError, ValueError):
                self.conn = None
                self.lost = True
                break
            self.execute(command)

    def camera_setting(self, name, value):
        """Change a setting of the camera for the camera menu of the GUI,
        and tell it how the settings are afterwards (the range of one can
        depend on the value of another). Not during an experiment."""
        settings = self.camera.settings
        note = ''
        if self.scheduler.running_exp is not None or self.camera.storing:
            note = "the camera settings stay as they are during an experiment"
        else:
            try:
                settings.set(name, value)
            except Exception as err:
                note = str(err) if isinstance(err, (ValueError, KeyError)) else repr(err)
        described = settings.describe()
        if note:
            described['note'] = note
            print(f"camera setting {name} = {value!r}: {note}")
        described['framerate'] = float(self.camera.framerate)
        self.send(camera_settings=described)

    def execute(self, command):
        name = command.get('command')
        try:
            if name == 'begin':
                self.scheduler.begin_exp(int(command['experiment']))
            elif name == 'abort':
                self.scheduler.abort_exp()
            elif name == 'quit':
                self.scheduler.quit_all()
            elif name == 'import_config':
                self.camera.import_config()
            elif name == 'camera_setting':
                self.camera_setting(command.get('setting'), command.get('value'))
            elif name == 'camera_settings':
                self.send(camera_settings=self.camera.settings.describe())
            else:
                print(f"the GUI sent a command that is not known: {name}")
        except Exception as err:
            print(f"problem with the command {name} from the GUI: {err!r}")
