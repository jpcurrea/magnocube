"""Play back a recorded experiment.

    python run_gui.py --play data/revolving_fbar/2026_12_24_13_30_21.h5

shows the video of the fly, the tracking data and the stimulus as
they were at each frame of the video. Three things here make that
work:

- Recording reads the data file: the record of the video frames
  (which test and which heading each one belongs to), the headings,
  the parameters of each test, and what was stored about the run.
- VideoReader gives any frame of the video, exactly that frame.
- Replayer sets the stimuli to a moment of the recording. It runs the
  experiment script that was stored with the data, seeded as it was,
  and steps through a test with the headings and the angles of the
  virtual objects (like bar_orientation) that were stored, in place of
  a camera. So what is drawn comes from the sealed data and not from
  tracking the video again.

The window (holocore.gui) reads the video and the data itself, and
starts this module as a program of its own for the stimulus:

    python -m holocore.playback FILE --gui HOST:PORT

That program draws the viewports into a buffer, off screen, each time
the window asks for a frame, and sends back the small pictures of the
viewports for the surround.

What it cannot know: each test is played from its own start, so a
script that carries something from one test into the next, other
than through virtual objects whose angles are stored, is only right
when played straight through. And the stimulus code is holocore as it
is now; the program says so if it has changed since the recording.
"""
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types

import numpy as np

# datasets with one value per test that describe the timing, not the stimulus
NOT_PARAMETERS = ('is_test', 'start_test', 'stop_test')


def as_text(value):
    return value.decode('utf-8') if isinstance(value, bytes) else str(value)


def display_frame(frame):
    """A video frame as the display shows it: turned on its side and
    cut to the square in the middle (as the live window does)."""
    if frame.ndim > 2:
        frame = frame[..., 0]
    height, width = frame.shape
    start = max(0, (width - height) // 2)
    frame = frame.T[start:width - start, :width - 2 * start]
    return np.ascontiguousarray(frame)


class Recording():
    """The data file of a recorded experiment.

    Parameters
    ----------
    fn : str
        The h5 file that TrackingTrial saved.

    Attributes
    ----------
    time, event, test, sample : np.ndarray
        One entry per video frame, as in the group video_frames: when it
        arrived, the events flagged on it, the row of its test (-1
        between tests) and the column of its heading in that row.
    heading, heading_smooth : np.ndarray, shape (tests, samples)
        The headings of each test (radians, as the camera gives them).
    params : dict
        The datasets with one value per test, like bar_gain.
    arrays : dict
        The datasets with one row per test, like bar_orientation.
    provenance : dict or None
        What was stored about the run: the seeds, the order of the
        tests, the text of the script and the list of source files.
    wings : tuple of np.ndarray or None
        The stroke of the left and of the right wing with every heading
        (radians), if the experiment stored them: one that uses the
        wings does, and so does exp.record('wing_left', 'wing_right').
    """

    def __init__(self, fn):
        import h5py
        self.fn = os.path.abspath(fn)
        with h5py.File(self.fn, 'r') as file:
            if 'video_frames' not in file:
                raise ValueError(
                    f"{fn} has no record of its video frames, so it cannot be lined up with "
                    "its video. Recordings made with run_magno.py have one.")
            grp = file['video_frames']
            self.time = np.asarray(grp['time'], dtype=float)
            self.event = np.asarray(grp['event']).astype(int)
            self.test = np.asarray(grp['test']).astype(int)
            self.sample = np.asarray(grp['sample']).astype(int)
            self.event_codes = json.loads(as_text(grp.attrs.get('event_codes', '{}')))
            video_name = as_text(grp.attrs.get('video_fn', ''))
            self.attrs = {key: file.attrs[key] for key in file.attrs.keys()}
            self.heading = self.table(file, 'camera_heading')
            self.heading_smooth = self.table(file, 'camera_heading_smooth')
            if self.heading_smooth.shape != self.heading.shape:
                smooth = self.heading_smooth
                if smooth.ndim == 2 and len(smooth) == len(self.heading) and 0 < smooth.shape[1] < self.heading.shape[1]:
                    # a few are missing: the rows are filled up at their ends
                    self.heading_smooth = np.full(self.heading.shape, np.nan)
                    self.heading_smooth[:, :smooth.shape[1]] = smooth
                else:
                    self.heading_smooth = self.heading
            self.n_tests = len(self.heading)
            # a rest can store a row too: is_test says which rows are tests
            self.is_test = np.ones(self.n_tests, dtype=bool)
            if 'is_test' in file:
                marks = np.atleast_1d(np.asarray(file['is_test'])).astype(bool)
                if len(marks) == self.n_tests:
                    self.is_test = marks
            self.count = int(self.is_test.sum())
            # a run that was stopped in its first test has no rows: its
            # arrays are the one test and its parameters single values
            single = 'camera_heading' in file and file['camera_heading'].ndim == 1
            self.params, self.arrays = {}, {}
            self.positions = {}   # the datasets with an x, y and z for each heading
            for key, item in file.items():
                if not isinstance(item, h5py.Dataset):
                    continue
                if single:
                    if item.ndim == 0 and key not in NOT_PARAMETERS:
                        self.params[key] = np.asarray(item)[None]
                    elif item.ndim == 1 and item.shape[0] == self.heading.shape[1] and item.dtype.kind in 'fiub':
                        self.arrays[key] = np.asarray(item, dtype=float)[None]
                elif item.ndim == 0 or item.shape[0] != self.n_tests:
                    continue
                elif item.ndim == 1 and key not in NOT_PARAMETERS:
                    self.params[key] = np.asarray(item)
                elif item.ndim == 2:
                    self.arrays[key] = np.asarray(item, dtype=float)
                elif item.ndim == 3 and item.shape[2] == 3:
                    self.positions[key] = np.asarray(item, dtype=float)
            # the wing strokes, which holocore.build stores in radians
            self.wings = None
            if all(key in self.arrays and self.arrays[key].shape == self.heading.shape
                   for key in ('wing_left', 'wing_right')):
                self.wings = tuple(self.arrays[key] for key in ('wing_left', 'wing_right'))
            self.provenance = None
            if 'provenance' in file:
                grp = file['provenance']
                prov = {key: as_text(grp.attrs[key]) for key in grp.attrs.keys()}
                prov['test_order'] = np.asarray(grp['test_order']).astype(int).tolist()
                prov['script_source'] = as_text(grp['script_source'][()])
                prov['sources'] = json.loads(as_text(grp['sources'][()]))
                prov['config'] = json.loads(as_text(grp['config'][()])) if 'config' in grp else {}
                self.provenance = prov
        if not video_name:
            video_name = as_text(self.attrs.get('video_fn', ''))
        # the video is looked for next to the data file, where it was stored
        given = video_name.replace('\\', '/')
        video_name = os.path.basename(given)
        if not video_name:
            video_name = os.path.splitext(os.path.basename(self.fn))[0] + '.mp4'
        folder = os.path.dirname(self.fn)
        self.video_fn = os.path.join(folder, video_name)
        if not os.path.exists(self.video_fn):
            # a playback file that was made afterwards for a recording of
            # magnocube (holocore.old_recordings) is in a folder next to its video
            for other in (os.path.normpath(os.path.join(folder, given)), os.path.join(os.path.dirname(folder), video_name)):
                if not os.path.isabs(given) and os.path.exists(other):
                    self.video_fn = other
                    break
        self.n_frames = len(self.time)
        self.n_samples = self.heading.shape[1] if self.heading.ndim == 2 else 0
        # the first and the last video frame of each test
        self.spans = []
        for row in range(self.n_tests):
            inds = np.flatnonzero(self.test == row)
            self.spans.append((int(inds[0]), int(inds[-1])) if len(inds) else None)
        self.aborted = bool(np.any(self.event & self.event_codes.get('ABORT', 16)))

    @staticmethod
    def table(file, key):
        """A dataset with one row per test, or an empty one."""
        if key in file and file[key].ndim == 2:
            return np.asarray(file[key], dtype=float)
        if key in file and file[key].ndim == 1 and file[key].shape[0]:
            # a single test, stopped before it was done
            return np.asarray(file[key], dtype=float)[None]
        return np.zeros((0, 0))

    def position(self, index):
        """The test (row) and the heading (column) of a video frame, or
        (-1, -1) for a frame between tests."""
        index = int(np.clip(index, 0, max(self.n_frames - 1, 0)))
        if self.n_frames == 0:
            return -1, -1
        row = int(self.test[index])
        if row < 0 or row >= self.n_tests or self.n_samples == 0:
            return -1, -1
        return row, int(np.clip(self.sample[index], 0, self.n_samples - 1))

    def number(self, row):
        """Which test a row is, counting from 1 and only the tests: 0
        for a row of a rest."""
        if row < 0 or row >= self.n_tests or not self.is_test[row]:
            return 0
        return int(self.is_test[:row + 1].sum())

    def seconds(self, index):
        """The time of a video frame since the first one."""
        if self.n_frames == 0:
            return 0.
        return float(self.time[int(np.clip(index, 0, self.n_frames - 1))] - self.time[0])

    def frame_at(self, seconds):
        """The video frame that was the newest at this time."""
        index = np.searchsorted(self.time - self.time[0], seconds, side='right') - 1
        return int(np.clip(index, 0, max(self.n_frames - 1, 0)))

    def describe(self, row):
        """The parameters of a test, like 'bar_gain 0  bg_gain -1'."""
        if row < 0 or row >= self.n_tests:
            return ''
        parts = []
        for key in sorted(self.params):
            val = self.params[key][row]
            if isinstance(val, bytes):
                val = val.decode('utf-8', 'replace')
                if not val:
                    continue
            elif isinstance(val, (bool, np.bool_)):
                if key.endswith('_shown'):
                    continue   # a stimulus that is not shown has no gain: that says it
            elif isinstance(val, (float, np.floating)):
                if np.isnan(val):
                    continue   # nothing was given for this test
                val = f"{val:.4g}"
            parts.append(f"{key} {val}")
        return '   '.join(parts)

    def tracking_config(self):
        """The text of a config file for the video display with the
        tracking settings of this recording, as far as they were kept."""
        from holocore.camera import default_config
        import configparser
        config = configparser.ConfigParser()
        config.read_string(default_config)
        stored = self.provenance['config'] if self.provenance else {}
        for key, val in stored.items():
            parts = key.split('.')
            if parts[0] == 'tracking' and len(parts) == 3:
                if parts[1] not in config:
                    config[parts[1]] = {}
                config[parts[1]][parts[2]] = str(val)
        for key in ('thresh', 'inner_r', 'outer_r', 'wing_r', 'invert'):
            if key in self.attrs:
                val = self.attrs[key]
                config['video_parameters'][key] = str(bool(val)) if key == 'invert' else f"{float(val):g}"
        # how the wing strokes were measured, so that their lines are drawn so
        if 'wing_angles_about' in self.attrs:
            about = as_text(self.attrs['wing_angles_about'])
            config['video_parameters']['wing_about_hinges'] = str(about == 'hinges')
        for side in ('left', 'right'):
            if f'wing_hinge_{side}' in self.attrs:
                hinge = np.asarray(self.attrs[f'wing_hinge_{side}'], dtype=float).ravel()[:2]
                config['fly_markers'][f'wing_hinge_{side}'] = ','.join(f"{val:g}" for val in hinge)
        return config


_grids = {}


def center_of_mass(frame, thresh, invert=True):
    """Where the fly is in a video frame, as the tracking found it.

    The data file does not hold the center of mass, so it is measured
    again from the frame, as Camera.measure_heading does: the mean
    place of the pixels beyond the threshold, within the largest circle
    that fits the frame.

    Parameters
    ----------
    frame : np.ndarray, shape (height, width)
        The video frame as the camera gave it.
    thresh : float
        The threshold of the tracking.
    invert : bool, default=True
        Whether the fly is darker than the background.

    Returns
    -------
    np.ndarray, shape (2,)
        The com_shift of the video display: minus y and minus x from
        the center of the frame, in pixels. Zeros if nothing is found.
    """
    if frame.ndim > 2:
        frame = frame[..., 0]
    if frame.shape not in _grids:
        height, width = frame.shape
        xs, ys = np.meshgrid(np.arange(width) - width / 2, np.arange(height) - height / 2)
        _grids[frame.shape] = xs, ys, np.hypot(xs, ys) < min(width, height) / 2
    xs, ys, within = _grids[frame.shape]
    mask = ((frame < thresh) if invert else (frame > thresh)) & within
    if not mask.any():
        return np.zeros(2)
    return -np.array([ys[mask].mean(), xs[mask].mean()])


_passthrough = None


def passthrough_option(ffmpeg):
    """The option that makes ffmpeg hand out the frames as they are,
    without adding or dropping any to even out the timing. Its name
    changed between versions."""
    global _passthrough
    if _passthrough is None:
        text = subprocess.run([ffmpeg, '-hide_banner', '-h', 'full'], capture_output=True,
                              text=True, errors='replace').stdout
        _passthrough = ['-fps_mode', 'passthrough'] if '-fps_mode' in text else ['-vsync', '0']
    return _passthrough


class VideoReader():
    """Read any frame of a video, exactly that frame, through ffmpeg.

    Frames that follow one another come from one ffmpeg that keeps
    running, which is fast. For a jump, ffmpeg is started again at the
    new place.

    Parameters
    ----------
    fn : str
        The video file.
    skip : int, default=60
        Up to this many frames ahead are read and dropped rather than
        starting ffmpeg again, because that takes longer.
    """

    def __init__(self, fn, skip=60):
        if not os.path.exists(fn):
            raise FileNotFoundError(f"cannot find the video {fn}")
        self.fn, self.skip = fn, int(skip)
        self.ffmpeg = shutil.which('ffmpeg')
        ffprobe = shutil.which('ffprobe')
        if self.ffmpeg is None or ffprobe is None:
            raise RuntimeError("reading a video needs ffmpeg and ffprobe on the path")
        cmd = [ffprobe, '-v', 'error', '-select_streams', 'v:0', '-show_entries',
               'stream=width,height,r_frame_rate,nb_frames', '-of', 'default=nw=1', fn]
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        info = dict(line.strip().split('=', 1) for line in out.splitlines() if '=' in line)
        self.width, self.height = int(info['width']), int(info['height'])
        num, _, den = info['r_frame_rate'].partition('/')
        self.fps = float(num) / float(den or 1)
        self.n_frames = int(info['nb_frames']) if info.get('nb_frames', '').isdigit() else None
        self.framesize = self.width * self.height * 3
        self.proc = None
        self.pos = 0        # the frame that the running ffmpeg gives next
        self.last = None    # (index, frame) of the frame read last

    def start(self, index):
        """Start ffmpeg so that the first frame it gives is this one."""
        self.stop()
        cmd = [self.ffmpeg, '-loglevel', 'error']
        if index > 0:
            # ffmpeg decodes from the key frame before this time and drops
            # what comes before it. Half a frame early, so that rounding
            # cannot land on the frame after
            cmd += ['-ss', f"{(index - .5) / self.fps:.6f}"]
        cmd += ['-i', self.fn] + passthrough_option(self.ffmpeg)
        cmd += ['-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
        flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     bufsize=self.framesize, creationflags=flags)
        self.pos = index

    def read(self, index):
        """Frame number index (from 0), as an array of shape (height,
        width): the red channel, as the camera reads a video. None past
        the end of the video."""
        index = int(index)
        if self.last is not None and self.last[0] == index:
            return self.last[1]
        if self.proc is None or index < self.pos or index > self.pos + self.skip:
            self.start(index)
        frame = None
        while self.pos <= index:
            data = self.proc.stdout.read(self.framesize)
            if len(data) < self.framesize:
                self.stop()
                return None
            self.pos += 1
            if self.pos > index:
                frame = np.frombuffer(data, dtype='uint8').reshape(self.height, self.width, 3)
                frame = np.array(frame[..., 0])
        self.last = (index, frame)
        return frame

    def stop(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.stdout.close()
            self.proc.wait()
            self.proc = None

    close = stop

    def __del__(self):
        try:
            self.stop()
        except Exception:
            pass


class Replayer():
    """Set the stimuli of an experiment as they were at a moment of
    its recording.

    The camera asks this for the heading (camera.playback), and
    TrackingTrial for the angle of each virtual object, while the
    functions of a test run as they did in the experiment. A test is
    run from its start up to the moment that is wanted, without
    drawing, so jumping forward in a test or to another test is quick
    and stepping back runs the test again from its start.

    Parameters
    ----------
    recording : Recording
    exp : holocore.schedulers.Experiment
        The experiment, loaded from the stored script.
    run_seed : int, default=None
        What the random number generators were seeded with when the
        experiment began.
    """

    def __init__(self, recording, exp, run_seed=None):
        self.rec = recording
        self.exp = exp
        self.run_seed = run_seed
        self.video_fn = recording.video_fn
        order = recording.provenance['test_order'] if recording.provenance else list(range(exp.num_tests))
        # the test of each row of the data, in the order that they ran. A
        # rest that stored a row is in between
        ordered = [exp.tests[ind] for ind in order if ind < len(exp.tests)]
        rest = exp.rest[0] if getattr(exp, 'rest', None) else None
        self.tests = []
        for is_test in recording.is_test:
            self.tests.append(ordered.pop(0) if is_test and ordered else rest)
        self.tests += ordered
        self.row, self.frame = -1, 0      # the test that is set up, and the frames of it that have run
        self.position = (-1, 0)           # the row and the column that the camera is asked about
        self.in_middle = False
        self.started = False
        self.last_heading = np.nan
        # which dataset has the angles of which virtual object: the script
        # says so where it stores them, as in
        # {'bar_orientation': tracker.virtual_objects['bar'].get_angles}
        self.datasets = {}
        self.position_datasets = {}   # and the same for its positions
        for test in exp.tests:
            for func, args in test.ends:
                if getattr(func, '__name__', '') != 'add_test_data':
                    continue
                for arg in args:
                    if not isinstance(arg, dict):
                        continue
                    for key, val in arg.items():
                        if getattr(val, '__name__', '') == 'get_angles' and hasattr(val, '__self__'):
                            self.datasets[id(val.__self__)] = key
                        if getattr(val, '__name__', '') == 'get_positions' and hasattr(val, '__self__'):
                            self.position_datasets[id(val.__self__)] = key

    # what the camera and the tracker ask during a playback
    def heading(self):
        """The heading that the camera gave at this moment: the
        smoothed one where there is one, because that is what
        update_heading returns with the Kalman filter on."""
        row, sample = self.position
        if 0 <= row < self.rec.n_tests and self.rec.n_samples:
            col = min(max(sample, 0), self.rec.n_samples - 1)
            val = float(self.rec.heading_smooth[row, col])
            if not np.isfinite(val):
                val = float(self.rec.heading[row, col])
            if np.isfinite(val):
                self.last_heading = val
        return self.last_heading

    def object_angle(self, obj):
        """The stored angle of a virtual object at this moment, or None
        if its angles were not stored."""
        if not self.in_middle:
            return None
        key = self.datasets.get(id(obj), f"{getattr(obj, 'name', None)}_orientation")
        arr = self.rec.arrays.get(key)
        row, sample = self.position
        if arr is None or not (0 <= row < len(arr)) or not (0 <= sample < arr.shape[1]):
            return None
        val = float(arr[row, sample])
        return val if np.isfinite(val) else None

    def value(self, key):
        """What a dataset with a value for every frame has at this
        moment, or None if there is no such dataset."""
        if not self.in_middle:
            return None
        arr = self.rec.arrays.get(key)
        row, sample = self.position
        if arr is None or arr.ndim != 2 or not (0 <= row < len(arr)) or not (0 <= sample < arr.shape[1]):
            return None
        val = float(arr[row, sample])
        return val if np.isfinite(val) else None

    def object_position(self, obj):
        """The stored position of a virtual object at this moment, or
        None if its positions were not stored."""
        if not self.in_middle:
            return None
        key = self.position_datasets.get(id(obj), f"{getattr(obj, 'name', None)}_position")
        arr = self.rec.positions.get(key)
        row, sample = self.position
        if arr is None or not (0 <= row < len(arr)) or not (0 <= sample < arr.shape[1]):
            return None
        val = arr[row, sample]
        return np.array(val, dtype=float) if np.all(np.isfinite(val)) else None

    # moving through the recording
    def begin(self):
        """What the experiment does before its first test."""
        if self.run_seed is not None:
            from holocore import provenance
            provenance.seed_everything(self.run_seed)
        self.position = (0, 0)
        self.exp.starts.do_frame(0)
        self.started = True

    def leave(self):
        """End the test that is set up, as the experiment does."""
        if self.row >= 0:
            self.tests[self.row].do_ends()
        self.row, self.frame = -1, 0

    def goto(self, row, sample):
        """Set the stimuli as they were when this heading of this test
        had just been measured. With a row of -1, as they were between
        tests."""
        if not self.started:
            self.begin()
        if row < 0 or row >= len(self.tests) or self.tests[row] is None:
            self.leave()
            return
        test = self.tests[row]
        # the heading in column s is the one that frame s + 1 of the test took
        target = int(min(max(sample + 1, 1), test.num_frames - 1))
        if row != self.row or target < self.frame:
            self.leave()
            self.row, self.frame = row, 0
            self.position = (row, 0)
            test.do_frame(0)
        self.in_middle = True
        try:
            while self.frame < target:
                self.frame += 1
                self.position = (row, self.frame - 1)
                test.do_frame(self.frame)
        finally:
            self.in_middle = False


def stored_file(recording, name, sha=None):
    """The bytes of a source file of the run from the store of the data
    folder, or None if there is no such store."""
    from holocore import provenance
    root = provenance.find_root(recording.fn)
    if root is None or recording.provenance is None:
        return None
    for item in recording.provenance['sources']:
        if (sha is not None and item['sha256'] == sha) or (sha is None and item['name'] == name):
            try:
                return provenance.ObjectStore(os.path.join(root, 'provenance', 'objects')).get(item['sha256'])
            except (OSError, ValueError):
                return None
    return None


def script_text(recording):
    """The experiment script as it ran, and whether that is certain: the
    copy in the store of the data folder if there is one (checked
    against its hash), or else the text kept in the data file."""
    from holocore import provenance
    prov = recording.provenance
    data = stored_file(recording, None, sha=prov['script_sha256'])
    if data is not None:
        return data.decode('utf-8'), True
    text = prov['script_source']
    same = provenance.sha256_bytes(text.encode('utf-8')) == prov['script_sha256']
    return text, same


def restore_modules(recording, temp):
    """Put the files of your own that the script of a recording
    imported (as for kinds added to holocore.build) where it finds
    them again: the copies in the store of the data folder, as they
    were. Returns the names of those that the store does not have."""
    prov = recording.provenance
    script = os.path.basename(prov['script'])
    target = os.path.join(temp, 'modules')
    missing = []
    for item in prov['sources']:
        name = os.path.basename(item['name'])
        if not item['name'].startswith('external/') or not name.endswith('.py') or name == script:
            continue
        data = stored_file(recording, item['name'])
        if data is None:
            missing.append(name)
            continue
        os.makedirs(target, exist_ok=True)
        with open(os.path.join(target, name), 'wb') as file:
            file.write(data)
    if os.path.isdir(target) and target not in sys.path:
        # before the folder of the experiments, where the file may have changed since
        sys.path.insert(0, target)
    return missing


def load_script(recording, scheduler, folder, temp=None):
    """Load the stored experiment script, seeded as it was, as if it
    were a file in folder. Returns its experiment."""
    from holocore import provenance
    prov = recording.provenance
    if temp is not None:
        missing = restore_modules(recording, temp)
        if missing:
            print(f"playback    - the script used {', '.join(missing)}, and the store of the data folder "
                  f"is not there to get the copy of that day: it is looked for in {folder}, as it is now")
    text, certain = script_text(recording)
    if not certain:
        print("playback    - the text of the script in the data file does not have the hash "
              "that was sealed (line endings can do this), and the store of the data folder "
              "is not there to get the exact copy")
    name = os.path.basename(prov['script'])
    module = types.ModuleType(os.path.splitext(name)[0])
    module.__file__ = os.path.join(folder, name)
    sys.modules[module.__name__] = module
    code = compile(text, module.__file__, 'exec')
    before = len(scheduler.exps)
    here = os.getcwd()
    if folder not in sys.path:
        sys.path.append(folder)
    os.chdir(folder)
    try:
        provenance.seed_everything(int(prov['load_seed']))
        exec(code, module.__dict__)
    finally:
        os.chdir(here)
    made = scheduler.exps[before:]
    for exp in made:
        if exp.name == prov['experiment']:
            return exp
    if len(made) == 1:
        return made[0]
    raise RuntimeError(f"the stored script did not make an experiment called {prov['experiment']}")


# the parts of holocore that show and store things, and draw no stimulus
NOT_DRAWING = ('gui.py', 'gui_link.py', 'playback.py', 'video_player_server.py', 'builder.py')


def changed_sources(recording):
    """The files of holocore that are not as they were for the recording
    (other than the ones that draw no stimulus)."""
    from holocore import provenance
    package = os.path.dirname(os.path.abspath(__file__))
    changed = []
    for item in recording.provenance['sources']:
        if not item['name'].startswith('holocore/') or item['name'].split('/', 1)[1] in NOT_DRAWING:
            continue
        path = os.path.join(package, item['name'].split('/', 1)[1])
        if not os.path.exists(path) or provenance.sha256_file(path) != item['sha256']:
            changed.append(item['name'])
    return changed


def find_viewport(recording, given, folder):
    """The config file of the viewports to draw with: the one given,
    the one of the recording, or the layout for a desk."""
    if given:
        return given, 'given'
    stored = recording.provenance['config'].get('run.viewport', '')
    name = os.path.basename(stored.replace('\\', '/'))
    for item in recording.provenance['sources']:
        if name and os.path.basename(item['name']) == name:
            data = stored_file(recording, item['name'])
            if data is not None:
                path = os.path.join(folder, name)
                with open(path, 'wb') as file:
                    file.write(data)
                return path, 'as recorded'
    if stored and os.path.exists(stored):
        return stored, 'the file the recording used, as it is now'
    beside = os.path.join(os.path.dirname(recording.fn), name)
    if name and os.path.exists(beside):
        return beside, 'the file next to the recording'
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, 'desk_viewport.config'), 'the desk layout, because the one of the recording was not found'


def start_engine(recording, viewport=None, experiments=None, temp=None):
    """Open the hidden stimulus window, load the stored script and
    return hc, the Replayer and a list of notes about how it went.
    temp is a folder for the files that this makes."""
    import pyglet
    import holocore.hc as hc
    prov = recording.provenance
    notes = []
    hc.control.start()
    hc.control.set_visible(False)
    viewport, which = find_viewport(recording, viewport, temp)
    hc.window.start(config_file=viewport, offscreen=True)
    notes.append(f"viewports: {os.path.basename(viewport)} ({which})")
    hc.arduino.start('dummy')
    hc.multiplexer.start('dummy')
    hc.daq.start('dummy', show=False)
    camera = hc.camera
    for key, kind in (('height', int), ('width', int), ('framerate', float)):
        if key in recording.attrs:
            setattr(camera, key, kind(recording.attrs[key]))
    freq = int(float(prov['config'].get('run.freq', 120)))
    hc.scheduler.start(hc.window, hc.control, randomize=False, default_rest_time=.1, freq=freq)
    pyglet.clock.unschedule(hc.scheduler.show_frame)

    # the camera answers from the recording while the script loads, too
    class Loading():
        video_fn = recording.video_fn

        def heading(self):
            return float(recording.heading[0, 0]) if recording.heading.size else float('nan')

        def object_angle(self, obj):
            return None

        def object_position(self, obj):
            return None

        def value(self, key):
            return None
    camera.playback = Loading()
    folder = os.path.abspath(experiments) if experiments else temp
    exp = load_script(recording, hc.scheduler, folder, temp)
    replayer = Replayer(recording, exp, run_seed=int(prov['run_seed']))
    camera.playback = replayer
    changed = changed_sources(recording)
    if changed:
        names = ', '.join(name.split('/', 1)[1] for name in changed[:4]) + (', ...' if len(changed) > 4 else '')
        notes.append(f"holocore has changed since this recording ({names}), so the stimulus "
                     f"is drawn by the code as it is now")
    notes.append(f"{prov['experiment']}: {recording.count} test{'s' * (recording.count != 1)}, script "
                 f"{prov['script_sha256'][:12]}, session seed {prov['session_seed']}")
    return hc, replayer, notes


def main(argv=None):
    """The program that draws the stimulus for the window."""
    import argparse
    import traceback
    from multiprocessing.connection import Client
    parser = argparse.ArgumentParser(
        prog='python -m holocore.playback',
        description="Draw the stimulus of a recorded experiment for the window of run_gui.py --play.")
    parser.add_argument('file', help="the h5 file of the recording")
    parser.add_argument('--gui', required=True, metavar='HOST:PORT', help="where the window listens")
    parser.add_argument('--viewport', default=None,
                        help="a viewport config file to draw with (default: the one of the recording)")
    parser.add_argument('--experiments', default=None,
                        help="the folder that the script ran in, if it reads other files from there")
    parser.add_argument('--size', type=int, default=192, help="the side of the picture of each viewport")
    parser.add_argument('--temp', default=None,
                        help="a folder for the few files this makes, that whoever started this removes "
                             "(default: one of its own)")
    args = parser.parse_args(argv)

    recording = Recording(args.file)
    if recording.provenance is None:
        sys.exit("playback    - this recording has no stored script, so its stimulus cannot be drawn again")
    host, port = args.gui.rsplit(':', 1)
    key = os.environ.get('HOLOCUBE_GUI_KEY', '').encode('ascii') or None
    conn = Client((host, int(port)), authkey=key)

    temp = args.temp or tempfile.mkdtemp(prefix='holocube_playback_')
    try:
        import pyglet
        hc, replayer, notes = start_engine(recording, args.viewport, args.experiments, temp)
        for note in notes:
            print(f"playback    - {note}")
        conn.send({'hello': {'viewports': hc.window.viewport_info(), 'texture_size': args.size,
                             'experiment': recording.provenance['experiment']}})
        quiet = open(os.devnull, 'w')
        while True:
            try:
                ready = conn.poll(.05)
            except (OSError, EOFError, ValueError):
                break
            pyglet.clock.tick()
            if not ready:
                continue
            want = None
            try:
                while conn.poll():
                    message = conn.recv()
                    if message.get('command') == 'quit':
                        return 0
                    if message.get('command') == 'seek':
                        want = message   # only the newest one counts
            except (OSError, EOFError, ValueError):
                break
            if want is None:
                continue
            reply = {'index': want['index'], 'strip': None}
            try:
                # what the script prints for each test would fill the console
                with contextlib.redirect_stdout(quiet):
                    replayer.goto(int(want['row']), int(want['sample']))
                reply['strip'] = hc.window.render_viewports(args.size)
            except Exception as err:
                reply['error'] = repr(err)
                print(f"playback    - problem at frame {want['index']}:")
                traceback.print_exc()
            try:
                conn.send(reply)
            except (OSError, EOFError, ValueError):
                break
        return 0
    finally:
        if args.temp is None:
            shutil.rmtree(temp, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(main())
