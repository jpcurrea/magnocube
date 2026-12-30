"""The settings of the camera: exposure, frame rate, gain, gamma.

The stimulus program owns the camera, so this runs there. It asks the
camera which of the settings it has, what each is now and what range it
can take (models differ, and the longest exposure depends on the frame
rate), changes one when asked, and keeps the values in a file so that
they are set again the next time the camera starts. The GUI shows them
as the `camera` menu (holocore.gui.CameraMenu) and sends each change
over the link (holocore.gui_link).

Two kinds of camera are known:

- A camera of Teledyne FLIR (Blackfly and the like), through PySpin, the
  Python API of Spinnaker. Every setting is a node of the camera, read
  and written by its name. THIS PART HAS NOT RUN: there was no camera at
  hand when it was written (2026-12-26). It is written from the
  Spinnaker documentation and from what camera.py already does.
- The synthetic fly (--camera dummy), which has the same settings so
  that the menu can be tried at a desk.

A video file has no settings.

The values are kept in camera_settings.json, next to the config file of
the video display, apart for the camera and for the synthetic fly.
"""
import json
import os

try:
    import PySpin
    pyspin_loaded = True
except ImportError:
    pyspin_loaded = False


# What the menu offers, in its order. For each: the name it has here and
# in the data files, what the menu calls it, its unit, its kind ('choice'
# of a few words, 'tick' for on or off, 'number'), the names that its
# node has had in different models, and for a number the factor from the
# unit of the node to the unit shown (the exposure of the camera is in
# microseconds, here it is in milliseconds).
# PLACEHOLDER(user): this list is from the Spinnaker documentation for the
# Blackfly S. Check it against the camera of the rig in SpinView and add
# or take out what you want in the menu. The region of the sensor (Width,
# Height, OffsetX, OffsetY) and binning are left out on purpose: they
# change the size of the frames, which the tracking rings and the display
# would have to follow. Say if you want them.
SETTINGS = (
    dict(name='exposure_auto', label="automatic exposure", kind='choice', nodes=('ExposureAuto',)),
    dict(name='exposure', label="exposure", unit='ms', kind='number', nodes=('ExposureTime',),
         scale=.001, step=.1, decimals=3),
    dict(name='frame_rate_enable', label="set the frame rate", kind='tick',
         nodes=('AcquisitionFrameRateEnable', 'AcquisitionFrameRateEnabled')),
    dict(name='frame_rate', label="frame rate", unit='frames/s', kind='number',
         nodes=('AcquisitionFrameRate',), step=10., decimals=2, restart=True),
    dict(name='gain_auto', label="automatic gain", kind='choice', nodes=('GainAuto',)),
    dict(name='gain', label="gain", unit='dB', kind='number', nodes=('Gain',), step=1., decimals=2),
    dict(name='gamma_enable', label="gamma", kind='tick', nodes=('GammaEnable', 'GammaEnabled')),
    dict(name='gamma', label="gamma value", unit='', kind='number', nodes=('Gamma',), step=.05, decimals=3),
    dict(name='black_level', label="black level", unit='%', kind='number', nodes=('BlackLevel',),
         step=.1, decimals=2),
)
# when values from the file are set, the switches go first: a value
# cannot be written while its automatic mode is on
ORDER = ('exposure_auto', 'gain_auto', 'gamma_enable', 'frame_rate_enable', 'frame_rate',
         'exposure', 'gain', 'gamma', 'black_level')


def spec_of(name):
    for spec in SETTINGS:
        if spec['name'] == name:
            return spec
    raise KeyError(f"there is no camera setting called {name!r}")


class SpinnakerNodes():
    """The settings of a camera through PySpin. Not run yet (see above).

    Parameters
    ----------
    camera : PySpin.CameraPtr
        The camera, after its Init.
    """
    kind = 'camera'

    def __init__(self, camera):
        self.camera = camera
        self.nodemap = camera.GetNodeMap()

    def node(self, spec):
        """The node of a setting, as the right kind of pointer, or None
        if this camera does not have it."""
        pointer = {'choice': PySpin.CEnumerationPtr, 'tick': PySpin.CBooleanPtr,
                   'number': PySpin.CFloatPtr}[spec['kind']]
        for name in spec['nodes']:
            node = pointer(self.nodemap.GetNode(name))
            if PySpin.IsAvailable(node) and PySpin.IsReadable(node):
                return node
        return None

    def read(self, spec):
        """What a setting is now: a dictionary with its value, whether it
        can be changed, and its range or its choices. None if the camera
        does not have it."""
        node = self.node(spec)
        if node is None:
            return None
        out = {'writable': bool(PySpin.IsWritable(node))}
        if spec['kind'] == 'choice':
            out['value'] = str(node.GetCurrentEntry().GetSymbolic())
            choices = []
            for entry in node.GetEntries():
                entry = PySpin.CEnumEntryPtr(entry)
                if PySpin.IsAvailable(entry) and PySpin.IsReadable(entry):
                    choices.append(str(entry.GetSymbolic()))
            out['choices'] = choices
        elif spec['kind'] == 'tick':
            out['value'] = bool(node.GetValue())
        else:
            scale = spec.get('scale', 1.)
            out['value'] = float(node.GetValue()) * scale
            out['min'], out['max'] = float(node.GetMin()) * scale, float(node.GetMax()) * scale
        return out

    def write(self, spec, value):
        node = self.node(spec)
        if node is None:
            raise ValueError(f"this camera has no {spec['label']}")
        if not PySpin.IsWritable(node):
            raise ValueError(f"the {spec['label']} cannot be changed now"
                             " (is its automatic mode on, or its switch off?)")
        if spec['kind'] == 'choice':
            entry = node.GetEntryByName(str(value))
            if not (PySpin.IsAvailable(entry) and PySpin.IsReadable(entry)):
                raise ValueError(f"{value!r} is not a choice for the {spec['label']}")
            node.SetIntValue(entry.GetValue())
        elif spec['kind'] == 'tick':
            node.SetValue(bool(value))
        else:
            scale = spec.get('scale', 1.)
            low, high = float(node.GetMin()), float(node.GetMax())
            node.SetValue(min(max(float(value) / scale, low), high))

    def writable_while_streaming(self, spec):
        """Whether a setting can be written without stopping the
        acquisition. The camera says so itself: a node that cannot be
        written now is tried again with the acquisition stopped."""
        node = self.node(spec)
        return node is not None and bool(PySpin.IsWritable(node))


class SyntheticNodes():
    """The same settings for the synthetic fly.

    Its exposure blurs the wing strokes as that of a camera does. Gain
    and gamma change the brightness of its frames, so that the
    threshold of the tracking has to follow, as on the rig.

    Parameters
    ----------
    video : holocore.camera.SyntheticFly
    """
    kind = 'synthetic'

    def __init__(self, video):
        self.video = video

    def read(self, spec):
        video, name = self.video, spec['name']
        period = 1000. / video.inputfps
        if name == 'exposure_auto':
            # with it on, the exposure is the whole frame period
            return {'value': 'Continuous' if video.exposure_auto else 'Off',
                    'choices': ['Off', 'Continuous'], 'writable': True}
        if name == 'exposure':
            return {'value': video.exposure * 1000., 'min': .05, 'max': period,
                    'writable': not video.exposure_auto}
        if name == 'frame_rate_enable':
            return {'value': True, 'writable': False}
        if name == 'frame_rate':
            return {'value': float(video.inputfps), 'min': 10., 'max': 1000., 'writable': True}
        if name == 'gain_auto':
            return {'value': 'Off', 'choices': ['Off'], 'writable': False}
        if name == 'gain':
            return {'value': float(video.gain), 'min': 0., 'max': 24., 'writable': True}
        if name == 'gamma_enable':
            return {'value': bool(video.gamma_enable), 'writable': True}
        if name == 'gamma':
            return {'value': float(video.gamma), 'min': .25, 'max': 4., 'writable': bool(video.gamma_enable)}
        return None

    def write(self, spec, value):
        video, name = self.video, spec['name']
        now = self.read(spec)
        if now is None:
            raise ValueError(f"the synthetic fly has no {spec['label']}")
        if not now['writable']:
            raise ValueError(f"the {spec['label']} cannot be changed now"
                             " (is its automatic mode on, or its switch off?)")
        if spec['kind'] == 'choice' and str(value) not in now['choices']:
            raise ValueError(f"{value!r} is not a choice for the {spec['label']}")
        if spec['kind'] == 'number':
            value = min(max(float(value), now['min']), now['max'])
        if name == 'exposure_auto':
            video.exposure_auto = str(value) == 'Continuous'
            if video.exposure_auto:
                video.exposure = 1. / video.inputfps
        elif name == 'exposure':
            video.exposure = value / 1000.
        elif name == 'frame_rate':
            video.set_framerate(value)
        elif name == 'gain':
            video.gain = value
        elif name == 'gamma_enable':
            video.gamma_enable = bool(value)
        elif name == 'gamma':
            video.gamma = value

    def writable_while_streaming(self, spec):
        return True


class CameraSettings():
    """The settings of the camera of a holocore.camera.Camera.

    Parameters
    ----------
    camera : holocore.camera.Camera
    fn : str, default=None
        The file that keeps the values, by default camera_settings.json
        next to the config file of the video display.
    """
    def __init__(self, camera, fn=None):
        self.camera = camera
        if fn is None:
            fn = os.path.join(os.path.dirname(camera.config_fn), 'camera_settings.json')
        self.fn = fn
        self.nodes = None
        self.problems = []

    def connect(self):
        """Find out what kind of camera there is. Called by the camera
        whenever it has set up a new source of frames."""
        from holocore.camera import SyntheticFly
        camera = self.camera
        video = getattr(camera, 'video', None)
        if camera.camera is not None and not isinstance(camera.camera, str) and pyspin_loaded:
            self.nodes = SpinnakerNodes(camera.camera)
        elif camera.dummy and isinstance(video, SyntheticFly):
            self.nodes = SyntheticNodes(video)
        else:
            self.nodes = None
        return self.nodes

    def available(self):
        return self.nodes is not None

    def describe(self):
        """Everything the menu needs: for each setting that the camera
        has, its name, label, unit, kind, value, whether it can be
        changed, and its range or choices.

        Returns
        -------
        dict
            With 'kind' ('camera', 'synthetic' or 'none'), 'settings' (a
            list of dictionaries) and 'note' (why there are none, or
            what went wrong last).
        """
        if self.nodes is None:
            return {'kind': 'none', 'settings': [],
                    'note': "a video file has no settings" if self.camera.dummy else "there is no camera"}
        settings = []
        for spec in SETTINGS:
            try:
                now = self.nodes.read(spec)
            except Exception as err:
                self.problems.append(f"could not read the {spec['label']}: {err!r}")
                continue
            if now is None:
                continue
            entry = {key: spec[key] for key in ('name', 'label', 'kind')}
            entry['unit'] = spec.get('unit', '')
            entry['step'], entry['decimals'] = spec.get('step', 1.), spec.get('decimals', 2)
            entry['restart'] = bool(spec.get('restart', False))
            entry.update(now)
            settings.append(entry)
        note, self.problems = '; '.join(self.problems[-3:]), []
        return {'kind': self.nodes.kind, 'settings': settings, 'note': note}

    def values(self):
        """The value of every setting that the camera has, by name. This
        is what goes into the record of a run."""
        if self.nodes is None:
            return {}
        out = {}
        for spec in SETTINGS:
            try:
                now = self.nodes.read(spec)
            except Exception:
                continue
            if now is not None:
                out[spec['name']] = now['value']
        return out

    def set(self, name, value, save=True):
        """Change one setting.

        A change of the frame rate stops the capturing and starts it
        again, and sets the tracking up for the new rate. So does any
        setting that the camera will not take while it is streaming.

        Parameters
        ----------
        name : str
            The name of the setting, as in SETTINGS.
        value : str, bool or float
            The choice, the tick or the number (in the unit shown).
        save : bool, default=True
            Whether to keep the values in the file.

        Returns
        -------
        dict
            What describe returns, after the change.
        """
        if self.nodes is None:
            raise ValueError("there is no camera with settings")
        spec = spec_of(name)
        camera = self.camera
        if camera.storing:
            raise ValueError("the settings of the camera are not changed while a test is recorded")
        restart = bool(spec.get('restart')) or not self.nodes.writable_while_streaming(spec)
        if restart:
            camera.change_while_stopped(lambda: self.nodes.write(spec, value))
        else:
            self.nodes.write(spec, value)
        if save:
            self.save()
        return self.describe()

    # ------------------------------------------------------ the file
    def read_file(self):
        try:
            with open(self.fn, 'r', encoding='utf-8') as file:
                return json.load(file)
        except (OSError, ValueError):
            return {}

    def save(self):
        """Keep the values as they are now, under the kind of camera."""
        if self.nodes is None:
            return
        stored = self.read_file()
        stored[self.nodes.kind] = self.values()
        try:
            with open(self.fn, 'w', encoding='utf-8') as file:
                json.dump(stored, file, indent=1)
        except OSError as err:
            print(f"could not save the camera settings: {err}")

    def apply_saved(self):
        """Set the camera as the file has it. Called before the camera
        starts to stream, when everything can still be written. What
        the camera does not have, or will not take, is said and left."""
        if self.nodes is None:
            return
        wanted = self.read_file().get(self.nodes.kind, {})
        for name in ORDER:
            if name not in wanted:
                continue
            spec = spec_of(name)
            try:
                now = self.nodes.read(spec)
                if now is None or now['value'] == wanted[name]:
                    continue
                if not now['writable']:
                    continue
                self.nodes.write(spec, wanted[name])
            except Exception as err:
                print(f"camera setting {spec['label']} = {wanted[name]!r} from "
                      f"{os.path.basename(self.fn)} was not taken: {err}")
