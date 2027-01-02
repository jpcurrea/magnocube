"""A window for putting an experiment together without writing it.

    python run_gui.py --build                       an empty one
    python run_gui.py --build bar_exp.json          one that was saved before
    python -m holocore.builder --experiments magno_experiments

What is filled in on the left is a description of the experiment
(see holocore.build.script). The script that it makes shows on the
right as you type. Saving writes the script, which the scheduler
loads like any other, and the description next to it as a json file,
which this window can open again.

The forms are made from what holocore.build knows: every kind of
stimulus, pattern and trigger, with the arguments of the function
that makes it and what its docstring says about each. A kind that
you add in a file of your own (see "Adding your own" in the window,
or in the README) shows up here once that file is listed in extras.

A box that takes a value takes several, with commas between them:
there is then a test for every combination. A value that is a list
or has parts goes in brackets, as json has it: [0, 0, 0, 1] for a
background, {"kind": "mseq", "power": 8} for a light.

The experiment tab says which devices are connected, starting from
a set of them (the magnetic tether, the phone, a rigid tether, the
display alone). The tests tab can split the tests into groups, each
with its own values, and have a test for each of several stimuli in
turn. What has no box of its own can be typed into the last tab,
which shows the whole description as text.
"""
import ast
import contextlib
import html
import io
import json
import os
import re
import shutil
import sys
import tempfile

from PyQt5 import QtCore, QtGui, QtWidgets

from holocore import build

HELP = """<h3>Adding your own</h3>
<p>Anything that is not in the lists can be added in a file of your own, next to
the experiments, say <b>my_kinds.py</b>. Put its name (my_kinds) in the box
<b>extras</b> and its kinds show up in the lists, with a form made from the
arguments of each function and from what its docstring says about them.</p>
<pre>
from holocore import build

@build.stimulus_kind
def disk(exp, name, sides=40, radius=.2, gain=build.CLOSED):
    \"\"\"A disk in front of the fly.

    Parameters
    ----------
    sides : int, default=40
        The number of corners.
    radius : float, default=.2
        Its size.
    gain : float, default=CLOSED
        The gain in the tests that do not give one.
    \"\"\"
    stim = exp.hc.stim.Regular_Polygon(exp.hc.window, sides, rad=radius, init_pos=[0, 0, -1])
    return exp.stimulus(name, stim, gain=gain)

@build.pattern_kind
def checks(size=10, length=720):
    \"\"\"Squares of this many degrees.\"\"\"
    ...
    return build.Pattern(values)

@build.signal('wing_ratio', needs=['wings'])
def wing_ratio(exp):
    \"\"\"The left stroke over the right one.\"\"\"
    camera = exp.hc.camera
    return camera.wing_left / camera.wing_right

@build.trigger_kind
def slow(limit=20, name='slow'):
    \"\"\"True while the fly turns slower than limit (degrees a second).\"\"\"
    return build.threshold('angular_velocity', below=limit, above=-limit, name=name)
</pre>
<p>A <b>stimulus kind</b> makes a holocore stimulus and gives it to exp.stimulus.
A <b>signal</b> is a number that is read on every frame: triggers look at
signals, and the ones that are ticked are stored for every frame. A <b>trigger
kind</b> returns a trigger: from build.threshold, build.saccade, build.either,
build.every, build.trigger(function, name), or a class of your own with a
check method.</p>
<p>The script that this window writes imports the file, and the file is kept
with the data of every run, like the script.</p>
<p>What a description cannot say can still be written: save the script and
change it by hand. It is ordinary Python, and "Writing an experiment" in the
README has the rest.</p>"""


def pieces(text):
    """A text split at its commas, but for those inside brackets,
    braces and quotes."""
    out, depth, quote, start = [], 0, '', 0
    for num, char in enumerate(text):
        if quote:
            if char == quote:
                quote = ''
        elif char in '"\'':
            quote = char
        elif char in '[{(':
            depth += 1
        elif char in ']})':
            depth -= 1
        elif char == ',' and depth <= 0:
            out.append(text[start:num])
            start = num + 1
    out.append(text[start:])
    return out


def parse(text):
    """What was typed into a box: a list of values, split at the
    commas. A value in brackets or braces is a list or has parts, as
    json has them."""
    out = []
    for part in pieces(text):
        part = part.strip()
        if not part:
            continue
        low = part.lower()
        if low in ('closed', 'build.closed'):
            out.append(build.CLOSED)
        elif low in ('open', 'build.open'):
            out.append(build.OPEN)
        elif low in ('true', 'yes'):
            out.append(True)
        elif low in ('false', 'no'):
            out.append(False)
        else:
            try:
                out.append(json.loads(part) if part[0] in '[{' else ast.literal_eval(part))
            except (ValueError, SyntaxError):
                try:
                    out.append(ast.literal_eval(part))
                except (ValueError, SyntaxError):
                    out.append(part)
    return out


def show_one(value):
    """The text for one value: a list or a dict as json has them."""
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value)
    return '' if value is None else str(value)


def show(value):
    """The text for a box, from a value or a list of them."""
    if isinstance(value, (list, tuple)):
        if any(isinstance(val, (list, tuple, dict)) for val in value):
            return show_one(value)
        return ', '.join(show(val) for val in value)
    return show_one(value)


# how the docstrings of holocore.build name what an argument is, and how to type it into a box
TYPED = (
    ('three (low, high) pairs', 'three [low, high] pairs in brackets, as [[-5, 5], [-1, 1], [-5, 5]]'),
    ('2 numbers', 'two numbers in brackets, as [55, 0]'),
    ('a colour', 'a gray from 0 to 1, the name of a colour (white, red, green, blue, cyan, magenta, yellow, '
                 'black), or [red, green, blue] with each from 0 to 1'),
    ('tracks(...) or path(...)', 'the arguments of a path in braces, as {"segments": 3, "speed": 200}'),
    ('jitter(...)', 'the arguments of a jitter in braces, as {"amplitude": 4, "hold": 2}'),
    ('wave(...)', 'the arguments of a wave in braces, as {"kind": "dip", "amplitude": 0.5}'),
    ('array', 'a list of numbers in brackets, as [0, 5, 10, 5]'),
    ('float', 'a number'), ('int', 'a whole number'), ('bool', 'true or false'), ('str', 'text'))


def takes_of(par, box='line'):
    """What goes into the box of an argument, in words.

    Parameters
    ----------
    par : dict
        One of holocore.build.parameters(function).
    box : 'line', 'tick' or 'list', default='line'
        What the box is: one to type into, one to tick, or a list to
        pick from.
    """
    if box == 'tick':
        return 'a tick: on for yes, off for no'
    if par.get('choices'):
        return ('pick one of: ' if box == 'list' else 'one of the words: ') + ', '.join(par['choices'])
    words = par.get('type') or ''
    if words == '2 numbers':
        # the two that it has without a change show how to type them
        return 'two numbers in brackets, as ' + (said(par['default']) if par.get('default') else '[-45, 45]')
    if not words:
        default = par.get('default')
        words = ('bool' if isinstance(default, bool) else 'int' if isinstance(default, int)
                 else 'float' if isinstance(default, float) else 'str' if isinstance(default, str)
                 else '2 numbers' if isinstance(default, (tuple, list)) else '')
    for name, typed in TYPED:
        # as a word of its own: the int of points is not a whole number
        words = re.sub(r'(?<![A-Za-z])' + re.escape(name) + r'(?![A-Za-z])', lambda found: typed, words)
    # a word in quotes in a docstring is typed as it is
    return ''.join(('the word ' + piece) if num % 2 else piece for num, piece in enumerate(words.split("'")))


def empty_of(par):
    """What an empty box of an argument means, in words."""
    if par.get('required'):
        return 'it is needed: the script does not run without it'
    default = par.get('default')
    if default is None:
        # the words of the docstring say what None does, and worded() makes that an empty box
        return '' if 'None' in par.get('about', '') else 'it is not set'
    return said(default)


def worded(par):
    """What the docstring says about an argument, for a box of the
    window. Where an argument is None in a script its box is left
    empty here, if None is what it is without a change. If it is
    something else then, None has to be typed."""
    about = par.get('about', '')
    if par.get('default') is not None:
        return re.sub(r'\bNone (for|picks|keeps)\b', r'The word None \1', about)
    for old, new in ((r'\bNone for\b', 'Leave it empty for'), (r'\bNone (picks|keeps)\b', r'An empty box \1'),
                     (r'\bNone\b', 'an empty box')):
        about = re.sub(old, new, about)
    return about


def said(value):
    """A value in the words of a help text: 5 for 5.0, and true for True."""
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, (list, tuple)):
        return '[' + ', '.join(said(val) for val in value) + ']'
    return show_one(value)


def wrapped(text):
    """A help text of plain words as one that keeps to a width. Qt
    shows plain words in one line, however long."""
    return text if not text or text.startswith('<') else (
        '<table width="440"><tr><td>' + html.escape(text) + '</td></tr></table>')


def hint(name, about='', takes='', example='', empty='', several=False):
    """The words that show when the mouse rests on a box or on its
    name: what it is, what can be typed into it, an example, and what
    an empty box means.

    Parameters
    ----------
    name : str
        The name of the box.
    about : str
        What it is, in a sentence or two.
    takes : str
        What can be typed in.
    example : str
        Something to type, as it would be typed.
    empty : str
        What happens if the box is left empty.
    several : bool, default=False
        Whether the box takes several values, for a test for each.
    """
    rows = [f"<b>{html.escape(name)}</b>"]
    if about:
        rows.append(html.escape(about))
    if takes.startswith('pick one of: '):
        rows.append(f"<b>Pick one of:</b> {html.escape(takes[len('pick one of: '):])}")
    elif takes.startswith('a tick'):
        rows.append(f"<b>A tick:</b> {html.escape(takes.partition(': ')[2])}")
    elif takes:
        rows.append(f"<b>Type in:</b> {html.escape(takes)}")
    if example:
        rows.append(f"<b>For example:</b> <code>{html.escape(example)}</code>")
    if empty:
        rows.append(f"<b>Left empty:</b> {html.escape(empty)}")
    if several:
        rows.append("<i>Several values with commas between them make a test for each of them, and for every "
                    "combination with the other boxes that have several.</i>")
    # a table has a width, which keeps a long text from running across the screen in one line
    return '<table width="440"><tr><td>' + '<br><br>'.join(rows) + '</td></tr></table>'


# what to type for the keys of a motion (see holocore.build.motion), as it would be typed
EXAMPLES = {
    'gain': 'closed, open, -2', 'velocity': '-180, 180', 'start': '0, 90, 180, 270', 'anchor': 'arena',
    'delay': '0.5', 'angles': '[0, 5, 10, 5, 0, -5, -10, -5]', 'hidden': 'true', 'wingbeat': '-57.3',
    'wave': '{"kind": "triangle", "amplitude": 15, "frequency": 2}',
    'thrust': '0.02, 0.04', 'slip': '0.01, -0.01', 'lift': '0.01', 'direction': '0, 90, 180, 270',
    'relative': 'true, false', 'pitch': '90', 'roll': '90', 'blur': '0, 2.8, 11.2', 'contrast': '0.25, 0.5, 1',
    'azimuth': '-45, 45', 'elevation': '0, 20', 'path': '{"segments": 3, "speed": 200}',
}
# what the keys of a motion take, where the docstring does not say it in a way that fits a box
TAKES = {
    'gain': 'the word closed (-1: it stays put in the room), the word open (0: it turns with the fly), or any '
            'other number',
    'start': 'a number of degrees, or the word random',
    'wave': 'pick wave under "more..." for boxes of its own. Typed here: its arguments in braces',
    'path': 'pick path under "more..." for boxes of its own. Typed here: its arguments in braces',
    'contrast': 'a number from 0 to 1, or a dip as {"kind": "dip", "amplitude": 0.5, "ramp": 1}',
}
# the options of the devices (see DEVICES in holocore.build): what each is, and what to type
OPTION_TIPS = {
    ('daq', 'record'): ("Whether what the DAQ reads is stored in the data file of the experiment.", 'true or false'),
    ('daq', 'pulse'): ("Whether a digital output of the DAQ is high during every test.", 'true or false'),
    ('daq', 'sequence'): ("Whether that output also follows the light of a test that has a sequence, frame by "
                          "frame.", 'true or false'),
    ('daq', 'channel'): ("The name of that output in the config file of the DAQ.", 'text'),
    ('daq', 'value'): ("What is written to the output for high.", 'a whole number'),
    ('light', 'index'): ("Which of the reference lights of the viewport config file, counted from 0.",
                         'a whole number'),
    ('light', 'mode'): ("on: lit during every test. number: it flashes the number of the test. off: only what a "
                        "test says with its light.", 'one of the words: on, number, off'),
    ('odor', 'odor'): ("The channel of the multiplexer that has the odor.", 'a whole number from 0 to 7'),
    ('odor', 'air'): ("The channel that is open the rest of the time.", 'a whole number from 0 to 7'),
    ('wingbeat', 'scale'): ("What the left less right signal of the wingbeat analyzer is multiplied by.", 'a number'),
    ('keys', 'turn'): ("How far the view turns on each frame while an arrow key is held, in degrees.", 'a number'),
    ('keys', 'move'): ("How far the view moves on each frame while a key is held.", 'a number'),
    ('keys', 'thrust'): ("The view also flies forwards this far on every frame of a test.", 'a number'),
}

# what the boxes of the devices say about them
DEVICE_TIPS = {
    'camera': "The camera that tracks the fly. Without it the heading is 0 all through, so a stimulus stays "
              "where its test puts it.",
    'wings': "The wing strokes, measured in the video of that camera, are stored for every frame.",
    'daq': "A National Instruments DAQ: it records, and a digital output is high during every test.",
    'light': "A reference light of the viewport config file, for a photodiode.",
    'odor': "The valves of the odor multiplexer: a test can then have an odor.",
    'wingbeat': "The wingbeat analyzer on the arduino, for a fly on a rigid tether: a stimulus can follow it.",
    'keys': "The arrow keys move the view, for looking around in a stimulus without a fly.",
}
PRESET_TIPS = {
    'magnocube': "the magnetic tether: a camera above the fly, which is free to turn",
    'phone': "the phone as the display of a fly that is held still: no camera yet, a DAQ and a light for the "
             "timing. Try then shows the experiment as the page of the phone draws it, in the browser of this "
             "computer",
    'rigid tether': "a fly glued to a pin over the wingbeat analyzer",
    'display only': "nothing but the display",
}
# the keys of a motion that every stimulus has, and those of some kinds only
KEYS_ALL = ('gain', 'velocity', 'start', 'anchor', 'delay', 'wave', 'angles', 'hidden', 'wingbeat')
KEYS_BASIC = ('gain', 'velocity', 'start', 'hidden')
KEYS_OF = {'travels': ('thrust', 'slip', 'lift', 'direction', 'relative', 'pitch', 'roll'),
           'pattern': ('blur', 'contrast'),
           'placed': ('azimuth', 'elevation', 'jitter', 'path'),
           'gratings': ('subspace',)}
# those that are the arguments of a function, with boxes for each
MADE = {'jitter': build.jitter, 'wave': build.wave, 'path': build.tracks, 'subspace': build.subspace}
TEST_TIPS = {
    'duration': "The length of this test, in place of that of the experiment.",
    'background': "The colour behind the stimuli in this test, or a flicker of the whole field.",
    'light': "What the reference light does in this test. It needs the device light (experiment tab).",
    'odor': "When the odor is on in this test. It needs the device odor (experiment tab). Air the rest of the "
            "time.",
    'data': "More to store with the test in the data file.",
}
# for each of them: what to type, an example, and what an empty box means
TEST_TAKES = {
    'duration': ("a number of seconds, or one of the words: endless (until the experiment is stopped by hand), "
                 "jitter, path, light, subspace (once through the jitter or the path of its spot, the sequence "
                 "of its light, or the subspace of its sphere)", '5, 10', 'the duration of the experiment'),
    'background': ("[red, green, blue, 1] in brackets, each from 0 to 1, or a flicker in braces",
                   '[0.5, 0.5, 0.5, 1]   or   {"kind": "square", "frequency": 30}',
                   'the background of the experiment'),
    'light': ("a level from 0 to 1, the word false, the name of a stimulus whose wave takes steps, or a flicker "
              "by the frame in braces", '0.5   or   {"kind": "mseq", "power": 10}',
              'what the device light does anyway (see its mode)'),
    'odor': ("the word true for the odor all through the test, or [on, off] in seconds into the test",
             'true   or   [2, 8]', 'no odor'),
    'data': ("names and values in braces", '{"side": "left"}', 'nothing more is stored'),
}


class Form(QtWidgets.QWidget):
    """Boxes for the arguments of a function, that keep a dict up to date.

    Parameters
    ----------
    func : function
        Its arguments become the boxes (see holocore.build.parameters).
    values : dict
        What is filled in already. A box that is left empty is not in
        it, so the function uses its default.
    changed : function
        Called after every change.
    skip : list of str
        Arguments that get no box.
    """

    def __init__(self, func, values, changed, skip=()):
        super().__init__()
        layout = QtWidgets.QFormLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.values, self.changed = values, changed
        for par in build.parameters(func):
            name = par['name']
            if name in skip:
                continue
            if par['choices']:
                box = QtWidgets.QComboBox()
                box.addItems(par['choices'])
                current = values.get(name, par['default'])
                if current in par['choices']:
                    box.setCurrentText(current)
                box.currentTextChanged.connect(
                    lambda text, name=name, default=par['default']: self.put(name, text, default))
                tip = hint(name, worded(par), takes_of(par, 'list'))
            elif isinstance(par['default'], bool):
                box = QtWidgets.QCheckBox()
                box.setChecked(bool(values.get(name, par['default'])))
                box.toggled.connect(lambda on, name=name, default=par['default']: self.put(name, on, default))
                tip = hint(name, worded(par), takes_of(par, 'tick'))
            else:
                box = QtWidgets.QLineEdit(show(values.get(name)))
                box.setPlaceholderText('needed' if par['required'] else show(par['default']) or 'none')
                box.textChanged.connect(lambda text, name=name: self.typed(name, text))
                tip = hint(name, worded(par), takes_of(par), empty=empty_of(par))
            box.setToolTip(tip)
            label = QtWidgets.QLabel(name.replace('_', ' '))
            label.setToolTip(tip)
            layout.addRow(label, box)

    def put(self, name, value, default):
        if value == default:
            self.values.pop(name, None)
        else:
            self.values[name] = value
        self.changed()

    def typed(self, name, text):
        vals = parse(text)
        if not vals:
            self.values.pop(name, None)
        else:
            self.values[name] = vals[0] if len(vals) == 1 else vals
        self.changed()


class PhoneTry(QtWidgets.QDialog):
    """An experiment for the phone, tried without the phone: run_web.py
    runs it with --try, and the browser of this computer shows its
    preview, which is the picture that the phone is told to show, in
    the shape of its screen. This window has what the program says,
    and buttons for what one would type at its prompt.

    Parameters
    ----------
    parent : QWidget
    args : list of str
        What python is started with: run_web.py, the description and
        its options.
    root : str
        The folder to run it in (that of run_web.py and web.config).
    name : str
        The name of the experiment, for the title.
    """
    BUTTONS = (
        ('run again', '1', "Run the experiment once more, in the preview."),
        ('abort', 'a', "Stop the experiment that is running. The program stays, for another run."),
        ('the screen', 'p', "Open a preview of the picture that the phone is told to show, in a new tab of "
                            "the browser."),
        ('what the fly sees', 'p fly', "Open a preview of what the fly sees of the screen, as a map of all "
                                       "directions, in a new tab of the browser. In any preview, v goes from "
                                       "one picture to the next."))

    def __init__(self, parent, args, root, name):
        super().__init__(parent)
        self.setWindowTitle(f"try on the page of the phone: {name}")
        self.resize(820, 440)
        layout = QtWidgets.QVBoxLayout(self)
        about = QtWidgets.QLabel(
            "The experiment runs in the preview, in the browser of this computer: the picture that the phone is "
            "told to show, in the shape of its screen. Nothing is stored, and no phone is needed. In the "
            "preview, v goes on to what the fly sees of the screen.")
        about.setWordWrap(True)
        layout.addWidget(about)
        row = QtWidgets.QHBoxLayout()
        self.buttons = {}
        for label, line, tip in self.BUTTONS:
            button = QtWidgets.QPushButton(label)
            button.setToolTip(wrapped(tip))
            button.setAutoDefault(False)
            button.clicked.connect(lambda _=False, line=line: self.say(line))
            row.addWidget(button)
            self.buttons[label] = button
        row.addStretch(1)
        layout.addLayout(row)
        self.text = QtWidgets.QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setMaximumBlockCount(4000)
        self.text.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        self.text.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        layout.addWidget(self.text, 1)
        self.state = QtWidgets.QLabel('starting')
        self.state.setStyleSheet('color: gray;')
        layout.addWidget(self.state)
        self.args, self.said, self.code = list(args), [], None
        self.process = QtCore.QProcess(self)
        self.process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.process.setWorkingDirectory(root)
        env = QtCore.QProcessEnvironment.systemEnvironment()
        env.insert('PYTHONIOENCODING', 'utf-8')
        self.process.setProcessEnvironment(env)
        self.process.readyReadStandardOutput.connect(self.read)
        self.process.finished.connect(self.ended)
        self.process.errorOccurred.connect(self.failed)
        self.process.start(sys.executable, self.args)

    def running(self):
        return self.process.state() != QtCore.QProcess.NotRunning

    def say(self, line):
        """Type a line at the prompt of the program."""
        if self.running():
            self.said.append(line)
            self.process.write((line + '\n').encode('utf-8'))

    def read(self):
        text = bytes(self.process.readAllStandardOutput()).decode('utf-8', 'replace')
        if not text:
            return
        self.text.moveCursor(QtGui.QTextCursor.End)
        self.text.insertPlainText(text.replace('\r\n', '\n'))
        self.text.moveCursor(QtGui.QTextCursor.End)
        if self.code is None:
            self.state.setText('running: closing this window stops it')

    def ended(self, code, status=None):
        self.read()
        self.code = code
        self.state.setText(f"the program has stopped (exit code {code})" if code else 'the program has stopped')
        for button in self.buttons.values():
            button.setEnabled(False)

    def failed(self, error):
        if error == QtCore.QProcess.FailedToStart:
            self.code = -1
            self.state.setText('the program did not start')

    def stop(self):
        """End the program: asked to quit first, so that it closes
        its devices, and stopped if it does not."""
        if not self.running():
            return
        self.say('q')
        if not self.process.waitForFinished(3000):
            self.process.kill()
            self.process.waitForFinished(2000)

    def done(self, result):
        # closed in any way (the cross, the escape key): the program ends with its window
        self.stop()
        super().done(result)


class Builder(QtWidgets.QMainWindow):
    """The window. See the top of this file.

    Parameters
    ----------
    experiments : str, default='magno_experiments'
        The folder that scripts are saved to, and where files of your
        own with more kinds are looked for.
    description : str, default=None
        A json file to open.
    run_args : list of str, default=None
        Options for run_gui.py when the experiment is tried out.
    """

    def __init__(self, experiments='magno_experiments', description=None, run_args=None):
        super().__init__()
        self.folder = os.path.abspath(experiments)
        self.run_args = list(run_args or [])
        self.fn = None
        self.tries = []
        self.phone_try = None    # the window of a try on the page of the phone
        self.web_args = []       # more options for run_web.py in such a try
        self.group = 0           # the group of tests that the tests tab shows (-1: what is in every group)
        self.asked = set()       # the keys that were asked for with "more", and have no value yet
        self.spec = self.empty()
        self.setWindowTitle('holocube: build an experiment')
        self.resize(1250, 820)
        split = QtWidgets.QSplitter()
        self.setCentralWidget(split)
        # the forms, on the left, over a line that says where the help is
        left = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(left)
        column.setContentsMargins(0, 0, 0, 0)
        self.tabs = QtWidgets.QTabWidget()
        column.addWidget(self.tabs, 1)
        self.help_line = QtWidgets.QLabel("Rest the mouse on a box, or on its name, to see what goes in it.")
        self.help_line.setStyleSheet('color: gray; padding: 2px 6px;')
        column.addWidget(self.help_line)
        split.addWidget(left)
        # the script, on the right
        right = QtWidgets.QWidget()
        side = QtWidgets.QVBoxLayout(right)
        self.count = QtWidgets.QLabel()
        side.addWidget(self.count)
        # how long the experiment takes: every test once, and the rests
        self.total = QtWidgets.QLabel()
        self.total.setWordWrap(True)
        self.total.setToolTip(wrapped(
            "How long the experiment takes: every test once, and a rest before each. It is the same on "
            "every run, since nothing in a test changes its length. A test that lasts one round of something "
            "(the durations jitter, path and light) is counted in frames, at 120 frames a second here: at "
            "another rate it takes longer or shorter in proportion. For the phone the line also says how "
            "long it can take at the most if the page drops frames. Starting and saving are not counted. "
            "For another rate: python -m holocore.build description.json --length --freq 60"))
        side.addWidget(self.total)
        self.text = QtWidgets.QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.text.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        side.addWidget(self.text, 1)
        self.problem = QtWidgets.QLabel()
        self.problem.setWordWrap(True)
        self.problem.setStyleSheet('color: #b00020;')
        side.addWidget(self.problem)
        split.addWidget(right)
        split.setSizes([640, 610])
        bar = self.addToolBar('file')
        bar.setMovable(False)
        for label, func, tip in (
                ('new', self.new, 'start over'),
                ('open', self.open, 'open a description that was saved (a json file)'),
                ('save', self.save, 'write the script and its description into the folder of the experiments'),
                ('try', self.try_out, 'run it now with a make believe fly that turns in saccades. Nothing is kept. '
                                      'With the devices of the phone it runs as the page of the phone draws it, '
                                      'in the browser of this computer: the picture of the screen before a fly '
                                      'is put in front of it, and what the fly sees of it'),
                ('adding your own', self.help, 'how to add a kind of stimulus, a signal or a trigger')):
            action = bar.addAction(label, func)
            action.setToolTip(wrapped(tip[0].upper() + tip[1:] + '.'))
        if description:
            self.load(description)
        self.rebuild()

    @staticmethod
    def empty():
        return {'name': 'new experiment', 'about': '', 'duration': 10, 'stimuli': [],
                'vary': {}, 'fixed': {}, 'places': {}, 'choose': {}, 'triggers': [], 'when': [], 'signals': [],
                'extras': []}

    def filled(self, spec):
        """A description with the parts that the forms count on, in
        the order that it has them (the script follows that order)."""
        return {**spec, **{key: val for key, val in self.empty().items() if key not in spec and key != 'duration'}}

    # ---- the description
    def clean(self):
        """The description without what is empty."""
        spec = {key: val for key, val in self.spec.items()
                if key in ('name', 'stimuli') or val not in ('', None, [], {})}
        if spec.get('tests'):
            # a group keeps a when that is empty: it says that nothing changes in it
            spec['tests'] = [{key: val for key, val in group.items() if key == 'when' or val not in ('', None, {})}
                             for group in spec['tests']]
        return json.loads(json.dumps(spec))

    def cur(self):
        """What the tests tab shows and changes: the description
        itself, or one of its groups of tests. It has a vary, a fixed,
        places and choose."""
        groups = self.spec.get('tests')
        if not groups:
            target = self.spec
        else:
            self.group = min(max(self.group, -1), len(groups) - 1)
            target = self.spec if self.group < 0 else groups[self.group]
        for key in ('vary', 'fixed', 'places', 'choose'):
            if not isinstance(target.get(key), dict):
                target[key] = {}
        return target

    def parts(self):
        """Every dict of keys of the description: its own and those of its groups."""
        out = [self.spec] + list(self.spec.get('tests') or [])
        for part in out:
            for key in ('vary', 'fixed', 'places', 'choose'):
                if not isinstance(part.get(key), dict):
                    part[key] = {}
        return out

    def refresh(self):
        """Write the script again, or say what is wrong."""
        spec = self.clean()
        self.problem.setText('')
        try:
            if spec.get('extras'):
                build.load_extras(spec['extras'], self.folder)
            text = build.script(spec)
            tests = build.count_tests(spec)
            lengths = self.lengths(spec)
            length = lengths[0] if len(lengths) == 1 else None
            groups = len(spec.get('tests') or [])
            self.count.setText(f"{tests} test{'s' * (tests != 1)}"
                               + (f" in {groups} groups" if groups > 1 else '')
                               + (", each one round of its jitter" if length == 'jitter'
                                  else ", each once through its subspace" if length == 'subspace'
                                  else ", without an end" if length == 'endless'
                                  else f", each {length:g} s" if isinstance(length, (int, float))
                                  else f", of {min(lengths):g} to {max(lengths):g} s"
                                  if len(lengths) > 1 and all(isinstance(val, (int, float)) for val in lengths)
                                  else ", of several lengths" if len(lengths) > 1 else '')
                               + f"; devices: {', '.join(name for name, on in build.as_devices(spec.get('devices')).items() if on) or 'none'}")
            # and how long that is in all
            try:
                self.total.setText(build.estimate(spec)['words'])
            except Exception as err:
                self.total.setText(f"how long it takes is not known: {err}")
            self.script = text
            self.text.setPlainText(text)
        except Exception as err:
            self.script = None
            self.problem.setText(str(err))
            self.count.setText('')
            self.total.setText('')
        # the lines that say what the numbers of a form come to
        for label, words in getattr(self, 'notes', []):
            try:
                label.setText(words())
            except Exception as err:
                label.setText(str(err))
        return self.script

    @staticmethod
    def lengths(spec):
        """The durations that the tests of a description have: that of
        the experiment, or what the tests say themselves."""
        shared = (spec.get('fixed') or {}).get('duration', spec.get('duration'))
        out = []
        for part in spec.get('tests') or [spec]:
            own = (part.get('vary') or {}).get('duration') or [(part.get('fixed') or {}).get('duration', shared)]
            out += [val for val in own if val not in out and not isinstance(val, (list, dict))]
        return out

    # ---- the forms
    def rebuild(self, keep=None):
        """Make the forms again from the description."""
        index = self.tabs.currentIndex() if keep is None else keep
        self.notes = []
        self.tabs.blockSignals(True)
        while self.tabs.count():
            widget = self.tabs.widget(0)
            self.tabs.removeTab(0)
            widget.deleteLater()
        for label, make in (('experiment', self.tab_experiment), ('stimuli', self.tab_stimuli),
                            ('tests', self.tab_tests), ('triggers', self.tab_triggers),
                            ('as text', self.tab_text)):
            area = QtWidgets.QScrollArea()
            area.setWidgetResizable(True)
            page = make()
            self.label_tips(page)
            area.setWidget(page)
            self.tabs.addTab(area, label)
        self.tabs.setCurrentIndex(max(index, 0))
        self.tabs.blockSignals(False)
        self.refresh()

    @staticmethod
    def label_tips(page):
        """Give the name of every box the words of its box, and a box
        the words of its name, so that the mouse can rest on either."""
        for widget in page.findChildren(QtWidgets.QWidget):
            if widget.toolTip():
                widget.setToolTip(wrapped(widget.toolTip()))
        for form in page.findChildren(QtWidgets.QFormLayout):
            for row in range(form.rowCount()):
                pair = [form.itemAt(row, role) for role in (form.LabelRole, form.FieldRole)]
                pair = [item.widget() if item is not None else None for item in pair]
                if None in pair:
                    continue
                for one, other in (pair, pair[::-1]):
                    if one.toolTip() and not other.toolTip():
                        other.setToolTip(one.toolTip())

    def line(self, target, key, tip='', several=False, placeholder='', takes='', example='', name=None):
        """A box for one entry of a dict. takes and example are what
        to type and something to type, for the words that show when
        the mouse rests on it (see hint)."""
        box = QtWidgets.QLineEdit(show(target.get(key)) if several else show_one(target.get(key)))
        box.setPlaceholderText(placeholder)
        box.setToolTip(hint(name or key.replace('_', ' '), tip, takes, example, placeholder))

        def typed(text):
            vals = parse(text)
            if not vals:
                target.pop(key, None)
            elif several:
                target[key] = vals
            else:
                # numbers with commas between them are one list: a colour
                target[key] = vals[0] if len(vals) == 1 else vals
            self.refresh()
        box.textChanged.connect(typed)
        return box

    def tab_experiment(self):
        widget = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(widget)
        name = QtWidgets.QLineEdit(self.spec.get('name', ''))
        name.setToolTip(hint('name', "The name on the button of the experiment. The data go into a folder of "
                             "this name.", 'text', 'revolving bar'))
        name.textChanged.connect(lambda text: (self.spec.__setitem__('name', text), self.refresh()))
        form.addRow('name', name)
        about = QtWidgets.QLineEdit(self.spec.get('about', ''))
        about.setToolTip(hint('about', "A line about the experiment, for the top of the script.", 'text',
                              'A bar that revolves on random stripes.', 'the name is used'))
        about.textChanged.connect(lambda text: (self.spec.__setitem__('about', text), self.refresh()))
        form.addRow('about', about)
        form.addRow('duration', self.line(
            self.spec, 'duration', "The length of every test that does not have a duration of its own (tests tab).",
            placeholder='10', takes=TEST_TAKES['duration'][0], example='10'))
        form.addRow('far', self.line(
            self.spec, 'far', "How far the viewports see during the experiment, in the units of the stimuli: "
            "what is further from the fly than this is not drawn.", placeholder='5', takes='a number', example='5'))
        form.addRow('background', self.line(
            self.spec, 'background', "The colour behind the stimuli during the experiment.",
            placeholder='0, 0, 0, 0', takes='four numbers from 0 to 1 with commas between them: red, green, blue '
            'and 1', example='0.5, 0.5, 0.5, 1'))
        form.addRow('end background', self.line(
            self.spec, 'end_background', "The colour that is left behind when the experiment is over.",
            placeholder='0.5, 0.5, 0.5, 1', takes='four numbers from 0 to 1 with commas between them: red, green, '
            'blue and 1', example='0, 0, 0, 1'))
        form.addRow(self.devices_box())
        record = QtWidgets.QCheckBox('store the video and the data')
        record.setChecked(self.spec.get('record', True))

        def set_record(on):
            self.spec.pop('record', None) if on else self.spec.__setitem__('record', False)
            self.refresh()
        record.toggled.connect(set_record)
        record.setToolTip(hint('store the video and the data', "With the tick, every run of the experiment makes "
                               "a data file and a video of the fly, with a seal. Without it nothing is kept: "
                               "for a stimulus to look at, or to line up the rig.",
                               'a tick: on for yes, off for no'))
        form.addRow('', record)
        # between the tests
        rest = self.spec.get('rest')
        box = QtWidgets.QGroupBox('between the tests')
        box.setCheckable(True)
        box.setChecked(rest is not None)
        inner = QtWidgets.QFormLayout(box)
        if rest is not None:
            inner.addRow('seconds', self.line(rest, 'duration', "How long the rest between two tests is.",
                                              placeholder='3', takes='a number of seconds', example='3',
                                              name='seconds'))
            fixed = rest.setdefault('fixed', {})
            for stim in self.spec['stimuli']:
                inner.addRow(f"{stim['name']} gain", self.line(
                    fixed, f"{stim['name']}.gain", f"The gain of {stim['name']} between the tests.",
                    placeholder='not shown', takes=TAKES['gain'], example='closed', name=f"{stim['name']} gain"))

        def set_rest(on):
            if on:
                self.spec['rest'] = {'duration': 3, 'fixed': {}}
            else:
                self.spec.pop('rest', None)
            self.rebuild()
        box.toggled.connect(set_rest)
        form.addRow(box)
        extras = QtWidgets.QLineEdit(show(self.spec.get('extras', [])))
        extras.setPlaceholderText('none')
        extras.setToolTip(hint('extras', "Files of your own with more kinds of stimulus, pattern, signal and "
                               "trigger, from the folder of the experiments (see \"adding your own\"). Press "
                               "enter to load them.", 'the names of the files without .py, with commas between '
                               'them', 'my_kinds', 'no files of your own'))

        def set_extras():
            self.spec['extras'] = [str(val) for val in parse(extras.text())]
            self.rebuild()
        extras.editingFinished.connect(set_extras)
        form.addRow('extras', extras)
        return widget

    def devices_box(self):
        """Which devices are connected: a set of them to start from,
        and a box for each device, with its options when it is on."""
        box = QtWidgets.QGroupBox('connected devices')
        form = QtWidgets.QFormLayout(box)
        value = self.spec.get('devices')
        preset = value if isinstance(value, str) else (value or {}).get('preset', 'magnocube')
        if preset not in build.PRESETS:
            preset = 'magnocube'
        try:
            state = build.as_devices(value)
        except ValueError as err:
            # say what is wrong, and show the set as it comes
            form.addRow(QtWidgets.QLabel(str(err)))
            state = build.devices(preset)
        pick = QtWidgets.QComboBox()
        for name in build.PRESETS:
            pick.addItem(name)
            pick.setItemData(pick.count() - 1, PRESET_TIPS.get(name, ''), QtCore.Qt.ToolTipRole)
        pick.setCurrentText(preset)
        pick.setToolTip(hint('start from', "A set of devices that go together, for one rig. The ticks below "
                             "start from it, and each can be changed for this experiment.",
                             'pick one of: ' + ', '.join(build.PRESETS)))

        def set_preset(name):
            self.store_devices(name, build.devices(name))
            self.rebuild()
        pick.currentTextChanged.connect(set_preset)
        form.addRow('start from', pick)
        about = QtWidgets.QLabel(PRESET_TIPS.get(preset, ''))
        about.setWordWrap(True)
        form.addRow(about)
        for name, options in build.DEVICES.items():
            tick = QtWidgets.QCheckBox(name)
            tick.setChecked(bool(state[name]))
            tick.setToolTip(DEVICE_TIPS.get(name, ''))

            def switch(on, name=name):
                now = dict(state)
                now[name] = (dict(build.DEVICES[name]) or True) if on else False
                # the wing strokes are measured by the camera
                if name == 'camera' and not on:
                    now['wings'] = False
                elif name == 'wings' and on:
                    now['camera'] = True
                self.store_devices(preset, now)
                self.rebuild()
            tick.toggled.connect(switch)
            words = QtWidgets.QLabel(DEVICE_TIPS.get(name, '').split('.')[0].split(':')[0])
            words.setStyleSheet('color: gray;')
            form.addRow(tick, words)
            if state[name] and options:
                inner = QtWidgets.QFormLayout()
                inner.setContentsMargins(24, 0, 0, 4)
                for option, default in options.items():
                    edit = QtWidgets.QLineEdit(show_one(state[name][option]))
                    edit.setPlaceholderText(show_one(default))
                    about, takes = OPTION_TIPS.get((name, option), ('', ''))
                    edit.setToolTip(hint(f"{name}: {option}", about, takes, empty=said(default)))

                    def typed(text, name=name, option=option, default=default):
                        vals = parse(text)
                        now = dict(state)
                        now[name] = dict(state[name])
                        now[name][option] = vals[0] if vals else default
                        state[name] = now[name]
                        self.store_devices(preset, now)
                        self.refresh()
                    edit.textChanged.connect(typed)
                    inner.addRow(option, edit)
                form.addRow(inner)
        return box

    def store_devices(self, preset, state):
        """Put the devices into the description, as the set that they
        start from and what differs from it."""
        base = build.devices(preset)
        changes = {}
        for name, options in build.DEVICES.items():
            if state[name] == base[name]:
                continue
            if not state[name]:
                changes[name] = False
            else:
                differs = {key: val for key, val in state[name].items() if val != options[key]} \
                    if isinstance(state[name], dict) else {}
                changes[name] = differs or True
        if not changes:
            if preset == 'magnocube':
                self.spec.pop('devices', None)
            else:
                self.spec['devices'] = preset
        else:
            self.spec['devices'] = {'preset': preset, **changes}

    def tab_stimuli(self):
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(widget)
        add = QtWidgets.QToolButton()
        add.setText('add a stimulus')
        add.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        menu = QtWidgets.QMenu(add)
        for kind in build.kinds['stimulus']:
            menu.addAction(kind, lambda kind=kind: self.add_stimulus(kind))
        add.setMenu(menu)
        layout.addWidget(add)
        for num, stim in enumerate(self.spec['stimuli']):
            box = QtWidgets.QGroupBox(f"{stim['name']}: {stim['kind']}")
            form = QtWidgets.QFormLayout(box)
            func = build.kinds['stimulus'].get(stim['kind'])
            name = QtWidgets.QLineEdit(stim['name'])
            name.setToolTip(hint('name', "The name of the stimulus. Its boxes on the tests tab and its data in "
                                 "the file are called after it. Press enter to rename it.",
                                 'letters, digits and _, starting with a letter', 'bar'))
            name.editingFinished.connect(lambda num=num, name=name: self.rename('stimuli', num, name.text()))
            form.addRow('name', name)
            if func is None:
                form.addRow(QtWidgets.QLabel(f"there is no kind {stim['kind']}: is its file in extras?"))
            else:
                takes_pattern = any(par['name'] == 'pattern' for par in build.parameters(func))
                if takes_pattern:
                    pat = stim.setdefault('pattern', {'kind': 'random_stripes'})
                    pick = QtWidgets.QComboBox()
                    pick.addItems(list(build.kinds['pattern']) + ['window'])
                    pick.setCurrentText(pat['kind'])
                    pick.setToolTip(hint('pattern', "What is on the cylinder. A window is a piece of the "
                                         "pattern of another cylinder, with nothing around it. The boxes "
                                         "below are those of the pattern that is picked.",
                                         'pick one of: ' + ', '.join(list(build.kinds['pattern']) + ['window'])))
                    pick.currentTextChanged.connect(lambda kind, stim=stim: self.set_pattern(stim, kind))
                    form.addRow('pattern', pick)
                    if pat['kind'] == 'window':
                        source = QtWidgets.QComboBox()
                        source.addItems([other['name'] for other in self.spec['stimuli'][:num] if 'pattern' in other])
                        if pat.get('of'):
                            source.setCurrentText(pat['of'])
                        elif source.count():
                            pat['of'] = source.currentText()
                        source.currentTextChanged.connect(lambda text, pat=pat: (pat.__setitem__('of', text),
                                                                                 self.refresh()))
                        source.setToolTip(hint('of', "The cylinder whose pattern this one is a piece of. It "
                                               "has to be made before this one: higher up in this list.",
                                               'pick one of: the cylinders above this one'))
                        form.addRow('of', source)
                        form.addRow(Form(build.Pattern.window, pat, self.refresh))
                    elif pat['kind'] in build.kinds['pattern']:
                        # 'kind' says which pattern it is: a grating has 'profile' for square or sine
                        form.addRow(Form(build.kinds['pattern'][pat['kind']], pat, self.refresh, skip=('kind',)))
                    strip = self.strip(stim)
                    if strip is not None:
                        form.addRow(strip)
                form.addRow(Form(func, stim, self.refresh, skip=('pattern', 'gain')))
            buttons = QtWidgets.QHBoxLayout()
            for label, func in (('up', lambda _=False, num=num: self.move(num, -1)),
                                ('down', lambda _=False, num=num: self.move(num, 1)),
                                ('remove', lambda _=False, num=num: self.remove_stimulus(num))):
                button = QtWidgets.QPushButton(label)
                button.clicked.connect(func)
                buttons.addWidget(button)
            buttons.addStretch(1)
            form.addRow(buttons)
            layout.addWidget(box)
        layout.addStretch(1)
        return widget

    def strip(self, stim):
        """A picture of the pattern of a cylinder, all the way around."""
        try:
            made = {}
            for other in self.spec['stimuli']:
                pat = dict(other.get('pattern') or {})
                if not pat:
                    continue
                kind = pat.pop('kind')
                # some of the functions that make patterns print as they go
                with contextlib.redirect_stdout(io.StringIO()):
                    if kind == 'window':
                        made[other['name']] = made[pat.pop('of')].window(**pat)
                    else:
                        made[other['name']] = build.kinds['pattern'][kind](**pat)
                if other is stim:
                    break
            img = made[stim['name']].rgba(rows=1)
            row = img[0] if img.shape[0] == 1 else img[img.shape[0] // 2]
            # what is not there shows as a middle gray with a tint
            gray = row[:, 0].astype(float)
            solid = row[:, 3] > 0
            rgb = [(int(val), int(val), int(val)) if on else (120, 140, 170) for val, on in zip(gray, solid)]
        except Exception:
            return None
        image = QtGui.QImage(len(rgb), 1, QtGui.QImage.Format_RGB888)
        for num, color in enumerate(rgb):
            image.setPixel(num, 0, QtGui.qRgb(*color))
        label = QtWidgets.QLabel()
        label.setPixmap(QtGui.QPixmap.fromImage(image).scaled(540, 18))
        label.setToolTip("The pattern from azimuth 0 to 360. Blue-gray is where there is nothing, "
                         "so that what is behind shows.")
        return label

    def tab_tests(self):
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(widget)
        note = QtWidgets.QLabel("A stimulus shows in the tests if it has a gain here. Give several values with "
                                "commas between them, as in  -1, 0  and there is a test for every combination.")
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addLayout(self.group_bar())
        cur = self.cur()
        shared = bool(self.spec.get('tests')) and self.group < 0
        if shared:
            words = QtWidgets.QLabel("What is filled in here is the same in every group, unless the group says "
                                     "otherwise. What varies goes into the groups.")
            words.setWordWrap(True)
            layout.addWidget(words)
        else:
            layout.addWidget(self.choose_box())
        layout.addWidget(self.test_box())
        motion_pars = {par['name']: par for par in build.parameters(build.motion)}
        tips = {name: worded(par) for name, par in motion_pars.items()}
        kind_of = {stim['name']: stim['kind'] for stim in self.spec['stimuli']}
        # the stimuli, and the choices of this group, which stand for one of several
        rows = [(stim['name'], stim['kind'], '') for stim in self.spec['stimuli']]
        if not shared:
            rows += [(alias, kind_of.get((names or [''])[0], 'cylinder'), f"one of {', '.join(names)}")
                     for alias, names in cur['choose'].items()]
        # a stimulus that a choice stands for has its boxes under the choice. With boxes
        # of its own it would be in the tests twice (which the script refuses), so they
        # only show when something is in them, to be taken out
        chosen = {} if shared else {stim: alias for alias, names in cur['choose'].items() for stim in names}
        own = {key.split('.')[0] for part in (cur['vary'], cur['fixed'], cur['places']) for key in part}
        for alias, names in ({} if shared else cur['choose']).items():
            under = [name for name in names if name in kind_of and name not in own]
            if under:
                words = QtWidgets.QLabel(f"{', '.join(under)}: in the tests as the choice {alias}. "
                                         f"What a test says about {'them' if len(under) > 1 else 'it'} "
                                         f"goes into the boxes of {alias}, below.")
                words.setWordWrap(True)
                words.setStyleSheet('color: gray; padding: 2px 6px;')
                layout.addWidget(words)
        for name, kind, what in rows:
            if name in chosen and name in kind_of:
                if name not in own:
                    continue
                what = f"the choice {chosen[name]} stands for it. Empty these boxes, and fill in {chosen[name]} below"
            box = QtWidgets.QGroupBox(name + (f": {what}" if what else ''))
            form = QtWidgets.QFormLayout(box)
            func = build.kinds['stimulus'].get(kind)
            placed = getattr(func, 'placed', False)
            pars = [par['name'] for par in build.parameters(func)] if func else []
            more = list(KEYS_ALL)
            if kind == 'points' or kind not in ('cylinder', 'spot', 'patch', 'sphere'):
                more += KEYS_OF['travels']
            # a sphere shows gratings: its tests can give a subspace, and a jitter is of no use to it
            gratings = getattr(func, 'gratings', False)
            if gratings:
                more += KEYS_OF['gratings']
            if 'pattern' in pars:
                more += KEYS_OF['pattern']
            if placed:
                more += KEYS_OF['placed']
            used = {key.split('.')[1] for part in (cur['vary'], cur['fixed']) for key in part
                    if key.split('.')[0] == name and len(key.split('.')) > 1}
            keys = [key for key in more if key in KEYS_BASIC or key in used or (name, key) in self.asked
                    or (key == 'thrust' and kind == 'points')
                    or (key in ('azimuth', 'elevation') and name not in cur['places'])]
            for key in keys:
                full = f"{name}.{key}"
                if key in MADE and isinstance(cur['fixed'].get(full), dict) and full not in cur['vary']:
                    if key != 'jitter':
                        form.addRow(self.made_box(name, key))
                    continue
                if key in ('azimuth', 'elevation') and name in cur['places']:
                    continue
                if key == 'jitter':
                    continue
                par = motion_pars.get(key, {})
                default = par.get('default')
                empty = ('the gain that the stimulus was made with' if key == 'gain' else 'none' if default is None
                         else said(default))
                form.addRow(key, self.vary_box(
                    full, tips.get(key, ''), 'closed (-1), open (0) or a number' if key == 'gain' else empty,
                    takes=TAKES.get(key) or takes_of(par), example=EXAMPLES.get(key, ''), empty=empty,
                    name=f"{name}: {key}"))
            if placed:
                form.addRow(self.places_box(name))
                if not gratings:
                    form.addRow(self.jitter_box(name))
            rest = [key for key in more if key not in keys and key != 'jitter']
            if rest:
                pick = QtWidgets.QComboBox()
                pick.addItem('more...')
                for key in rest:
                    pick.addItem(key)
                    pick.setItemData(pick.count() - 1, tips.get(key, ''), QtCore.Qt.ToolTipRole)
                pick.setToolTip("What else a test can say about this stimulus. Picking one adds a box for it.")

                def ask(index, name=name, pick=pick):
                    if index > 0:
                        key = pick.itemText(index)
                        if key in MADE:
                            self.cur()['fixed'][f"{name}.{key}"] = {}
                        self.asked.add((name, key))
                        self.rebuild()
                pick.activated.connect(ask)
                form.addRow('', pick)
            layout.addWidget(box)
        if not self.spec['stimuli']:
            layout.addWidget(QtWidgets.QLabel("There are no stimuli yet."))
        layout.addStretch(1)
        return widget

    def group_bar(self):
        """Which group of tests shows, and the buttons that add and remove one."""
        row = QtWidgets.QHBoxLayout()
        groups = self.spec.get('tests') or []
        if groups:
            self.cur()
            pick = QtWidgets.QComboBox()
            pick.addItem('in every group')
            for num, group in enumerate(groups):
                pick.addItem(f"group {num + 1} of {len(groups)}" + (f": {group['about']}" if group.get('about') else ''))
            pick.setCurrentIndex(self.group + 1)
            pick.setToolTip("Tests that are not one set of combinations go in groups, each with its own values. "
                            "This picks the group that shows below.")

            def choose(index):
                self.group = index - 1
                self.rebuild()
            pick.currentIndexChanged.connect(choose)
            row.addWidget(pick)
            if self.group >= 0:
                about = QtWidgets.QLineEdit(str(groups[self.group].get('about', '')))
                about.setPlaceholderText('about this group')
                about.setToolTip("A word about this group, for the script.")
                about.textChanged.connect(lambda text, group=groups[self.group]: (group.__setitem__('about', text),
                                                                                  self.refresh()))
                row.addWidget(about, 1)
        add = QtWidgets.QPushButton('add a group' if groups else 'split the tests into groups')
        add.setToolTip("For tests that are not one set of combinations: each group has its own values.")
        add.clicked.connect(self.add_group)
        row.addWidget(add)
        if groups and self.group >= 0:
            remove = QtWidgets.QPushButton('remove this group')
            remove.clicked.connect(self.remove_group)
            row.addWidget(remove)
        row.addStretch(1)
        return row

    def add_group(self):
        groups = self.spec.get('tests')
        if not groups:
            # the tests as they are become the first group. What is fixed stays for every group
            first = {key: self.spec.get(key) or {} for key in ('vary', 'places', 'choose')}
            for key in first:
                self.spec[key] = {}
            # what is fixed about a choice goes with the choice
            fixed = self.spec.get('fixed') or {}
            mine = [key for key in fixed if key.split('.')[0] in first['choose']
                    or (key == 'light' and fixed[key] in first['choose'])]
            first['fixed'] = {key: fixed.pop(key) for key in mine}
            self.spec['tests'] = [first, {}]
        else:
            groups.append({})
        self.group = len(self.spec['tests']) - 1
        self.rebuild()

    def remove_group(self):
        groups = self.spec.get('tests') or []
        if 0 <= self.group < len(groups):
            del groups[self.group]
        if not groups:
            self.spec.pop('tests', None)
        self.group = max(self.group - 1, 0)
        self.rebuild()

    def choose_box(self):
        """A test for each of several stimuli in turn."""
        choose = self.cur()['choose']
        box = QtWidgets.QGroupBox('a test for each of several stimuli')
        form = QtWidgets.QFormLayout(box)
        edit = QtWidgets.QLineEdit('; '.join(f"{alias}: {', '.join(names)}" for alias, names in choose.items()))
        edit.setPlaceholderText('none. As in  edge: edge_on, edge_off')
        edit.setToolTip(hint('choose', "For stimuli that differ in what they are made of (an on and an off "
                             "edge, patches of two wavelengths): the tests are made once with each of them. "
                             "The name that you give the choice then gets boxes of its own below, like a "
                             "stimulus. Press enter.",
                             'a name, a colon, and the stimuli that it stands for with commas between them. '
                             'Several choices go with ; between them',
                             'edge: edge_on, edge_off', 'every test shows the stimuli that have a gain below'))

        def typed():
            new = {}
            for part in edit.text().split(';'):
                alias, _, names = part.partition(':')
                if alias.strip() and names.strip():
                    new[alias.strip()] = [name.strip() for name in names.split(',') if name.strip()]
            cur = self.cur()
            for alias in set(cur['choose']) - set(new):
                # what was said about a choice that is gone goes with it
                for part in (cur['vary'], cur['fixed']):
                    for key in [key for key in part if key.split('.')[0] == alias]:
                        del part[key]
            cur['choose'] = new
            self.rebuild()
        edit.editingFinished.connect(typed)
        form.addRow('choose', edit)
        return box

    def test_box(self):
        """What a test has of its own."""
        box = QtWidgets.QGroupBox('the test itself')
        form = QtWidgets.QFormLayout(box)
        for key in build.TEST_KEYS:
            takes, example, empty = TEST_TAKES.get(key, ('', '', ''))
            form.addRow(key, self.vary_box(key, TEST_TIPS.get(key, ''),
                                           'that of the experiment' if key == 'duration' else 'none',
                                           takes=takes, example=example, empty=empty, name=f"test: {key}"))
        return box

    def made_box(self, name, key):
        """The boxes of something that a function makes: the wave or
        the path of a stimulus."""
        full = f"{name}.{key}"
        fixed = self.cur()['fixed']
        box = QtWidgets.QGroupBox({'wave': 'wave: a motion that repeats or wanders',
                                   'path': 'path: across a patch, on tracks',
                                   'subspace': 'subspace: another grating every few frames, at random from a set'
                                   }.get(key, key))
        box.setCheckable(True)
        box.setChecked(True)
        inner = QtWidgets.QVBoxLayout(box)

        def switch(on):
            if not on:
                fixed.pop(full, None)
                self.asked.discard((name, key))
                self.rebuild()
        box.toggled.connect(switch)
        inner.addWidget(Form(MADE[key], fixed[full], self.refresh))
        return box

    def tab_text(self):
        """The whole description as text, for what has no box."""
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(widget)
        note = QtWidgets.QLabel("The description as it is saved (see help(holocore.build.script) for all that it "
                                "can say). What has no box in the other tabs can be typed here: a part of a wave "
                                "that varies, the changes of one group, what is between the tests.")
        note.setWordWrap(True)
        layout.addWidget(note)
        edit = QtWidgets.QPlainTextEdit(json.dumps(self.clean(), indent=2))
        edit.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        edit.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        layout.addWidget(edit, 1)
        said = QtWidgets.QLabel()
        said.setWordWrap(True)
        said.setStyleSheet('color: #b00020;')
        layout.addWidget(said)
        apply = QtWidgets.QPushButton('use this text')
        apply.setToolTip("Take the description from the text above.")

        def use():
            try:
                spec = json.loads(edit.toPlainText())
                if not isinstance(spec, dict) or 'name' not in spec or 'stimuli' not in spec:
                    raise ValueError("a description has a name and stimuli")
            except ValueError as err:
                said.setText(f"this is not a description: {err}")
                return
            self.spec = self.filled(spec)
            self.asked = set()
            self.rebuild()
        apply.clicked.connect(use)
        layout.addWidget(apply)
        self.text_edit, self.text_apply = edit, apply
        return widget

    def places_box(self, name):
        """The lattice of places of a spot: a test at each of them."""
        places = self.cur()['places']
        box = QtWidgets.QGroupBox('a test at every place of a lattice')
        box.setCheckable(True)
        box.setChecked(name in places)
        box.setToolTip("In place of one azimuth and one elevation: the nodes of a lattice, "
                       "with a test at each of them.")
        inner = QtWidgets.QVBoxLayout(box)

        def switch(on):
            if on:
                places[name] = {}
                for part in (self.cur()['vary'], self.cur()['fixed']):
                    part.pop(f"{name}.azimuth", None)
                    part.pop(f"{name}.elevation", None)
            else:
                places.pop(name, None)
            self.rebuild()
        box.toggled.connect(switch)
        if name in places and isinstance(places[name], dict):
            inner.addWidget(Form(build.hex_lattice, places[name], self.refresh))
            note = QtWidgets.QLabel()
            note.setWordWrap(True)

            def words():
                where = build.places_of({'places': {name: places[name]}})[name]
                apart = build.nearest(where) if len(where) > 1 else [float('nan')]
                rows = len(set(el for az, el in where))
                return (f"{len(where)} places in {rows} row{'s' * (rows != 1)}. For the fly, each is "
                        f"{min(apart):.1f} to {max(apart):.1f} degrees from its nearest neighbour.")
            self.notes.append((note, words))
            inner.addWidget(note)
        elif name in places:
            inner.addWidget(QtWidgets.QLabel(f"{len(places[name])} places, listed in the description"))
        return box

    def jitter_box(self, name):
        """The random steps of a spot about its place."""
        key = f"{name}.jitter"
        fixed = self.cur()['fixed']
        box = QtWidgets.QGroupBox('jitter: random steps about its place')
        box.setCheckable(True)
        box.setChecked(isinstance(fixed.get(key), dict))
        inner = QtWidgets.QVBoxLayout(box)

        def switch(on):
            self.cur()['vary'].pop(key, None)
            if on:
                fixed[key] = {}
            else:
                fixed.pop(key, None)
            self.rebuild()
        box.toggled.connect(switch)
        if isinstance(fixed.get(key), dict):
            inner.addWidget(Form(build.jitter, fixed[key], self.refresh))
            note = QtWidgets.QLabel()
            note.setWordWrap(True)

            def words():
                steps = build.jitter(**fixed[key])
                side, up = steps.reach(120.)
                return (f"One round is {steps.frames} frames: {steps.frames / 120:.1f} s at 120 frames a second. "
                        f"It takes the spot up to {side:.1f} degrees to the side and {up:.1f} up or down"
                        + (" at that rate." if steps.params['sets'] == 'velocity' else "."))
            self.notes.append((note, words))
            inner.addWidget(note)
        return box

    def vary_box(self, key, tip='', placeholder='', takes='', example='', empty='', name=None):
        """A box for a key that is fixed with one value and varies
        with several. takes, example and empty are for the words that
        show when the mouse rests on it (see hint)."""
        cur = self.cur()
        box = QtWidgets.QLineEdit(', '.join(show_one(val) for val in cur['vary'][key]) if key in cur['vary']
                                  else show_one(cur['fixed'].get(key)))
        box.setToolTip(hint(name or key, tip, takes, example, empty or placeholder, several=True))
        box.setPlaceholderText(placeholder)

        def typed(text):
            vals = parse(text)
            cur['vary'].pop(key, None)
            cur['fixed'].pop(key, None)
            if len(vals) == 1:
                cur['fixed'][key] = vals[0]
            elif vals:
                cur['vary'][key] = vals
            self.refresh()
        box.textChanged.connect(typed)
        return box

    def tab_triggers(self):
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(widget)
        note = QtWidgets.QLabel("A trigger is true or false on every frame. When it turns true, the stimuli "
                                "below get another gain, or are shown or hidden, for a while.")
        note.setWordWrap(True)
        layout.addWidget(note)
        add = QtWidgets.QToolButton()
        add.setText('add a trigger')
        add.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        menu = QtWidgets.QMenu(add)
        for kind in build.kinds['trigger']:
            menu.addAction(kind, lambda kind=kind: self.add_trigger(kind))
        add.setMenu(menu)
        layout.addWidget(add)
        for num, trig in enumerate(self.spec['triggers']):
            box = QtWidgets.QGroupBox(f"{trig['name']}: {trig['kind']}")
            form = QtWidgets.QFormLayout(box)
            func = build.kinds['trigger'].get(trig['kind'])
            name = QtWidgets.QLineEdit(trig['name'])
            name.setToolTip(hint('name', "The name of the trigger. Its data are called after it: with the name "
                                 "turn, turn_on says for every frame whether its changes were on. Press enter "
                                 "to rename it.", 'letters, digits and _, starting with a letter', 'turn'))
            name.editingFinished.connect(lambda num=num, name=name: self.rename('triggers', num, name.text()))
            form.addRow('name', name)
            if func is None:
                form.addRow(QtWidgets.QLabel(f"there is no kind {trig['kind']}: is its file in extras?"))
            else:
                form.addRow(Form(func, trig, self.refresh))
            rule = next((rule for rule in self.spec['when'] if rule.get('trigger') == trig['name']), None)
            if rule is None:
                rule = {'trigger': trig['name'], 'set': {}}
                self.spec['when'].append(rule)
            doc = build.parameters(build.when)
            tips = {par['name']: worded(par) for par in doc}
            form.addRow(QtWidgets.QLabel("When it turns true:"))
            for key in ('duration', 'delay', 'refractory'):
                form.addRow(key, self.rule_box(rule, f"{trig['name']}.{key}", key, tips.get(key, ''),
                                               'while it is true' if key == 'duration' else '0',
                                               takes='a number of seconds', example='0.2',
                                               name=f"{trig['name']}: {key}"))
            for stim in self.spec['stimuli']:
                form.addRow(f"{stim['name']} gain", self.rule_box(
                    rule.setdefault('set', {}), f"{trig['name']}.{stim['name']}.gain", f"{stim['name']}.gain",
                    f"The gain that {stim['name']} gets when the trigger turns true, for as long as the change "
                    f"lasts.", 'no change', takes=TAKES['gain'], example='open',
                    name=f"{trig['name']}: {stim['name']} gain"))
                shown = QtWidgets.QComboBox()
                shown.addItems(['no change', 'show', 'hide'])
                current = rule['set'].get(f"{stim['name']}.shown")
                shown.setCurrentIndex(0 if current is None else (1 if current else 2))
                shown.setToolTip(hint(f"{trig['name']}: {stim['name']} shown", "Show or hide it when the "
                                      "trigger turns true. To show a stimulus that starts hidden, set hidden "
                                      "to true for it on the tests tab (under more...).",
                                      'pick one of: no change, show, hide'))

                def set_shown(index, rule=rule, key=f"{stim['name']}.shown"):
                    if index == 0:
                        rule['set'].pop(key, None)
                    else:
                        rule['set'][key] = index == 1
                    self.refresh()
                shown.currentIndexChanged.connect(set_shown)
                form.addRow(f"{stim['name']} shown", shown)
            remove = QtWidgets.QPushButton('remove')
            remove.clicked.connect(lambda _=False, num=num: self.remove_trigger(num))
            form.addRow(remove)
            layout.addWidget(box)
        # the signals to store
        box = QtWidgets.QGroupBox('store for every frame')
        inner = QtWidgets.QVBoxLayout(box)
        for name, sig in build.signals.items():
            tick = QtWidgets.QCheckBox(f"{name}" + (f"  ({sig.units})" if sig.units else ''))
            tick.setToolTip(sig.about + ("  It needs the wing ring of the video display to cross both strokes."
                                         if 'wings' in sig.needs else ''))
            tick.setChecked(name in self.spec['signals'])

            def set_signal(on, name=name):
                if on and name not in self.spec['signals']:
                    self.spec['signals'].append(name)
                elif not on and name in self.spec['signals']:
                    self.spec['signals'].remove(name)
                self.refresh()
            tick.toggled.connect(set_signal)
            inner.addWidget(tick)
        layout.addWidget(box)
        layout.addStretch(1)
        return widget

    def rule_box(self, target, vary_key, key, tip, placeholder, takes='', example='', name=None):
        """A box for something about a trigger: one value goes with the
        trigger, several make it vary between the tests."""
        vary = self.cur()['vary']
        current = vary.get(vary_key, target.get(key))
        box = QtWidgets.QLineEdit(show(current))
        box.setToolTip(hint(name or key, tip, takes, example, placeholder, several=True))
        box.setPlaceholderText(placeholder)

        def typed(text):
            vals = parse(text)
            vary.pop(vary_key, None)
            target.pop(key, None)
            if len(vals) == 1:
                target[key] = vals[0]
            elif vals:
                vary[vary_key] = vals
            self.refresh()
        box.textChanged.connect(typed)
        return box

    # ---- changes to the lists
    def unused(self, base, taken):
        name, num = base, 2
        while name in taken:
            name, num = f"{base}{num}", num + 1
        return name

    def names(self):
        return [stim['name'] for stim in self.spec['stimuli']] + [trig['name'] for trig in self.spec['triggers']]

    def add_stimulus(self, kind):
        base = {'cylinder': 'bg', 'points': 'dots'}.get(kind, kind)
        stim = {'name': self.unused(base, self.names()), 'kind': kind}
        func = build.kinds['stimulus'][kind]
        if any(par['name'] == 'pattern' for par in build.parameters(func)):
            stim['pattern'] = {'kind': 'random_stripes'}
        self.spec['stimuli'].append(stim)
        # a stimulus with a place starts on the eye, where it stays put
        self.cur()['fixed'][f"{stim['name']}.gain"] = build.OPEN if getattr(func, 'placed', False) else build.CLOSED
        self.rebuild()

    def set_pattern(self, stim, kind):
        stim['pattern'] = {'kind': kind}
        self.rebuild()

    def forget(self, name):
        """Take everything about a stimulus or a trigger out of the tests."""
        every = self.parts()
        for part in ([one['vary'] for one in every] + [one['fixed'] for one in every]
                     + [(self.spec.get('rest') or {}).get('fixed', {})]):
            for key in [key for key in part if name in key.split('.')[:-1]]:
                del part[key]
        for rule in self.spec['when'] + [rule for one in every for rule in one.get('when') or [] if one is not self.spec]:
            for key in [key for key in rule.get('set', {}) if key.split('.')[0] == name]:
                del rule['set'][key]
        for one in every:
            one['places'].pop(name, None)
            # a choice without it, or without the choice if nothing is left of it
            for alias in list(one['choose']):
                one['choose'][alias] = [other for other in one['choose'][alias] if other != name]
                if not one['choose'][alias]:
                    del one['choose'][alias]

    def remove_stimulus(self, num):
        stim = self.spec['stimuli'].pop(num)
        self.forget(stim['name'])
        for other in self.spec['stimuli']:
            if (other.get('pattern') or {}).get('of') == stim['name']:
                other['pattern'] = {'kind': 'random_stripes'}
        self.rebuild()

    def move(self, num, step):
        stimuli = self.spec['stimuli']
        if 0 <= num + step < len(stimuli):
            stimuli[num], stimuli[num + step] = stimuli[num + step], stimuli[num]
            self.rebuild()

    def rename(self, group, num, new):
        """Give a stimulus or a trigger another name, everywhere."""
        item = self.spec[group][num]
        old = item['name']
        new = new.strip()
        if new == old:
            return
        if not new.isidentifier() or new in self.names():
            self.problem.setText(f"{new!r} cannot be its name: use letters, digits and _, and a name that is free")
            return
        item['name'] = new

        def swap(key):
            parts = key.split('.')
            return '.'.join(new if part == old and num < len(parts) - 1 else part for num, part in enumerate(parts))
        every = self.parts()
        for one in every:
            for part in ('vary', 'fixed'):
                one[part] = {swap(key): val for key, val in one[part].items()}
            if isinstance(one['fixed'].get('light'), str) and one['fixed']['light'] == old:
                one['fixed']['light'] = new
            if group == 'stimuli':
                one['places'] = {new if key == old else key: val for key, val in one['places'].items()}
                one['choose'] = {alias: [new if name == old else name for name in names]
                                 for alias, names in one['choose'].items()}
        if self.spec.get('rest'):
            self.spec['rest']['fixed'] = {swap(key): val for key, val in self.spec['rest'].get('fixed', {}).items()}
        for rule in self.spec['when'] + [rule for one in every for rule in one.get('when') or [] if one is not self.spec]:
            rule['set'] = {swap(key): val for key, val in rule.get('set', {}).items()}
            if group == 'triggers' and rule.get('trigger') == old:
                rule['trigger'] = new
        for other in self.spec['stimuli']:
            if (other.get('pattern') or {}).get('of') == old:
                other['pattern']['of'] = new
        self.rebuild()

    def add_trigger(self, kind):
        name = self.unused({'saccade': 'turn'}.get(kind, kind), self.names())
        self.spec['triggers'].append({'name': name, 'kind': kind})
        self.spec['when'].append({'trigger': name, 'duration': .2, 'set': {}})
        self.rebuild()

    def remove_trigger(self, num):
        trig = self.spec['triggers'].pop(num)
        self.spec['when'] = [rule for rule in self.spec['when'] if rule.get('trigger') != trig['name']]
        self.forget(trig['name'])
        self.rebuild()

    # ---- files
    def new(self):
        self.spec, self.fn = self.empty(), None
        self.group, self.asked = 0, set()
        self.rebuild(keep=0)

    def load(self, fn):
        with open(fn, 'r', encoding='utf-8') as file:
            spec = json.load(file)
        self.spec = self.filled(spec)
        self.group, self.asked = 0, set()
        self.fn = os.path.abspath(fn)
        if self.spec.get('extras'):
            try:
                build.load_extras(self.spec['extras'], self.folder)
            except Exception as err:
                self.problem.setText(str(err))

    def open(self):
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'open a description', self.folder, 'descriptions (*.json)')
        if fn:
            self.load(fn)
            self.rebuild(keep=0)

    def write(self, script_fn):
        """Write the script and, next to it, its description."""
        text = self.refresh()
        if text is None:
            raise ValueError(self.problem.text())
        with open(script_fn, 'w', encoding='utf-8', newline='\n') as file:
            file.write(text)
        json_fn = os.path.splitext(script_fn)[0] + '.json'
        with open(json_fn, 'w', encoding='utf-8', newline='\n') as file:
            json.dump(self.clean(), file, indent=2)
        return script_fn, json_fn

    def save(self):
        if self.refresh() is None:
            QtWidgets.QMessageBox.warning(self, 'not saved', "There is no script to save yet:\n" + self.problem.text())
            return
        start = self.fn and os.path.splitext(self.fn)[0] + '.py'
        if not start:
            start = os.path.join(self.folder, build.slug(self.spec['name']) + '_exp.py')
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'save the script', start, 'experiment scripts (*exp.py)')
        if not fn:
            return
        if not fn.endswith('exp.py'):
            fn = os.path.splitext(fn)[0] + '_exp.py'
        script_fn, json_fn = self.write(fn)
        self.fn = json_fn
        self.statusBar().showMessage(f"wrote {script_fn} and {os.path.basename(json_fn)}", 8000)

    def preset(self):
        """The set of devices that the experiment starts from."""
        value = self.spec.get('devices')
        preset = value if isinstance(value, str) else (value or {}).get('preset', 'magnocube')
        return preset if preset in build.PRESETS else 'magnocube'

    def try_out(self):
        """Run the experiment now, and keep nothing of it: in the
        window of run_gui.py with a make believe fly or, with the
        devices of the phone, as the page of the phone draws it, in
        the browser of this computer (see PhoneTry)."""
        if self.refresh() is None:
            QtWidgets.QMessageBox.warning(self, 'cannot try it', self.problem.text())
            return
        temp = tempfile.mkdtemp(prefix='holocube_try_')
        self.tries.append(temp)
        folder = os.path.join(temp, 'experiments')
        os.makedirs(folder)
        script_fn, json_fn = self.write(os.path.join(folder, build.slug(self.spec['name']) + '_exp.py'))
        if self.preset() == 'phone':
            return self.try_phone(json_fn)
        # the files of your own that it imports have to be next to it
        for name in self.spec.get('extras', []):
            source = os.path.join(self.folder, name + '.py')
            if os.path.exists(source):
                with open(source, 'rb') as file, open(os.path.join(folder, name + '.py'), 'wb') as copy:
                    copy.write(file.read())
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        args = [os.path.join(root, 'run_gui.py'), '--camera', 'dummy-saccades', '--wings', '--no-record',
                '--experiments', folder, '--data', os.path.join(temp, 'data')] + self.run_args
        started, pid = QtCore.QProcess.startDetached(sys.executable, args, root)
        self.tried = {'args': args, 'folder': temp, 'pid': pid, 'started': started}
        self.statusBar().showMessage("started it in another window, with a make believe fly" if started
                                     else "it did not start", 8000)

    def try_phone(self, json_fn):
        """Run the description on the page of the phone, watched in
        the preview: python run_web.py description.json --try. A
        camera that the experiment has ticked is a make believe fly."""
        if self.phone_try is not None:
            # one at a time
            self.phone_try.close()
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        temp = os.path.dirname(os.path.dirname(json_fn))
        args = ['-u', os.path.join(root, 'run_web.py'), json_fn, '--try', '--data', os.path.join(temp, 'data')]
        try:
            camera = bool(build.as_devices(self.spec.get('devices'))['camera'])
        except ValueError:
            camera = False
        if camera:
            args += ['--camera', 'dummy-saccades', '--wings']
        args += self.web_args
        self.phone_try = PhoneTry(self, args, root, self.spec['name'])
        self.phone_try.show()
        self.tried = {'args': args, 'folder': temp, 'phone': True,
                      'started': True}
        self.statusBar().showMessage("started it as the page of the phone draws it: the preview opens in the browser",
                                     8000)

    def closeEvent(self, event):
        if self.phone_try is not None:
            self.phone_try.close()
        # what was written for trying things out. A try that still runs keeps its files
        for temp in self.tries:
            shutil.rmtree(temp, ignore_errors=True)
        super().closeEvent(event)

    def help(self):
        box = QtWidgets.QDialog(self)
        box.setWindowTitle('adding your own')
        box.resize(760, 720)
        layout = QtWidgets.QVBoxLayout(box)
        text = QtWidgets.QTextBrowser()
        text.setHtml(HELP)
        layout.addWidget(text)
        box.show()
        self.help_box = box


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(prog='python -m holocore.builder', description=__doc__.split('\n')[0])
    parser.add_argument('description', nargs='?', help="a description to open (a json file)")
    parser.add_argument('--experiments', default='magno_experiments',
                        help="the folder that the scripts are saved to (default: magno_experiments)")
    args, rest = parser.parse_known_args(argv)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    window = Builder(args.experiments, args.description, run_args=rest)
    window.show()
    return app.exec_()


if __name__ == '__main__':
    from holocore import builder as _builder
    sys.exit(_builder.main())
