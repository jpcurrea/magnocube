"""One window for running experiments on the magnetic tether.

    python run_gui.py --camera dummy --viewport desk_viewport.config

starts this window, and this window starts run_magno.py (with the
same options) as its own process, so that nothing here can hold up a
frame of the stimulus. It shows

- the video of the fly with the tracking rings and settings, which is
  the video display of magnocube (video_player_server.py) as it was
- the stimulus around the video, drawn here from small pictures of
  the viewports, as the walls of a box or as a ring
- a ring around the fly with a histogram of its heading in the test
  that is running, as the circ_hist of magno_tracker draws it
- what the stimulus program prints, in the console at the bottom
- a small button for each experiment. The keys do the same: 1 to 9
  start an experiment, backspace aborts it and escape quits
- what the fly sees of the stimulus, as a fisheye or as a map of all
  directions, in a panel of its own (the display menu, holocore.eyes)
- display options, in the display menu of the bar at the top. They are
  kept in holocube_gui.json and can be set
  from an experiment with hc.gui.set(surround='ring', ...)

With --play and the data file of a recorded experiment,

    python run_gui.py --play data/revolving_fbar/2026_12_24_13_30_21.h5

the same window plays the recording back: the video, the tracking and
the stimulus as they were at each frame (see holocore.playback). The
band under the video is the recording from start to end, with a block
for each test. Click or drag in it, or use the keys: space plays and
pauses, left and right step one frame (ten with shift), up and down go
to the next and the previous test, home and end to the ends, and [ and ]
change the speed.

Needs PyQt5 and pyqtgraph.
"""
import atexit
import json
import os
import secrets
import shutil
import sys
import tempfile
import threading
import time
from multiprocessing.connection import Listener

import numpy as np
import pyqtgraph as pg
from PyQt5 import QtCore, QtGui, QtWidgets

from holocore import eyes
from holocore import playback
from holocore import surround as surround_module
from holocore import video_player_server as player
from holocore.surround import Surround

# the display options, with their values at the start
DEFAULTS = {
    'objective': True,        # show the video as the camera sees it
    'subjective': True,       # show it turned so that the fly always points up
    'surround': 'cube',       # the stimulus around the video: 'cube', 'ring' or 'off'
    'traces': 'horizontal',   # time runs along ('horizontal') or up ('vertical') the plots
    'anchor': 'objective',    # 'objective': a fixed axis, 'relative': the axis follows the fly
    'wrap': True,             # angles from 0 to 360, or unwrapped
    'histogram': True,        # a ring around the fly: where it has been heading in this test
    'histogram_bins': 100,    # the number of wedges in that ring
    'surround_turns': 3,      # quarter turns of the surround, to line it up with the video
    'surround_mirror': False,  # mirror the surround, for a camera on the other side
    'fly_eye': 'off',         # what the fly sees of the stimulus: 'fisheye', 'map' or 'off'
}
CHOICES = {'surround': ('cube', 'ring', 'off'), 'traces': ('horizontal', 'vertical'),
           'anchor': ('objective', 'relative'), 'fly_eye': ('off',) + eyes.KINDS}
EYE_SIDE = 300   # the height in pixels of the picture of what the fly sees
BIG = 16777215  # what Qt calls no limit on a size
MAX_SAMPLES = 20000


def check_options(options):
    """Keep the options that exist, with values of the right kind."""
    good = {}
    for key, val in options.items():
        if key not in DEFAULTS:
            print(f"[gui] there is no display option {key}")
        elif key in CHOICES and val not in CHOICES[key]:
            print(f"[gui] {key} can be {', '.join(CHOICES[key])}, not {val}")
        elif isinstance(DEFAULTS[key], bool):
            good[key] = bool(val)
        elif isinstance(DEFAULTS[key], int):
            good[key] = int(val)
        else:
            good[key] = val
    return good


class HistogramRing(pg.GraphicsObject):
    """Where the fly has been heading, as a ring of wedges around it.

    It is the ring histogram of magno_tracker (circ_hist): each wedge
    is a range of headings, and the more often the fly pointed there
    the more of the colour it gets, from nothing up to the full colour
    for the wedge with the most. On the ring there is a dot at the mean
    direction and an arc of one circular standard deviation to each
    side of it. The wedge for a heading lies where the head of the fly
    points at that heading.
    """

    def __init__(self, bins=100, color=(212, 189, 94)):
        super().__init__()
        self.color = color
        self.inner, self.outer = .9, 1.
        self.density = np.zeros(bins)
        self.mean = None
        self.arc = None
        self.paths = []
        self.setZValue(5)
        self.make_paths()

    def make_paths(self):
        """One outline for every wedge."""
        edges = np.linspace(0, 2 * np.pi, len(self.density) + 1)
        self.paths = []
        for start, stop in zip(edges[:-1], edges[1:]):
            angs = np.linspace(start, stop, 4)
            xs = np.append(self.outer * np.cos(angs), self.inner * np.cos(angs[::-1]))
            ys = np.append(self.outer * np.sin(angs), self.inner * np.sin(angs[::-1]))
            path = QtGui.QPainterPath()
            path.addPolygon(QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in zip(xs, ys)]))
            path.closeSubpath()
            self.paths.append(path)

    def set_radii(self, inner, outer):
        self.prepareGeometryChange()
        self.inner, self.outer = float(inner), float(outer)
        self.make_paths()
        self.set_data(self.density, self.mean, getattr(self, 'spread', 0.))

    def set_bins(self, bins):
        if bins != len(self.density):
            self.density = np.zeros(bins)
            self.mean = self.arc = None
            self.make_paths()
            self.update()

    def set_data(self, density, mean=None, spread=0.):
        """density: a number from 0 to 1 for every wedge. mean and
        spread: the mean direction and the half width of the arc
        around it, in radians (no mean, no arc)."""
        self.density = np.asarray(density, dtype=float)
        self.mean, self.spread = mean, spread
        self.arc = None
        if mean is not None:
            radius = (self.inner + self.outer) / 2
            angs = np.linspace(mean - spread, mean + spread, max(2, int(np.degrees(2 * spread)) + 2))
            self.arc = QtGui.QPainterPath()
            self.arc.moveTo(radius * np.cos(angs[0]), radius * np.sin(angs[0]))
            for ang in angs[1:]:
                self.arc.lineTo(radius * np.cos(ang), radius * np.sin(ang))
        self.update()

    def boundingRect(self):
        reach = self.outer * 1.08
        return QtCore.QRectF(-reach, -reach, 2 * reach, 2 * reach)

    def paint(self, painter, *args):
        # the wedges, without smoothing so that neighbours meet without a seam
        painter.setRenderHint(QtGui.QPainter.Antialiasing, False)
        for path, density in zip(self.paths, self.density):
            if density > 0:
                color = QtGui.QColor(*self.color)
                color.setAlphaF(min(1., float(density)))
                painter.fillPath(path, color)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        painter.setBrush(QtCore.Qt.NoBrush)
        pen = QtGui.QPen(QtGui.QColor(120, 120, 120, 160))
        pen.setCosmetic(True)
        pen.setWidthF(1)
        painter.setPen(pen)
        for radius in (self.inner, self.outer):
            painter.drawEllipse(QtCore.QPointF(0, 0), radius, radius)
        if self.arc is None:
            return
        # the arc and the dot, with a dark edge to stand out from the wedges
        radius = (self.inner + self.outer) / 2
        dot = QtCore.QPointF(radius * np.cos(self.mean), radius * np.sin(self.mean))
        for color, width, size in ((QtGui.QColor(0, 0, 0), 5, 11), (QtGui.QColor(*self.color), 2.5, 7)):
            pen = QtGui.QPen(color)
            pen.setCosmetic(True)
            pen.setCapStyle(QtCore.Qt.RoundCap)
            pen.setJoinStyle(QtCore.Qt.RoundJoin)
            pen.setWidthF(width)
            painter.setPen(pen)
            painter.drawPath(self.arc)
            pen.setWidthF(size)
            painter.setPen(pen)
            painter.drawPoint(dot)


def heading_histogram(angles, bins):
    """Count headings (radians) in wedges that start at 0. Gives the
    counts, the mean direction, the vector strength and the circular
    standard deviation (radians), or None when there are no headings."""
    angles = np.asarray(angles, dtype=float)
    angles = angles[np.isfinite(angles)]
    if len(angles) == 0:
        return None
    counts, _ = np.histogram(angles % (2 * np.pi), bins=np.linspace(0, 2 * np.pi, bins + 1))
    cos, sin = np.cos(angles).mean(), np.sin(angles).mean()
    strength = min(1., float(np.hypot(cos, sin)))
    spread = np.pi if strength < 1e-9 else min(np.pi, float(np.sqrt(max(0., -2 * np.log(strength)))))
    return counts, float(np.arctan2(sin, cos)), strength, spread


class TrackingView(player.VideoGUI):
    """The video display of magnocube as a part of the window.

    It is the same widget with the same settings. What changes: the
    stimulus around the video is drawn here (holocore.surround), the
    two views can be hidden, and the plots follow the display options.
    """

    def __init__(self, options, **kwargs):
        self.options = options
        self.surround = None
        self.surround_key = None
        self.viewports = []
        self.texture_size = 192
        self.embedded = False
        super().__init__(**kwargs)
        self.embedded = True
        self.setWindowFlags(QtCore.Qt.Widget)
        # the names and values over the sliders were black on black
        sliders = [self.threshold_slider, self.inner_slider, self.outer_slider]
        if self.wingbeat_analysis:
            sliders.append(self.wing_slider)
        for slider in sliders:
            slider.label.setStyleSheet("color: white")
        # the ring histogram of the heading, at the edge of the video in both views
        half = min(self.img_height, self.img_width) / 2
        self.hist_summary = ''
        self.hist_rings = []
        for view in (self.view_objective, self.view_relative):
            ring = HistogramRing(bins=options['histogram_bins'])
            # as in magno_tracker, about a fifth of the radius wide
            ring.set_radii(.8 * half, half)
            view.addItem(ring, ignoreBounds=True)
            self.hist_rings.append(ring)
        self.trace_layout = 'horizontal'
        self.plot_widths = None
        # the plots beside the views keep to a third of the width
        self.window.ci.geometryChanged.connect(self.fit_plot_widths)
        self.apply_options()

    def show(self):
        # VideoGUI shows itself as a window when it is made. Here it
        # waits until it has been put into the main window
        if self.embedded:
            super().show()

    # ------------------------------------------------------ the options
    def apply_options(self):
        """Arrange the views and the plots as the options say."""
        opts = self.options
        layout = self.window.ci.layout
        for view, col, on in ((self.view_objective, 0, opts['objective']),
                              (self.view_relative, 1, opts['subjective'])):
            view.setVisible(on)
            layout.setColumnMaximumWidth(col, BIG if on else 0)
            layout.setColumnStretchFactor(col, 10 if on else 0)
        if opts['traces'] != self.trace_layout:
            self.trace_layout = opts['traces']
            plots = [self.heading_plot]
            if self.wingbeat_analysis:
                plots += [self.wba_plot]
            for plot in plots:
                self.window.removeItem(plot)
            for num, plot in enumerate(plots):
                if self.trace_layout == 'vertical':
                    plot.setMaximumHeight(BIG)
                    self.window.addItem(plot, row=0, col=2 + num)
                else:
                    plot.setMinimumWidth(0)
                    plot.setMaximumWidth(BIG)
                    plot.setMaximumHeight(200 if num == 0 else 140)
                    self.window.addItem(plot, row=1 + num, col=0, colspan=2)
            self.plot_widths = None
            self.fit_plot_widths()
            self.line_up_plots()
        self.surround_key = None   # make the surround again
        for ring in self.hist_rings:
            ring.setVisible(bool(opts['histogram']))
            ring.set_bins(max(4, int(opts['histogram_bins'])))
        self.update_histogram()
        self.update_plots()

    def fit_plot_widths(self):
        """With the time running up the plots, they stand beside the
        views: keep them, together, to a third of the width of the
        display at most."""
        if self.trace_layout != 'vertical':
            return
        third = self.window.ci.size().width() / 3.
        if third <= 0:
            return
        if self.wingbeat_analysis:
            widths = [min(300., .56 * third), min(240., .44 * third - 6)]
            plots = [self.heading_plot, self.wba_plot]
        else:
            widths = [min(300., third)]
            plots = [self.heading_plot]
        widths = [max(int(width), 60) for width in widths]
        if widths == self.plot_widths:
            return
        self.plot_widths = widths
        for plot, width in zip(plots, widths):
            plot.setMinimumWidth(min(.8 * width, plot.maximumWidth()))
            plot.setMaximumWidth(width)
            plot.setMinimumWidth(.8 * width)

    def line_up_plots(self):
        """Give the heading plot and the wing plot the same room for
        their axes, so that a time is at the same place in both."""
        if not self.wingbeat_analysis:
            return
        head, wing = self.heading_plot, self.wba_plot
        if self.trace_layout == 'vertical':
            # the wing plot has an axis at the top: the heading plot gets
            # an empty one of the same height
            head.showAxis('top')
            head.getAxis('top').setStyle(showValues=False)
            head.getAxis('top').setTicks([[]])
            head.hideAxis('right')
            for plot in (head, wing):
                plot.getAxis('top').setHeight(44)
                plot.getAxis('bottom').setHeight(44)
                plot.getAxis('left').setWidth(None)
                plot.getAxis('right').setWidth(None)
        else:
            head.hideAxis('top')
            head.showAxis('right')
            head.getAxis('right').setStyle(showValues=False)
            head.getAxis('right').setTicks([[]])
            for plot in (head, wing):
                plot.getAxis('top').setHeight(None)
                plot.getAxis('bottom').setHeight(None)
                plot.getAxis('left').setWidth(58)
                plot.getAxis('right').setWidth(58)

    def set_viewports(self, viewports, texture_size):
        self.viewports, self.texture_size = viewports, texture_size
        self.surround_key = None

    def get_surround(self):
        """The table for the surround, made again when an option changes."""
        opts = self.options
        key = (opts['surround'], opts['surround_turns'], opts['surround_mirror'], self.texture_size)
        if key != self.surround_key:
            self.surround_key = key
            if opts['surround'] == 'off' or not self.viewports:
                self.surround = None
            else:
                # as wide as the border of magnocube: a quarter of the video
                self.surround = Surround(
                    [vp['matrix'] for vp in self.viewports], self.texture_size,
                    video=self.img_height, pad=self.img_height // 4, layout=opts['surround'],
                    turns=opts['surround_turns'], mirror=opts['surround_mirror'])
        return self.surround

    def facing(self):
        """Where the fly faces among the viewports: (x, 0, z), or None
        without a heading.

        The surround is lined up with the video (its quarter turns and
        its mirror), so the fly faces what the surround shows on the
        side of the video that its head points to.
        """
        if not np.isfinite(self.heading):
            return None
        # the head is drawn at the angle of the heading in the view. A
        # step that way, in the numbers of the picture as it is shown
        first, second = np.cos(self.heading), np.sin(self.heading)
        image = self.image_objective
        try:
            start = image.mapFromView(QtCore.QPointF(0., 0.))
            end = image.mapFromView(QtCore.QPointF(100. * first, 100. * second))
            first, second = end.x() - start.x(), end.y() - start.y()
        except (AttributeError, TypeError):
            pass   # the view is not laid out yet: it has y up and no turn
        down, across = (second, first) if image.axisOrder == 'row-major' else (first, second)
        if self.rotate270:
            # what is shown is the picture turned half round
            down, across = -down, -across
        x, z = surround_module.level_direction(down, across, self.options['surround_turns'],
                                               self.options['surround_mirror'])
        return np.array([x, 0., z])

    # ------------------------------------------------------ the video
    def update_frame(self, frame, strip=None):
        """Show a frame of the fly, with the stimulus around it."""
        if self.thresholding_check.isChecked():
            frame = 255 * (frame > self.threshold_slider.x).astype('uint8')
        if self.invert_check.isChecked():
            frame = 255 - frame
        surround = self.get_surround()
        if surround is not None and strip is not None and strip.shape[1] == surround.size:
            img, pad = surround.compose(strip, frame), surround.pad
        else:
            img, pad = frame, 0
        if pad != self.border_pad:
            self.border_pad = pad
            self.plot_cardinal_directions()
            # room for the surround, and for the 0, 90, 180 and 270 around it
            half = max(self.img_height, self.img_width) / 2 + pad
            reach = half + 90 if pad else half * 2 ** .5
            self.view_objective.setRange(xRange=(-reach, reach), yRange=(-reach, reach), padding=0)
            reach = half + 20 if pad else half * 2 ** .5
            self.view_relative.setRange(xRange=(-reach, reach), yRange=(-reach, reach), padding=0)
        if self.rotate270:
            img = img[::-1, ::-1]
        for image, on in ((self.image_objective, self.options['objective']),
                          (self.image_relative, self.options['subjective'])):
            if on:
                # bytes are shown as they are, which skips a rescaling of every pixel
                levels = None if img.dtype == np.uint8 else (0, 255)
                image.setImage(img, autoLevels=False, levels=levels)

    # ------------------------------------------------------ the plots
    def trim_data(self):
        """Keep the plots from growing without end between experiments."""
        size = len(self.data.get('heading', []))
        if size > MAX_SAMPLES:
            drop = size - MAX_SAMPLES * 3 // 4
            self.start_time += (self.current_time - self.start_time) * drop / size
            for key, vals in self.data.items():
                if key != 'img' and len(vals) == size:
                    self.data[key] = vals[drop:]

    def update_histogram(self):
        """Count the headings since the plots were last cleared, which
        is at the start of each test, and show them on the rings."""
        if not self.options['histogram']:
            self.hist_summary = ''
            return
        bins = len(self.hist_rings[0].density)
        result = heading_histogram(self.data.get('heading', []), bins)
        if result is None:
            self.hist_summary = ''
            for ring in self.hist_rings:
                ring.set_data(np.zeros(bins))
            return
        counts, mean, strength, spread = result
        for ring in self.hist_rings:
            ring.set_data(counts / counts.max(), mean, spread)
        self.hist_summary = (f"heading: n {counts.sum()}   mean {np.degrees(mean) % 360:.0f}°   "
                             f"r {strength:.2f}   sd {np.degrees(spread):.0f}°")

    def update_plots(self):
        super().update_plots()
        if not self.embedded:
            return
        if self.heading is not None and not np.isnan(self.heading):
            # in the subjective view the ring turns with the video, and moves
            # with it when the video is shifted to keep the fly in the middle
            transform = QtGui.QTransform()
            transform.rotate(-np.degrees(self.heading) + 90)
            if self.com_shift is not None:
                transform.translate(-float(self.com_shift[0]), -float(self.com_shift[1]))
            self.hist_rings[1].setTransform(transform)
        opts = self.options
        vertical = opts['traces'] == 'vertical'
        as_before = not vertical and opts['anchor'] == 'relative' and not opts['wrap']
        if as_before or self.heading is None or np.isnan(self.heading):
            return
        plot = self.heading_plot
        self.heading_relative_axis.hide()
        span = self.current_time - self.start_time
        shown = None
        for curve, key in ((self.heading_plot_raw, 'heading'), (self.heading_plot_smooth, 'heading_smooth')):
            vals = self.data.get(key, [])
            if len(vals) == 0:
                curve.setData(x=[], y=[])
                continue
            angles = np.degrees(np.unwrap(np.asarray(vals, dtype=float)))
            times = np.linspace(0, span, len(angles))
            if key == 'heading':
                shown = (times, angles)
            if opts['wrap'] and opts['anchor'] == 'objective':
                # break the line where it goes off one side and comes back on the other
                angles = angles % 360
                jumps = np.flatnonzero(np.abs(np.diff(angles)) > 180) + 1
                angles = np.insert(angles, jumps, np.nan)
                times = np.insert(times, jumps, times[jumps])
            if vertical:
                curve.setData(x=angles, y=times, connect='finite')
            else:
                curve.setData(x=times, y=angles, connect='finite')
        if shown is None:
            return
        times, angles = shown
        time_low, time_high = span - self.time_scale, span
        if opts['anchor'] == 'relative':
            low, high = angles[-1] - self.heading_pad, angles[-1] + self.heading_pad
        elif opts['wrap']:
            low, high = 0, 360
        else:
            recent = angles[times >= time_low]
            low, high = recent.min() - 20, recent.max() + 20
        step = 45 if high - low <= 720 else 90 * int(np.ceil((high - low) / 1440))
        if vertical and plot.size().width() < 330 and high - low > 180:
            # a narrow plot has no room for a number every 45 degrees
            step = max(step, 90)
        ticks = np.arange(step * np.ceil(low / step), high + 1e-9, step)
        label = (lambda val: str(int(val % 360))) if opts['wrap'] and opts['anchor'] == 'relative' \
            else (lambda val: str(int(val)))
        angle_ticks = [[(float(val), label(val)) for val in ticks]]
        time_step = 1 if self.time_scale <= 10 else 5 if self.time_scale <= 60 else 10
        time_ticks = [[(int(val), str(int(val))) for val in
                       np.arange(time_step * np.ceil(max(time_low, 0) / time_step), time_high + 1e-9, time_step)]]
        name = 'heading (°)' if opts['wrap'] else 'unwrapped heading (°)'
        angle_axis, time_axis = ('bottom', 'left') if vertical else ('left', 'bottom')
        plot.setLabel(angle_axis, name)
        plot.setLabel(time_axis, 'time (s)')
        plot.getAxis(angle_axis).setTicks(angle_ticks)
        plot.getAxis(time_axis).setTicks(time_ticks)
        if vertical:
            plot.setXRange(low, high, padding=0)
            plot.setYRange(time_low, time_high, padding=0)
            # the wing plots, if there are any, are turned the same way
            # where they are drawn (VideoGUI.update_plots)
        else:
            plot.setYRange(low, high, padding=0)
            plot.setXRange(time_low, time_high, padding=0)


class EyeView(QtWidgets.QWidget):
    """A picture that fills this widget as far as its shape allows."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.picture = None
        self.setMinimumSize(160, 120)

    def sizeHint(self):
        return QtCore.QSize(340, 340)

    def set_picture(self, img):
        """Show an array (height, width, 3) of bytes."""
        img = np.ascontiguousarray(img)
        height, width = img.shape[:2]
        # the copy owns its bytes, so the array can go
        self.picture = QtGui.QImage(img.data, width, height, 3 * width, QtGui.QImage.Format_RGB888).copy()
        self.update()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor(*eyes.AROUND))
        if self.picture is None:
            return
        size = self.picture.size().scaled(self.size(), QtCore.Qt.KeepAspectRatio)
        left, top = (self.width() - size.width()) // 2, (self.height() - size.height()) // 2
        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        painter.drawImage(QtCore.QRect(left, top, size.width(), size.height()), self.picture)


class OptionsMenu(QtWidgets.QMenu):
    """The display options, as the menu of a button in the bar at the top."""
    changed = QtCore.pyqtSignal(dict)
    # None is a line between the groups
    ITEMS = (('objective', "objective view", None),
             ('subjective', "subjective view", None),
             None,
             ('surround', "surround", CHOICES['surround']),
             ('histogram', "heading histogram ring", None),
             ('histogram_bins', "histogram wedges", (24, 36, 72, 100, 180, 360)),
             ('fly_eye', "what the fly sees", CHOICES['fly_eye']),
             None,
             ('traces', "plots", CHOICES['traces']),
             ('anchor', "plot axis", CHOICES['anchor']),
             ('wrap', "angles from 0 to 360", None),
             None,
             ('surround_turns', "quarter turns of the surround", (0, 1, 2, 3)),
             ('surround_mirror', "mirror the surround", None))

    def __init__(self, options, parent=None):
        super().__init__("display", parent)
        self.checks, self.groups = {}, {}
        for item in self.ITEMS:
            if item is None:
                self.addSeparator()
                continue
            key, text, values = item
            if values is None:
                action = self.addAction(text)
                action.setCheckable(True)
                action.toggled.connect(lambda val, key=key: self.changed.emit({key: bool(val)}))
                self.checks[key] = action
            else:
                group = QtWidgets.QActionGroup(self)
                group.menu = self.addMenu(text)
                group.title = text
                self.groups[key] = group
                for value in values:
                    self.add_choice(key, value)
        self.show_options(options)

    def add_choice(self, key, value):
        group = self.groups[key]
        action = group.menu.addAction(str(value))
        action.setCheckable(True)
        action.setData(value)
        group.addAction(action)
        action.triggered.connect(lambda _, key=key, value=value: self.changed.emit({key: value}))
        return action

    def show_options(self, options):
        """Set the marks, without telling anyone that they changed."""
        for key, action in self.checks.items():
            action.blockSignals(True)
            action.setChecked(bool(options[key]))
            action.blockSignals(False)
        for key, group in self.groups.items():
            action = next((act for act in group.actions() if act.data() == options[key]), None)
            if action is None:
                # a value that was set from a script or in the file of the options
                action = self.add_choice(key, options[key])
            action.setChecked(True)
            # the menu says what is chosen, so that it shows without opening it
            group.menu.setTitle(f"{group.title}: {options[key]}")


class CameraMenu(QtWidgets.QMenu):
    """The settings of the camera, as the menu of a button in the bar.

    It shows whatever the stimulus program says the camera has
    (holocore.camera_settings): a tick for a switch, a list for a
    choice, a box for a number with its range. A change is sent to the
    stimulus program, which answers with how the settings are then.
    """
    changed = QtCore.pyqtSignal(str, object)

    def __init__(self, parent=None):
        super().__init__("camera", parent)
        self.setToolTipsVisible(True)
        self.signature = None
        self.widgets = {}
        self.described = None
        self.note_action = None
        self.show_settings(None)

    def show_settings(self, described):
        """Show the settings as they were described. The menu is only
        made again if what the camera has is different, so that a box
        that is being typed in stays."""
        self.described = described
        settings = described['settings'] if described else []
        signature = tuple((item['name'], item['kind'], tuple(item.get('choices', ()))) for item in settings)
        if signature != self.signature or not settings:
            self.build(described)
        for item in settings:
            self.show_value(item)
        note = (described or {}).get('note', '')
        if self.note_action is not None:
            self.note_action.setText(note)
            self.note_action.setVisible(bool(note))

    def build(self, described):
        self.clear()
        self.widgets = {}
        settings = described['settings'] if described else []
        self.signature = tuple((item['name'], item['kind'], tuple(item.get('choices', ()))) for item in settings)
        if not settings:
            text = (described or {}).get('note') or "the stimulus program has not said what the camera has"
            self.addAction(f"no settings: {text}").setEnabled(False)
            self.note_action = None
            return
        if described.get('kind') == 'synthetic':
            self.addAction("the synthetic fly").setEnabled(False)
            self.addSeparator()
        for item in settings:
            name = item['name']
            if item['kind'] == 'tick':
                action = self.addAction(item['label'])
                action.setCheckable(True)
                action.toggled.connect(lambda val, name=name: self.changed.emit(name, bool(val)))
                self.widgets[name] = action
            elif item['kind'] == 'choice':
                group = QtWidgets.QActionGroup(self)
                group.menu = self.addMenu(item['label'])
                group.title = item['label']
                for value in item.get('choices', ()):
                    action = group.menu.addAction(str(value))
                    action.setCheckable(True)
                    action.setData(value)
                    group.addAction(action)
                    action.triggered.connect(lambda _, name=name, value=value: self.changed.emit(name, value))
                self.widgets[name] = group
            else:
                # a number: its name and a box, as one line of the menu
                line = QtWidgets.QWidget()
                layout = QtWidgets.QHBoxLayout(line)
                layout.setContentsMargins(32, 2, 10, 2)
                label = QtWidgets.QLabel(item['label'])
                box = QtWidgets.QDoubleSpinBox()
                box.setKeyboardTracking(False)      # not with every digit typed
                box.setDecimals(int(item.get('decimals', 2)))
                box.setSingleStep(float(item.get('step', 1.)))
                if item.get('unit'):
                    box.setSuffix(' ' + item['unit'])
                box.setMinimumWidth(130)
                box.valueChanged.connect(lambda val, name=name: self.changed.emit(name, float(val)))
                layout.addWidget(label, 1)
                layout.addWidget(box)
                action = QtWidgets.QWidgetAction(self)
                action.setDefaultWidget(line)
                self.addAction(action)
                box.label = label
                self.widgets[name] = box
        self.addSeparator()
        self.note_action = self.addAction("")
        self.note_action.setEnabled(False)
        self.note_action.setVisible(False)

    def show_value(self, item):
        """Set one line of the menu, without telling anyone that it changed."""
        widget = self.widgets.get(item['name'])
        if widget is None:
            return
        writable = bool(item.get('writable', True))
        if item['kind'] == 'tick':
            widget.blockSignals(True)
            widget.setChecked(bool(item['value']))
            widget.blockSignals(False)
            widget.setEnabled(writable)
        elif item['kind'] == 'choice':
            for action in widget.actions():
                action.setChecked(action.data() == item['value'])
            widget.menu.setTitle(f"{widget.title}: {item['value']}")
            widget.menu.setEnabled(writable)
        else:
            widget.blockSignals(True)
            widget.setRange(float(item['min']), float(item['max']))
            if not widget.hasFocus() or not writable:
                widget.setValue(float(item['value']))
            widget.blockSignals(False)
            widget.setEnabled(writable)
            widget.label.setEnabled(writable)
            tip = f"{item['min']:g} to {item['max']:g} {item.get('unit', '')}".strip()
            if item.get('restart'):
                tip += "\nchanging it stops the camera for a moment"
            if not writable:
                tip += "\ncannot be changed now: is its automatic mode on, or its switch off?"
            widget.setToolTip(tip)
            widget.label.setToolTip(tip)


class Timeline(QtWidgets.QWidget):
    """A recording from its first video frame at the left to its last
    at the right, with a block for each test and a line at the frame
    that is shown. Click or drag to go to a frame."""
    seek = QtCore.pyqtSignal(int)

    def __init__(self, recording):
        super().__init__()
        self.rec = recording
        self.index = 0
        self.setFixedHeight(26)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setToolTip("the recording, with a block for each test: click or drag to go there")

    def set_index(self, index):
        if index != self.index:
            self.index = index
            self.update()

    def place(self, index):
        """Where a frame is, in pixels from the left."""
        return index / max(self.rec.n_frames - 1, 1) * (self.width() - 1)

    def frame_at(self, x):
        index = round(x / max(self.width() - 1, 1) * (self.rec.n_frames - 1))
        return int(min(max(index, 0), self.rec.n_frames - 1))

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor(28, 28, 28))
        height = self.height()
        font = painter.font()
        font.setPointSize(7)
        painter.setFont(font)
        for row, span in enumerate(self.rec.spans):
            if span is None:
                continue
            left, right = self.place(span[0]), self.place(span[1])
            block = QtCore.QRectF(left, 3, max(right - left, 1), height - 6)
            painter.fillRect(block, QtGui.QColor(62, 84, 112) if row % 2 == 0 else QtGui.QColor(84, 106, 134))
            if block.width() > 14:
                painter.setPen(QtGui.QColor(215, 215, 215))
                painter.drawText(block, QtCore.Qt.AlignCenter, str(self.rec.number(row) or 'rest'))
        abort = self.rec.event_codes.get('ABORT', 16)
        for index in np.flatnonzero(self.rec.event & abort):
            painter.fillRect(QtCore.QRectF(self.place(index) - 1, 0, 3, height), QtGui.QColor(200, 70, 70))
        painter.fillRect(QtCore.QRectF(self.place(self.index) - 1, 0, 2, height), QtGui.QColor(255, 255, 255))

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            self.seek.emit(self.frame_at(event.x()))

    def mouseMoveEvent(self, event):
        if event.buttons() & QtCore.Qt.LeftButton:
            self.seek.emit(self.frame_at(event.x()))


class Transport(QtWidgets.QWidget):
    """The timeline of a recording, and under it play and pause, the
    speed, and where the playback is."""
    SPEEDS = (.1, .25, .5, 1., 2., 4.)

    def __init__(self, recording):
        super().__init__()
        self.setStyleSheet("background-color: black; color: white;")
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 2, 6, 2)
        layout.setSpacing(2)
        self.timeline = Timeline(recording)
        layout.addWidget(self.timeline)
        row = QtWidgets.QHBoxLayout()
        self.play = QtWidgets.QToolButton()
        self.play.setText("play")
        self.play.setToolTip("play or pause (space)")
        self.speed = QtWidgets.QComboBox()
        for speed in self.SPEEDS:
            self.speed.addItem(f"{speed:g}x", speed)
        self.speed.setCurrentIndex(self.SPEEDS.index(1.))
        self.speed.setToolTip("the speed of the playback ([ and ])")
        self.label = QtWidgets.QLabel("")
        for widget in (self.play, self.speed):
            # the keys go to the window, not to these
            widget.setFocusPolicy(QtCore.Qt.NoFocus)
            widget.setStyleSheet("background-color: #303030; color: white;")
            row.addWidget(widget)
        row.addWidget(self.label, 1)
        layout.addLayout(row)


class MainWindow(QtWidgets.QMainWindow):
    """The window. It starts the stimulus program and shows what it sends.

    Parameters
    ----------
    engine_args : list of str
        The options for run_magno.py.
    options_fn : str, default='holocube_gui.json'
        Where the display options are kept.
    engine : str, default=None
        The script to start, by default run_magno.py next to the folder
        of this module.
    """

    def __init__(self, engine_args, options_fn='holocube_gui.json', engine=None, play=None):
        super().__init__()
        self.setWindowTitle("holocube")
        self.engine_args = list(engine_args)
        # for the playback of a recording (see start_playback)
        self.rec = None
        self.reader = None
        self.temp = None
        self.transport = None
        self.engine_ready = False
        self.resize(1250, 900)
        self.options_fn = os.path.abspath(options_fn)
        self.options = dict(DEFAULTS)
        self.load_options()
        self.video = None
        self.conn = None
        self.hello = None
        self.state = {}
        self.experiments = []
        self.frames_shown = 0
        self.last_histogram = 0
        self.closing = False
        # the console, and above it the video once the stimulus program says hello
        self.console = QtWidgets.QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setMaximumBlockCount(5000)
        self.console.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.console.setStyleSheet("background-color: #101010; color: #d0d0d0;")
        self.placeholder = QtWidgets.QLabel("starting the stimulus program...")
        self.placeholder.setAlignment(QtCore.Qt.AlignCenter)
        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.splitter.addWidget(self.placeholder)
        self.splitter.addWidget(self.console)
        self.splitter.setStretchFactor(0, 5)
        self.splitter.setStretchFactor(1, 1)
        self.setCentralWidget(self.splitter)
        # what the fly sees of the stimulus (holocore.eyes), in a panel
        # at the side that can be dragged out of the window
        self.eye, self.eye_key, self.eye_forward = None, None, (0., 0., -1.)
        self.eye_view = EyeView()
        self.eye_words = QtWidgets.QLabel("")
        self.eye_words.setWordWrap(True)
        self.eye_words.setStyleSheet("color: rgb(200, 200, 200); background-color: black; padding: 3px;")
        panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.eye_view, 1)
        layout.addWidget(self.eye_words)
        self.eye_dock = QtWidgets.QDockWidget("what the fly sees", self)
        self.eye_dock.setObjectName("fly_eye")
        self.eye_dock.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable | QtWidgets.QDockWidget.DockWidgetFloatable)
        self.eye_dock.setWidget(panel)
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, self.eye_dock)
        self.eye_dock.setVisible(self.options['fly_eye'] != 'off')
        # the bar of small buttons
        self.bar = QtWidgets.QToolBar()
        self.bar.setMovable(False)
        self.bar.setToolButtonStyle(QtCore.Qt.ToolButtonTextOnly)
        font = self.bar.font()
        font.setPointSize(8)
        self.bar.setFont(font)
        self.addToolBar(self.bar)
        self.status = QtWidgets.QLabel("")
        self.statusBar().addPermanentWidget(self.status)
        # the display options: a button in the bar that opens a menu
        self.menu = OptionsMenu(self.options, self)
        self.menu.changed.connect(self.set_options)
        self.menu_button = QtWidgets.QToolButton()
        self.menu_button.setText("display")
        self.menu_button.setToolTip("what the window shows, and how")
        self.menu_button.setMenu(self.menu)
        self.menu_button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.menu_action = self.bar.addWidget(self.menu_button)
        # the settings of the camera: a second menu, filled in once the
        # stimulus program has said what the camera has
        self.camera_menu = CameraMenu(self)
        self.camera_menu.changed.connect(self.set_camera)
        self.camera_button = QtWidgets.QToolButton()
        self.camera_button.setText("camera")
        self.camera_button.setToolTip("exposure, frame rate, gain and gamma of the camera")
        self.camera_button.setMenu(self.camera_menu)
        self.camera_button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.camera_action = self.bar.addWidget(self.camera_button)
        # a recording that is played back has no camera to set
        self.camera_action.setVisible(play is None)
        self.bar.addSeparator()
        self.hist_label = QtWidgets.QLabel("")
        self.hist_label.setStyleSheet("color: rgb(200, 200, 200);")
        self.hist_label.setWordWrap(True)
        # listen for the stimulus program, then start it
        self.key = secrets.token_hex(16)
        self.listener = Listener(('127.0.0.1', 0), authkey=self.key.encode('ascii'))
        threading.Thread(target=self.accept, daemon=True).start()
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if engine is None:
            engine = os.path.join(root, 'run_magno.py')
        self.process = QtCore.QProcess(self)
        self.process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        env = QtCore.QProcessEnvironment.systemEnvironment()
        env.insert('HOLOCUBE_GUI_KEY', self.key)
        env.insert('PYTHONUNBUFFERED', '1')
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.finished.connect(self.engine_finished)
        address = f"127.0.0.1:{self.listener.address[1]}"
        if play is None:
            self.process.setProcessEnvironment(env)
            self.note(f"starting {os.path.basename(engine)} {' '.join(engine_args)}")
            self.process.start(sys.executable, ['-u', engine] + list(engine_args) + ['--gui', address])
        else:
            self.start_playback(play)
            if self.rec.provenance is None:
                self.note("this recording has no stored script, so its stimulus cannot be drawn "
                          "again. The video and the data play without it")
            else:
                # the stimulus is drawn by a program of its own, as in an experiment
                paths = [root] + [path for path in [env.value('PYTHONPATH', '')] if path]
                env.insert('PYTHONPATH', os.pathsep.join(paths))
                self.process.setProcessEnvironment(env)
                self.process.start(sys.executable, ['-u', '-m', 'holocore.playback', self.rec.fn]
                                   + list(engine_args) + ['--gui', address, '--temp', self.temp])
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(15)

    # ------------------------------------------------------ options
    def load_options(self):
        if os.path.exists(self.options_fn):
            try:
                with open(self.options_fn, 'r', encoding='utf-8') as file:
                    self.options.update(check_options(json.load(file)))
            except (OSError, ValueError) as err:
                print(f"[gui] could not read {self.options_fn}: {err}")

    def save_options(self):
        try:
            with open(self.options_fn, 'w', encoding='utf-8') as file:
                json.dump(self.options, file, indent=1)
        except OSError as err:
            self.note(f"could not save the display options: {err}")

    def set_options(self, options):
        """Change display options, from the menu or from an experiment."""
        options = check_options(options)
        if not options:
            return
        self.options.update(options)
        self.save_options()
        self.menu.show_options(self.options)
        self.eye_dock.setVisible(self.options['fly_eye'] != 'off')
        if self.video is not None:
            self.video.apply_options()
            self.hist_label.setText(self.video.hist_summary)

    def update_eye(self, strip):
        """Draw what the fly sees of the stimulus: the small pictures of
        the viewports, from where the fly is and turned to its heading."""
        kind, video = self.options['fly_eye'], self.video
        if kind == 'off' or video is None:
            return
        if strip is None or not video.viewports:
            self.eye_words.setText("no picture of the stimulus yet")
            return
        key = (kind, video.texture_size, len(video.viewports), id(video.viewports))
        if key != self.eye_key:
            self.eye_key = key
            self.eye = eyes.FlyEye([vp['matrix'] for vp in video.viewports], video.texture_size,
                                   side=EYE_SIDE, kind=kind)
        if len(strip) != len(self.eye.matrices) or strip.shape[1] != self.eye.size:
            return
        forward = video.facing()
        if forward is not None:
            self.eye_forward = forward
        self.eye_view.set_picture(self.eye.compose(strip, self.eye_forward))
        ends = "at the rim" if kind == 'fisheye' else "at the two ends"
        self.eye_words.setText(
            f"Straight ahead of the fly in the middle, straight back {ends}. Black: no eye looks there. "
            "Dark: no screen there. Red: both eyes see between these lines. Green, blue: where the right "
            "and the left eye stop. "
            + ("The outlines are from the axes of the ommatidia." if eyes.measured(self.eye.field) is not None
               else "The outlines are from a few angles (the simple shape).")
            + ("" if forward is not None else " No heading: as it last was."))

    def set_camera(self, name, value):
        """A setting of the camera was changed in the menu: ask the
        stimulus program for it. Its answer comes back to poll."""
        if self.state.get('experiment'):
            self.note("the camera settings stay as they are during an experiment")
            self.camera_menu.show_settings(self.camera_menu.described)
            return
        self.command('camera_setting', setting=name, value=value)

    # ------------------------------------------------------ the stimulus program
    def note(self, text):
        self.write(f"[gui] {text}")

    def write(self, text):
        """Add text to the console, and keep showing the newest line
        unless someone has scrolled back to read."""
        bar = self.console.verticalScrollBar()
        at_end = bar.value() >= bar.maximum() - 2
        self.console.appendPlainText(text)
        if at_end:
            bar.setValue(bar.maximum())

    def read_output(self):
        text = bytes(self.process.readAllStandardOutput()).decode('utf-8', errors='replace')
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        if text.endswith('\n'):
            text = text[:-1]
        if text:
            self.write(text)

    def engine_finished(self, code, status):
        self.read_output()
        if self.rec is not None:
            # the video and the data play without the stimulus
            self.conn, self.engine_ready, self.pending = None, False, None
            if not self.closing:
                self.note(f"the program that draws the stimulus has stopped (exit code {code}). "
                          "The video and the data still play")
            else:
                self.cleanup()
                QtWidgets.QApplication.quit()
            return
        self.note(f"the stimulus program has stopped (exit code {code})")
        self.status.setText("stopped")
        self.conn = None
        for action in self.bar.actions():
            if action is not self.menu_action:
                action.setEnabled(False)
        self.camera_button.setEnabled(False)
        if self.closing:
            QtWidgets.QApplication.quit()

    def accept(self):
        """Wait for the stimulus program to connect (in a thread)."""
        try:
            self.conn = self.listener.accept()
        except Exception as err:
            print(f"[gui] the stimulus program could not connect: {err!r}")

    def command(self, name, **more):
        if self.conn is None:
            return
        try:
            self.conn.send(dict(command=name, **more))
        except (OSError, EOFError, ValueError):
            self.conn = None

    def begin(self, index):
        if index < len(self.experiments):
            self.command('begin', experiment=index)

    # ------------------------------------------------------ messages
    def poll(self):
        """Take what the stimulus program has sent since the last time.
        Of the frames only the newest is shown, and no tracking data are
        left out."""
        if self.rec is not None:
            self.poll_playback()
            return
        conn = self.conn
        if conn is None:
            return
        newest, data, reset = None, {}, False
        try:
            while conn.poll():
                message = conn.recv()
                if 'hello' in message:
                    self.setup(message['hello'])
                if 'options' in message:
                    self.set_options(message['options'])
                if 'camera_settings' in message:
                    self.camera_menu.show_settings(message['camera_settings'])
                if 'reset' in message:
                    reset, data = True, {}
                if 'frame' in message:
                    newest = message
                    for key, vals in message['data'].items():
                        data.setdefault(key, []).extend(vals)
        except (OSError, EOFError, ValueError):
            self.conn = None
            return
        if self.video is None:
            return
        if reset:
            self.video.reset_plots()
        if newest is None:
            return
        self.state = newest['state']
        self.show_state()
        video = self.video
        data.setdefault('com_shift', [])
        video.update_data(**data)
        video.trim_data()
        video.update_frame(newest['frame'], newest['strip'])
        video.update_plots()
        self.update_eye(newest['strip'])
        self.frames_shown += 1
        now = time.time()
        if self.options['histogram'] and now - self.last_histogram > .1:
            self.last_histogram = now
            video.update_histogram()
            self.hist_label.setText(video.hist_summary)

    def setup(self, hello):
        """Make the video display, now that its size is known."""
        self.hello = hello
        self.experiments = list(hello['experiments'])
        self.camera_menu.show_settings(hello.get('camera_settings'))
        size = hello['height']
        self.video = TrackingView(self.options, img_height=size, img_width=size,
                                  config_fn=hello['config_fn'],
                                  wingbeat_analysis=hello['wing_analysis'])
        self.video.set_viewports(hello['viewports'], hello['texture_size'])
        self.video.menu_layout.addWidget(self.hist_label)
        top = self.video
        if self.rec is not None:
            # the timeline goes under the video
            top = QtWidgets.QWidget()
            top.setStyleSheet("background-color: black;")
            layout = QtWidgets.QVBoxLayout(top)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)
            layout.addWidget(self.video, 1)
            layout.addWidget(self.transport)
        self.splitter.replaceWidget(0, top)
        self.placeholder.deleteLater()
        top.show()
        self.video.show()
        self.splitter.setSizes([700, 160])
        bar = self.console.verticalScrollBar()
        QtCore.QTimer.singleShot(0, lambda: bar.setValue(bar.maximum()))
        if self.rec is not None:
            self.bar.addAction("play / pause", self.toggle_play).setToolTip("play or pause (space)")
            self.bar.addAction("open", self.open_other).setToolTip("open another recording")
            self.bar.addAction("quit", self.close).setToolTip("quit (escape)")
            return
        for num, name in enumerate(self.experiments):
            text = f"{num + 1} {os.path.basename(name)}" if num < 9 else os.path.basename(name)
            action = self.bar.addAction(text, lambda num=num: self.begin(num))
            action.setToolTip(f"start {name}" + (f" (key {num + 1})" if num < 9 else ""))
        self.bar.addSeparator()
        self.bar.addAction("build", self.open_builder).setToolTip(
            "put an experiment together in a window of its own. One that is saved there has a button here "
            "the next time this window starts")
        self.bar.addAction("abort", lambda: self.command('abort')).setToolTip("abort the experiment (backspace)")
        self.bar.addAction("quit", self.close).setToolTip("quit (escape)")
        self.note(f"connected: {hello['source']} at {hello['framerate']:.0f} frames a second, "
                  f"{len(hello['viewports'])} viewports, {len(self.experiments)} experiments")

    def show_state(self):
        state = self.state
        if state.get('experiment'):
            text = f"{state['experiment']}: test {min(state['test'] + 1, state['num_tests'])} of {state['num_tests']}"
            if state.get('kind') == 'rest':
                text += " (rest)"
        else:
            text = "idle"
        if state.get('storing'):
            text += "   ● recording"
        self.status.setText(text)

    # ------------------------------------------------------ playing a recording
    def start_playback(self, fn):
        """Open a recording and show its first frame."""
        self.rec = rec = playback.Recording(fn)
        self.setWindowTitle(f"holocube - {os.path.basename(rec.fn)}")
        self.note(f"playing {rec.fn}")
        # the video display gets the tracking settings of the recording, in
        # a file of its own so that changing them here changes nothing else
        self.temp = tempfile.mkdtemp(prefix='holocube_gui_')
        atexit.register(self.cleanup)
        config_fn = os.path.join(self.temp, 'video_player.config')
        with open(config_fn, 'w') as file:
            rec.tracking_config().write(file)
        try:
            self.reader = playback.VideoReader(rec.video_fn)
        except Exception as err:
            self.note(f"cannot read the video, so only the data are shown: {err}")
        size = int(rec.attrs.get('height', self.reader.height if self.reader else 540))
        self.blank = np.zeros((size, size), dtype='uint8')
        self.shown, self.target, self.pending = -1, 0, None
        self.playing, self.play_time, self.last_tick = False, 0., time.perf_counter()
        self.seal_text, self.seal_result = "seal: checking...", None
        self.transport = Transport(rec)
        self.transport.timeline.seek.connect(self.seek)
        self.transport.play.clicked.connect(self.toggle_play)
        self.transport.speed.currentIndexChanged.connect(lambda _: self.show_position())
        self.setup({'height': size, 'config_fn': config_fn, 'wing_analysis': rec.wings is not None,
                    'viewports': [], 'texture_size': 192, 'experiments': []})
        keys = QtCore.Qt
        for key, func in ((keys.Key_Space, self.toggle_play),
                          (keys.Key_Right, lambda: self.step(1)), (keys.Key_Left, lambda: self.step(-1)),
                          (keys.SHIFT + keys.Key_Right, lambda: self.step(10)),
                          (keys.SHIFT + keys.Key_Left, lambda: self.step(-10)),
                          (keys.Key_Up, lambda: self.step_test(1)), (keys.Key_Down, lambda: self.step_test(-1)),
                          (keys.Key_Home, lambda: self.seek(0)), (keys.Key_End, lambda: self.seek(rec.n_frames - 1)),
                          (keys.Key_BracketRight, lambda: self.change_speed(1)),
                          (keys.Key_BracketLeft, lambda: self.change_speed(-1))):
            QtWidgets.QShortcut(QtGui.QKeySequence(key), self, func)
        tests = f"{rec.count} test{'s' * (rec.count != 1)}" + (", aborted" if rec.aborted else "")
        self.note(f"{rec.n_frames} video frames over {rec.seconds(rec.n_frames - 1):.1f} s, {tests}")
        threading.Thread(target=self.check_seal, daemon=True).start()

    def check_seal(self):
        """Check the data and the video against their seal (in a thread,
        because hashing a long video takes a while)."""
        try:
            from holocore import provenance
            checks = provenance.verify(self.rec.fn)
            failed = [f"{name} ({detail})" if detail else name for name, ok, detail in checks if ok is False]
            unsure = [name for name, ok, detail in checks if ok is None]
            if [name for name, ok, detail in checks if ok is False] == ['a seal for this file']:
                self.seal_result = ("seal: none", "there is no seal next to this file, so nothing shows "
                                    "that it is as it was recorded")
            elif failed:
                self.seal_result = ("seal: NOT VERIFIED", "the seal does NOT verify: " + "; ".join(failed))
            elif unsure:
                self.seal_result = ("seal: not complete", "the seal could not be checked fully: " + "; ".join(unsure))
            else:
                self.seal_result = ("seal: verified", f"the data and the video are as they were sealed ({len(checks)} checks)")
        except Exception as err:
            self.seal_result = ("seal: none", f"no seal could be checked: {err}")

    def seek(self, index):
        """Go to a video frame."""
        self.target = int(min(max(index, 0), self.rec.n_frames - 1))
        self.play_time = self.rec.seconds(self.target)

    def step(self, frames):
        self.set_playing(False)
        self.seek(self.target + frames)

    def step_test(self, direction):
        """Go to the start of the next test, or of the one before."""
        starts = [span[0] for span in self.rec.spans if span is not None]
        if direction > 0:
            later = [start for start in starts if start > self.target]
            self.seek(later[0] if later else self.rec.n_frames - 1)
        else:
            earlier = [start for start in starts if start < self.target]
            self.seek(earlier[-1] if earlier else 0)

    def change_speed(self, direction):
        box = self.transport.speed
        box.setCurrentIndex(min(max(box.currentIndex() + direction, 0), box.count() - 1))

    def toggle_play(self):
        self.set_playing(not self.playing)

    def set_playing(self, playing):
        if playing and self.target >= self.rec.n_frames - 1:
            self.seek(0)   # play again from the start
        self.playing = bool(playing)
        self.transport.play.setText("pause" if self.playing else "play")

    def open_builder(self):
        """Open the window that builds experiments (holocore.builder),
        as a program of its own, with the options of this one."""
        launcher = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'run_gui.py')
        QtCore.QProcess.startDetached(sys.executable, [launcher, '--build'] + builder_options(self.engine_args),
                                      os.getcwd())

    def open_other(self):
        """Play another recording, in a window of its own."""
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open a recording", os.path.dirname(self.rec.fn), "recordings (*.h5)")
        if fn:
            launcher = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'run_gui.py')
            QtCore.QProcess.startDetached(sys.executable, [launcher, '--play', fn])
            self.close()

    def poll_playback(self):
        """One tick of the playback: take what the stimulus program
        sent, move on in time, and ask for or show the next frame."""
        rec = self.rec
        if self.seal_result is not None:
            (self.seal_text, text), self.seal_result = self.seal_result, None
            self.note(text)
            self.status.setText(self.seal_text)
        conn = self.conn
        if conn is not None:
            try:
                while conn.poll():
                    message = conn.recv()
                    if 'hello' in message:
                        hello = message['hello']
                        self.video.set_viewports(hello['viewports'], hello['texture_size'])
                        self.engine_ready = True
                        self.shown = -1   # show this frame again, now with the stimulus
                    elif message.get('index') == self.pending and self.pending is not None:
                        self.pending = None
                        self.show_frame(message['index'], message.get('strip'))
            except (OSError, EOFError, ValueError):
                self.conn, self.engine_ready, self.pending = None, False, None
        now = time.perf_counter()
        if self.playing:
            self.play_time += (now - self.last_tick) * float(self.transport.speed.currentData())
            end = rec.seconds(rec.n_frames - 1)
            if self.play_time >= end:
                self.play_time = end
                self.set_playing(False)
            self.target = rec.frame_at(self.play_time)
        self.last_tick = now
        if self.target != self.shown and self.pending is None:
            if self.engine_ready and self.conn is not None:
                # the video frame is shown when its stimulus comes back, so
                # that the two always belong together
                row, sample = rec.position(self.target)
                self.pending = self.target
                self.command('seek', index=self.target, row=row, sample=sample)
            else:
                self.show_frame(self.target, None)

    def show_frame(self, index, strip):
        """Show a video frame with its tracking data and, if there is
        one, the picture of the stimulus that belongs to it."""
        rec, video = self.rec, self.video
        frame = self.reader.read(index) if self.reader is not None else None
        # where the fly is: the subjective view and the wing hinges go by it
        com_shift = np.zeros(2)
        if frame is not None and 'thresh' in rec.attrs:
            com_shift = playback.center_of_mass(frame, float(rec.attrs['thresh']), bool(rec.attrs.get('invert', True)))
        frame = self.blank if frame is None else playback.display_frame(frame)
        row, sample = rec.position(index)
        if row >= 0:
            # the display counts angles the other way round from the camera
            heads = [np.pi - arr[row, :sample + 1] for arr in (rec.heading, rec.heading_smooth)]
            for arr in heads:
                # a heading that could not be measured stays where the last one was
                for ind in np.flatnonzero(np.isnan(arr)):
                    arr[ind] = arr[ind - 1] if ind > 0 else np.nan
            video.data['heading'], video.data['heading_smooth'] = heads
            video.heading, video.heading_smooth = float(heads[0][-1]), float(heads[1][-1])
            elapsed = rec.time[index] - rec.time[rec.spans[row][0]]
        else:
            video.data['heading'], video.data['heading_smooth'] = np.zeros(0), np.zeros(0)
            video.heading, video.heading_smooth = np.nan, np.nan
            elapsed = 0.
        if rec.wings is not None:
            # the strokes up to this frame, for the plots and the wing lines
            for key, arr in zip(('wing_left', 'wing_right'), rec.wings):
                video.data[key] = arr[row, :sample + 1] if row >= 0 else np.zeros(0)
        video.data['com_shift'] = []
        video.com_shift = com_shift
        video.start_time, video.current_time = 0., max(float(elapsed), 1e-6)
        video.update_frame(frame, strip)
        video.update_plots()
        self.update_eye(strip)
        video.update_histogram()
        self.hist_label.setText(video.hist_summary)
        self.shown = index
        self.frames_shown += 1
        self.show_position()

    def show_position(self):
        """Say where the playback is, under the timeline."""
        rec, index = self.rec, max(self.shown, 0)
        row, _ = rec.position(index)
        if row >= 0:
            where = f"test {rec.number(row)} of {rec.count}   {rec.describe(row)}"
        else:
            where = "between tests"
        self.transport.timeline.set_index(index)
        self.transport.label.setText(
            f"  {rec.seconds(index):7.2f} s of {rec.seconds(rec.n_frames - 1):.2f} s   "
            f"frame {index + 1} of {rec.n_frames}   {where}")

    def cleanup(self):
        """Stop reading the video and remove the temporary folder (also
        done when the program ends some other way than by its window)."""
        if self.reader is not None:
            self.reader.close()
            self.reader = None
        if self.temp is not None:
            shutil.rmtree(self.temp, ignore_errors=True)
            self.temp = None

    # ------------------------------------------------------ keys and closing
    def keyPressEvent(self, event):
        key = event.key()
        if self.rec is not None:
            # the keys of the playback are shortcuts (see start_playback)
            if key == QtCore.Qt.Key_Escape:
                self.close()
            else:
                super().keyPressEvent(event)
            return
        if QtCore.Qt.Key_1 <= key <= QtCore.Qt.Key_9 and not event.modifiers():
            self.begin(key - QtCore.Qt.Key_1)
        elif key == QtCore.Qt.Key_Backspace:
            self.command('abort')
        elif key == QtCore.Qt.Key_Escape:
            self.close()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        """Stop the stimulus program first, so that it closes its files."""
        if self.process.state() == QtCore.QProcess.NotRunning:
            self.cleanup()
            event.accept()
            return
        if not self.closing:
            self.closing = True
            self.note("stopping the stimulus program...")
            if self.conn is not None:
                self.command('quit')
                # if it has not gone after a while, stop it the hard way
                QtCore.QTimer.singleShot(15000, self.kill_engine)
            else:
                self.kill_engine()
        event.ignore()

    def kill_engine(self):
        if self.process.state() != QtCore.QProcess.NotRunning:
            self.note("the stimulus program did not stop, so it is being killed")
            self.process.kill()


def builder_options(argv):
    """The options that the builder window takes over from this one:
    the folder of the experiments, and the viewports to try them in."""
    out = []
    for key in ('--experiments', '--viewport'):
        if key in argv[:-1]:
            out += [key, argv[argv.index(key) + 1]]
    return out


def main(argv=None):
    """Open the window. Every option is passed on to run_magno.py."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--build' in argv:
        # the window that builds experiments. A description to open may follow
        from holocore import builder
        place = argv.index('--build')
        given = [argv[place + 1]] if place + 1 < len(argv) and not argv[place + 1].startswith('-') else []
        del argv[place:place + 1 + len(given)]
        return builder.main(given + argv)
    if '-h' in argv or '--help' in argv:
        print(__doc__)
        print("Every other option goes to run_magno.py:  python run_magno.py --help")
        print("With --build, the options are a description (a json file) and --experiments:  "
              "python -m holocore.builder --help")
        print("With --play, the options are --viewport and --experiments:  "
              "python -m holocore.playback --help")
        print("A data file of a run on a phone (..._web.h5) plays in the browser, as with:  "
              "python run_web.py --play FILE")
        return 0
    play = None
    if '--play' in argv:
        # the file comes after --play. Without one, ask for it
        place = argv.index('--play')
        play = argv[place + 1] if place + 1 < len(argv) and not argv[place + 1].startswith('-') else ''
        del argv[place:place + (2 if play else 1)]
    app = pg.mkQApp()
    if play == '':
        play, _ = QtWidgets.QFileDialog.getOpenFileName(None, "Open a recording", 'data', "recordings (*.h5)")
        if not play:
            return 0
    if play is not None:
        if not os.path.isfile(play):
            print(f"cannot play {play}: there is no such file")
            return 2
        # the data file of a run on a page has no video of this window: it
        # plays in the browser, on the page that drew it
        from holocore import web
        if web.of_a_page(play):
            return web.play(play)
        try:
            playback.Recording(play)
        except (OSError, ValueError, KeyError) as err:
            print(f"cannot play {play}: {err}")
            return 2
    window = MainWindow(argv, play=play)
    window.show()
    return app.exec_()


if __name__ == '__main__':
    sys.exit(main())
