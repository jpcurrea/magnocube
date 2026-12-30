"""Live display of the fly video and its heading

Ported from magnocube (https://github.com/jpcurrea/magnocube). The
Camera in holocore.camera starts this as a separate process with
display_start, and sends it frames and headings through a pipe. The
sliders and boxes here save the tracking settings to the config file
that the camera reads (video_player.config).

Needs PyQt5 and pyqtgraph, and matplotlib only for the wing markers
(wingbeat analysis).
"""
from functools import partial
import configparser
import numpy as np
cupy_loaded = False
try:
    import cupy as cp
    cupy_loaded = True
except Exception:
    cp = np
import os
import pickle
import pyqtgraph as pg
from PyQt5 import QtWidgets, QtCore, QtGui
import sys
import threading
import struct
import time
import json

blue, green, yellow, orange, red, purple = [
    (0.30, 0.45, 0.69), (0.33, 0.66, 0.41), (0.83, 0.74, 0.37),
    (0.78, 0.50, 0.16), (0.77, 0.31, 0.32), (0.44, 0.22, 0.78)]

class Slider(QtWidgets.QWidget):
    def __init__(self, minimum, maximum, parent=None, var_lbl="slider"):
        super(Slider, self).__init__(parent=parent)
        self.var_lbl = var_lbl
        self.verticalLayout = QtWidgets.QVBoxLayout(self)
        self.label = QtWidgets.QLabel(self)
        self.label.setAlignment(QtCore.Qt.AlignCenter)
        self.verticalLayout.addWidget(self.label)
        self.horizontalLayout = QtWidgets.QHBoxLayout()
        spacerItem = QtWidgets.QSpacerItem(
            0, 20, QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Minimum)
        self.horizontalLayout.addItem(spacerItem)
        self.slider = QtWidgets.QSlider(self)
        self.slider.setOrientation(QtCore.Qt.Vertical)
        self.horizontalLayout.addWidget(self.slider)
        spacerItem1 = QtWidgets.QSpacerItem(
            0, 20, QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Minimum)
        self.horizontalLayout.addItem(spacerItem1)
        self.verticalLayout.addLayout(self.horizontalLayout)
        self.resize(self.sizeHint())
        self.minimum = minimum
        self.maximum = maximum
        self.slider.valueChanged.connect(self.setLabelValue)
        self.x = None
        self.setLabelValue(abs_value=self.minimum)

    def setLabelValue(self, value=None, abs_value=None):
        if abs_value is not None:
            self.x = int(round(abs_value))
            # calculate the relative position for the slider
            pos = ((self.slider.maximum() - self.slider.minimum())
                   * (abs_value - self.minimum)
                   / (self.maximum - self.minimum))
            self.slider.setValue(int(round(pos)))
        else:
            self.x = self.minimum + (
                    (float(value) / (self.slider.maximum() - self.slider.minimum()))
                    * (self.maximum - self.minimum))
            self.x = int(round(self.x))
        self.label.setText(f"{self.var_lbl}\n{self.x:d}", )


class Marker():
    def __init__(self, name, coord, color, menu_layout, window, gui, size=10):
        """A 2D marker that is moved with the mouse, and its row in the menu.

        The marker is drawn in the subjective view, in the frame of the
        fly: from its center of mass, with the head up. Drag it to move
        it, or type its coordinates in the two boxes. Either way the
        new place is saved to the config file, where the camera reads
        the wing hinges.

        Parameters
        ----------
        name : str
            The name of the marker.
        coord : tuple
            The x, y coordinates of the marker.
        color : tuple
            The RGBA color of the marker.
        menu_layout : QtWidgets layout
            The layout to add the marker to.
        window : pyqtgraph window
            The window to add the marker to.
        gui : VideoGUI
            The parent GUI.
        """
        # store attributes
        self.size = size
        name = name.replace("_", " ")
        self.name, self.color = name, color
        self.coord = np.array(coord, dtype=float)
        self.menu, self.window = menu_layout, window
        self.gui = gui
        self.line_pen = None
        # make a horizontal sublayout
        self.layout = QtWidgets.QHBoxLayout()
        # plot the marker: a dot with a pale edge, to stand out from the
        # video, that keeps its size on the screen and follows the mouse
        rgb = [int(round(255 * val)) for val in color[:3]]
        self.standby_pen = pg.mkPen(255, 255, 255, 200, width=1.5)
        self.active_pen = pg.mkPen(255, 255, 255, 255, width=3)
        brush = pg.mkBrush(rgb[0], rgb[1], rgb[2], 255)
        self.marker = pg.TargetItem(
            pos=(self.coord[0], self.coord[1]), size=size + 4, symbol='o',
            pen=self.standby_pen, hoverPen=self.active_pen,
            brush=brush, hoverBrush=brush, movable=True)
        self.marker.setZValue(20)
        self.marker.setToolTip(f"{self.name}: drag to move")
        self.marker.sigPositionChanged.connect(self.dragged)
        self.marker.sigPositionChangeFinished.connect(self.dropped)
        self.window.addItem(self.marker, ignoreBounds=True)
        # add the button to the menu, with the color of the marker
        self.selected = False
        self.button = QtWidgets.QRadioButton(self.name)
        self.button.toggled.connect(self.toggle)
        swatch = QtGui.QPixmap(12, 12)
        swatch.fill(QtGui.QColor(rgb[0], rgb[1], rgb[2]))
        self.button.setIcon(QtGui.QIcon(swatch))
        self.button.setStyleSheet(f"color: white")
        # add the button to the layout
        self.button.setToolTip(f"{self.name}: x towards the left wing of the fly and y towards its head, "
                               "from its center of mass, in pixels of the video")
        self.layout.addWidget(self.button, 3)
        # add a QDoubleSpinBox for the x and y coordinates
        # x coord
        self.x_box = QtWidgets.QDoubleSpinBox()
        self.x_box.setMinimum(-2000)
        self.x_box.setMaximum(2000)
        self.x_box.setValue(self.coord[0])
        self.x_box.setStyleSheet("color: white; background-color: black")
        self.x_box.setDecimals(1)
        self.x_box.setMaximumWidth(64)
        self.x_box.valueChanged.connect(self.update_coord)
        # y coord
        self.y_box = QtWidgets.QDoubleSpinBox()
        self.y_box.setMinimum(-2000)
        self.y_box.setMaximum(2000)
        self.y_box.setValue(self.coord[1])
        self.y_box.setStyleSheet("color: white; background-color: black")
        self.y_box.setDecimals(1)
        self.y_box.setMaximumWidth(64)
        self.y_box.valueChanged.connect(self.update_coord)
        # add the spin boxes to the layout
        self.layout.addWidget(self.x_box, 1)
        self.layout.addWidget(self.y_box, 1)
        # add the layout to the menu
        self.menu.addLayout(self.layout, 1)

    def set_coord(self, x, y, marker=True, boxes=True):
        """Put the marker somewhere, without the signals that this would
        send (which would call this again)."""
        self.coord[:] = x, y
        if marker:
            blocked = self.marker.blockSignals(True)
            self.marker.setPos(float(x), float(y))
            self.marker.blockSignals(blocked)
        if boxes:
            for box, val in ((self.x_box, x), (self.y_box, y)):
                blocked = box.blockSignals(True)
                box.setValue(float(val))
                box.blockSignals(blocked)

    def update_coord(self):
        """New numbers were typed in the boxes."""
        self.set_coord(self.x_box.value(), self.y_box.value(), boxes=False)
        # update the GUI
        self.gui.update_wing_lines()
        self.gui.save_vars()

    def dragged(self):
        """The marker is being moved with the mouse: the lines follow it."""
        pos = self.marker.pos()
        self.set_coord(pos.x(), pos.y(), marker=False)
        if not self.button.isChecked():
            self.button.setChecked(True)
        self.gui.update_wing_lines()

    def dropped(self):
        """The mouse let go of the marker: keep the place, to a whole pixel."""
        pos = self.marker.pos()
        self.set_coord(round(pos.x()), round(pos.y()))
        self.gui.update_wing_lines()
        self.gui.save_vars()

    def toggle(self):
        # if checked, use the large marker
        if self.button.isChecked():
            self.selected = True
            self.marker.setPen(self.active_pen)
        # otherwise, use the small marker
        else:
            self.selected = False
            self.marker.setPen(self.standby_pen)

# a custom ImageItem class to allow for marker selection
class MarkedImageItem(pg.ImageItem):
    def __init__(self, gui, **image_item_kwargs):
        self.gui = gui
        super().__init__(**image_item_kwargs)

    def mouseClickEvent(self, event):
        coord = np.array(event.pos())
        # center the coords using the center of mass
        dy, dx = -self.gui.img_height/2 - self.gui.border_pad, -self.gui.img_width/2 - self.gui.border_pad
        coord += np.array([dx, dy])
        print(coord)
        # go through all of the markers and update the coordinates of the active one
        for lbl, marker in self.gui.markers.items():
            if marker.selected:
                self.gui.marker_coords[lbl] = coord
                self.gui.save_vars()
                marker.update_coord(coord)



class VideoGUI(QtWidgets.QMainWindow):
    def __init__(self, img_height=600, img_width=500, display_rate=30,
                 inner_radius=100., outer_radius=150., thresh=100,
                 thresholding=True, config_fn="video_player.config", border_pad=0,
                 wingbeat_analysis=False):
        """A GUI for displaying the live video feed and heading data.


        Parameters
        ----------
        img_height, img_width : int
            The height or width of the incoming video feed.
        display_rate : int
            The rate at which to display the video feed.
        inner_radius, outer_radius : float
            The inner and outer radius intersecting with the head and abdomen
            of the fly, respectively.
        thresh : int
            The threshold for the ring detectors.
        thresholding : bool
            Whether to threshold the incoming video feed.
        config_fn : str
            The path to the config file.
        border_pad : int
            The number of pixels to pad the image with.
        wingbeat_analysis : bool
            Whether to perform wingbeat analysis.
        heading_pad : float
            The maximum and minimum relative heading value.
        """
        self.wingbeat_analysis = wingbeat_analysis
        self.display_rate = display_rate
        self.config_fn = config_fn
        self.experiment_parameters = {}
        self.data = {}
        self.markers = {}
        self.wing_edges = {}
        self.wing_edges_objective = {}
        self.hinge_dots = None
        self.wing_amps = {}
        # the strokes are angles about the center of the wing ring, unless
        # the config file says that they are about the wing hinge markers
        self.wing_about_hinges = False
        # the plot of left less right shows this many degrees either side
        # of 0 (wing_diff_pad in the config file; 0 to fit what is there)
        self.wing_diff_pad = 20.
        self.start_time = time.time()
        self.current_time = time.time()
        params = ['heading', 'heading_smooth', 'com_shift']
        for param in params:
            self.__setattr__(param, None)
            self.data[param] = []
        # grab parameters
        self.img_height, self.img_width = img_height, img_width
        self.border_pad = border_pad
        self.thresh = thresh
        self.thresholding = thresholding
        self.inner_radius, self.outer_radius = inner_radius, outer_radius
        self.tracking_active = False
        self.import_config()
        self.config_update_time = time.time()
        super().__init__()
        # set the title
        self.setWindowTitle("Live Feed")
        # set the geometry
        # self.setGeometry(100, 100, img_width, img_height)
        # setup the components
        self.setup()
        # disable the autoRange for the heading plot
        self.heading_plot.enableAutoRange(False)
        # show all the widgets
        self.show()
        # update the plots
        self.update_plots()

    def import_config(self):
        """Import important parameters from the config file."""
        # read/make config file
        if os.path.exists(self.config_fn):
            # load using config parser
            config = configparser.ConfigParser()
            config.read(self.config_fn)
            # self.genotype_list = config.getList('experiment_parameters','genotype')
            # check if parameters stored
            keys = ['inner_r', 'outer_r', 'wing_r', 'thresh', 'invert', 'rotate270', 'flipped', 'kalman_jerk_std', 'kalman_noise', 'camera_fps', 'time_scale', 'heading_pad', 'wing_about_hinges', 'wing_diff_pad']
            vars = ['inner_radius', 'outer_radius', 'wing_radius', 'thresh', 'invert', 'rotate270', 'flipped', 'kalman_jerk_std', 'kalman_noise', 'framerate', 'time_scale', 'heading_pad', 'wing_about_hinges', 'wing_diff_pad']
            dtypes = [float, float, float, float, bool, bool, bool, float, float, float, float, float, bool, float]
            for key, var, dtype in zip(keys, vars, dtypes):
                if key in config['video_parameters'].keys():
                    if dtype == bool:
                        val = config['video_parameters'][key] == 'True'
                    else:
                        val = dtype(config['video_parameters'][key])
                    setattr(self, var, val)
            # and grab the stored marker parameters
            self.marker_coords = {}
            for key, val in config['fly_markers'].items():
                vals = val.split(",")
                vals = [float(val) for val in vals]
                self.marker_coords[key] = np.array(vals)
        self.display_interval = 1000. / self.display_rate
        # optionally rotate the image
        # if self.rotate270:
        #     h, w = self.img_width, self.img_height
        #     self.img_width = h
        #     self.img_height = w
        # the config is read again every few seconds while the display runs,
        # so only give the heading a value if it has none yet. Setting it to
        # 0 each time made the display jump to 0 for one frame
        if getattr(self, 'heading', None) is None:
            self.heading = 0

    def setup(self, linewidth=10):
        # create an empty widget
        self.widget = QtWidgets.QWidget()
        # labels
        # configure
        pg.setConfigOptions(antialias=True)
        # create a graphics layout widget
        self.window = pg.GraphicsLayoutWidget()
        # add a view box
        self.view_objective = self.window.addViewBox(row=0, col=0)
        self.view_relative = self.window.addViewBox(row=0, col=1)
        # self.view_relative = MarkedViewBox(gui=self, row=0, col=1)
        # self.window.addItem(self.view_relative, row=0, col=1, rowspan=1, colspan=1)
        # make the raw heading data a low opacity gray line
        self.heading_plot = self.window.addPlot(row=1, col=0, colspan=2)
        self.heading_plot_raw = self.heading_plot.plot(x=[], y=[], pen=pg.mkPen(.2))
        # and add a full opacity line for the Kalman Filter output
        self.heading_plot_smooth = self.heading_plot.plot(x=[], y=[])
        # self.heading_plot.setOpacity(.25)
        self.heading_plot.setMaximumHeight(200)
        # add ylabel to the left of the left axis saying "unwrapped heading (deg)"
        self.heading_plot.setLabel('left', 'unwrapped heading (°)')
        # todo: make the x-label a button to open a dialog for setting the time scale
        # add a button to set the time scale
        # self.scale_button = QtWidgets.QPushButton("Set Plot Scales")
        # self.scale_button.clicked.connect(self.set_scale)
        # self.heading_plot.layout.addItem(self.scale_button, 3, 0)
        # # add another y-axis on the right for the centered coordinates
        self.heading_relative_axis = pg.AxisItem('right')
        self.heading_plot.layout.addItem(self.heading_relative_axis, 2, 3)
        # self.heading_plot.getAxis('right').linkToView(self.view_relative)
        # set the range of the right axis
        self.heading_relative_axis.setRange(-1.2*self.heading_pad, 1.2*self.heading_pad)
        # add right label
        self.heading_relative_axis.setLabel('centered heading')
        # add a tick for every 45 degrees within the range
        self.heading_relative_axis.setTicks([[(i, str(i)) for i in range(-int(self.heading_pad), int(self.heading_pad)+1, 45)]])
        # self.heading_plot.showAxis('right')
        # place label to the right of the right axis
        # right axis should always go between -self.heading_pad and self.heading_pad
        self.heading_plot.getAxis('right').setRange(-self.heading_pad, self.heading_pad)
        self.heading_plot.getAxis('left').setRange(-self.heading_pad, self.heading_pad)
        # add a label for the shared x- or time axis
        self.heading_plot.setLabel('bottom', 'time (s)')
        # # WBA plots
        # self.wba_plot = self.window.addPlot(row=2, col=0, colspan=2, title='WBA')
        # self.wba_plot_left = self.wba_plot.plot(x=[], y=[], pen=pg.mkPen(255 * blue[0], 255 * blue[1], 255 * blue[2], 150, width=1))
        # # and add a full opacity line for the Kalman Filter output
        # self.wba_plot_right = self.wba_plot.plot(x=[], y=[], pen=pg.mkPen(255 * red[0], 255 * red[1], 255 * red[2], 150, width=1))
        # self.wba_plot.setMaximumHeight(200)
        # WBA plots - L-R and L+R
        if self.wingbeat_analysis:
            # one plot for both. Left less right is the blue line, with its
            # numbers on a blue axis. Left plus right is the red line, with
            # its numbers on a red axis across from the blue one
            self.wing_colors = tuple(tuple(int(255 * val) for val in color[:3]) for color in (blue, red))
            self.wba_plot = self.window.addPlot(row=2, col=0, colspan=2)
            self.wba_lmr = self.wba_plot.plot(x=[], y=[], pen=pg.mkPen(*self.wing_colors[0], 220, width=1))
            self.wba_lpr = self.wba_plot.plot(x=[], y=[], pen=pg.mkPen(*self.wing_colors[1], 220, width=1))
            self.wba_plot.setMaximumHeight(140)
            hori_line_pen = pg.mkPen(0.5, width=1, style=QtCore.Qt.DashLine)
            hori_line = pg.InfiniteLine((0, 0), angle=0, pen=hori_line_pen)
            self.wba_plot.addItem(hori_line)
            self.wba_zero_line = hori_line
            # the names that these had as two plots
            self.wba_plot_lmr = self.wba_plot_lpr = self.wba_plot
            # what each line shows now, in degrees: (lowest, highest)
            self.wing_diff_range, self.wing_sum_range = (-20., 20.), (200., 320.)
            self.wing_axes = None
            self.wing_ticks = None
            self.set_wing_axes(False)
        # reset the headings data by default
        # add the image item to the viewbox
        if self.rotate270:
            self.image_objective = pg.ImageItem(border='k', axisOrder='row-major')
            self.image_relative = pg.ImageItem(border='k', axisOrder='row-major')
            # self.image_relative = MarkedImageItem(gui=self, border='k', axisOrder='row-major')
        else:
            self.image_objective = pg.ImageItem(border='k')
            self.image_relative = pg.ImageItem(border='k')
        # add image items to the corresponding View boxes
        self.view_objective.addItem(self.image_objective)
        self.view_relative.addItem(self.image_relative)
        max_length = np.sqrt(self.img_width ** 2 + self.img_height ** 2)
        # if self.rotate270:
        # self.center_y, self.center_x = self.img_width / 2, self.img_height / 2
        self.center_y, self.center_x = 0, 0
        # self.view_objective.setLimits(xMin=0, xMax=self.img_height,
        #                               yMin=0, yMax=self.img_width)
        self.view_objective.setRange(xRange=(-max_length/2, max_length/2),
                                        yRange=(-max_length/2, max_length/2))
        self.view_relative.disableAutoRange()
        # self.view_relative.setLimits(xMin=-max_length/2, xMax=max_length/2,
        #                              yMin=-max_length/2, yMax=max_length/2)
        self.view_relative.setRange(xRange=(-max_length/2, max_length/2),
                                    yRange=(-max_length/2, max_length/2))
        # else:
        #     self.center_x, self.center_y = self.img_width/2, self.img_height/2
        #     self.view_objective.setLimits(xMin=0, xMax=self.img_width,
        #                                   yMin=0, yMax=self.img_height)
        # lock the aspect ratio
        self.view_objective.setAspectLocked(True)
        self.view_relative.setAspectLocked(True)
        ## Ring and Arrow Graphics ##
        self.setup_rings_and_arrow(linewidth=linewidth)
        ## Settings Menu ##
        # create a horizontal layout for placing the two panels
        self.layout = QtWidgets.QHBoxLayout()
        self.layout.addWidget(self.window, 4)
        # create a vertical layout for placing the different settings menus
        self.menu_widget = QtWidgets.QWidget()
        self.menu_widget.setFixedWidth(250)
        self.menu_layout = QtWidgets.QVBoxLayout()
        self.menu_widget.setLayout(self.menu_layout)
        self.layout.addWidget(self.menu_widget)
        # add layout to the main widget
        self.widget.setLayout(self.layout)
        # add the window and any other widgets to the layout
        self.layout.addLayout(self.menu_layout, 4)
        ## Slider Options ##
        self.setup_sliders()
        ## todo: Exposure Options ##
        if self.wingbeat_analysis:
            # setup the marker information
            self.setup_fly_markers()
        ## Kalman Options ##
        self.setup_kalman_menu()
        ## Log Options ##
        self.setup_trial_options()
        # set widget as main widget
        self.setCentralWidget(self.widget)
        # set background to black
        self.setStyleSheet("color: white;")
        self.setStyleSheet("background-color: black;")

    def set_scale(self):
        """Open a dialog window to allow custom time and heading scales."""
        # open a new dialog window
        self.scale_dialog = QtWidgets.QDialog()
        self.scale_dialog.setWindowTitle("Set Scale")
        # create a horizontal layout for each slider
        self.scale_layout = QtWidgets.QHBoxLayout()
        # create a slider for the time scale
        self.time_scale_slider = Slider(1, 1000, var_lbl="Time Scale")
        self.time_scale_slider.slider.setValue(self.time_scale)
        self.time_scale_slider.setLabelValue(self.update_time_scale)
        # add tick marks for [10, 20, 60, 120, 240, 480, 960] seconds
        self.time_scale_slider.slider.setTickInterval(10)
        self.time_scale_slider.slider.setTickPosition(QtWidgets.QSlider.TicksLeft)
        # create a slider for the heading scale
        # self.heading_scale_slider = Slider(1, 1000, var_lbl="Heading Scale")


    def setup_rings_and_arrow(self, linewidth=10):
        # inner ring
        self.inner_ring = QtWidgets.QGraphicsEllipseItem(
            self.inner_radius, self.inner_radius,
            self.inner_radius * 2, self.inner_radius * 2)
        self.inner_ring.setPen(
            pg.mkPen(255 * red[0], 255 * red[1], 255 * red[2], 150,
                     width=linewidth))
        self.inner_ring.setBrush(pg.mkBrush(None))
        self.view_objective.addItem(self.inner_ring)
        # outer ring
        self.outer_ring = QtWidgets.QGraphicsEllipseItem(
            self.outer_radius, self.outer_radius,
            self.outer_radius * 2, self.outer_radius * 2)
        self.outer_ring.setPen(
            pg.mkPen(255 * green[0], 255 * green[1], 255 * green[2], 150,
                     width=linewidth))
        self.outer_ring.setBrush(pg.mkBrush(None))
        self.view_objective.addItem(self.outer_ring)
        if self.wingbeat_analysis:
            # wing ring
            self.wing_ring = QtWidgets.QGraphicsEllipseItem(
                self.wing_radius, self.wing_radius,
                self.wing_radius * 2, self.wing_radius * 2)
            self.wing_ring.setPen(
                pg.mkPen(255 * blue[0], 255 * blue[1], 255 * blue[2], 150,
                        width=linewidth))
            self.wing_ring.setBrush(pg.mkBrush(None))
            self.view_objective.addItem(self.wing_ring)
        # plot the heading point and line
        posy = self.inner_radius - linewidth/2
        # plot the heading vector
        # heading line
        self.pt_center = np.array(
            [0, 0])
        self.pt_head = np.array(
            [0, posy])
        self.head_line = pg.PlotCurveItem()
        self.head_pen = pg.mkPen(255 * red[0], 255 * red[1], 255 * red[2], 150,
                                 width=linewidth/2)
        self.standby_pen = pg.mkPen(100, 100, 100, 150,
                                    width=linewidth/2)
        self.head_line.setData(
            x=np.array([self.pt_center[0], self.pt_head[0]]),
            y=np.array([self.pt_center[1], self.pt_head[1]]),
            pen=self.standby_pen)
        self.view_objective.addItem(self.head_line)
        # center circle
        self.center_pin = QtWidgets.QGraphicsEllipseItem(
            -linewidth/2, -linewidth/2, linewidth, linewidth)
        self.center_pin.setPen(
            pg.mkPen(255 * red[0], 255 * red[1], 255 * red[2], 255,
                     width=1))
        self.center_pin.setBrush(
            pg.mkBrush(255 * red[0], 255 * red[1], 255 * red[2], 255))
        self.view_objective.addItem(self.center_pin)
        # heading circle
        self.head_pin = QtWidgets.QGraphicsEllipseItem(
            -linewidth/2, -linewidth/2, linewidth, linewidth)
        self.head_pin.setPen(
            pg.mkPen(255 * red[0], 255 * red[1], 255 * red[2], 255,
                     width=1))
        self.head_pin.setBrush(
            pg.mkBrush(255 * red[0], 255 * red[1], 255 * red[2], 255))
        self.view_objective.addItem(self.head_pin)
        # the center-of-mass point
        self.com_pin = QtWidgets.QGraphicsEllipseItem(
            0, 0, linewidth/2, linewidth/2)
        self.com_pin.setPen(
            pg.mkPen(255 * red[0], 255 * red[1], 255 * red[2], 255,
                     width=1))
        self.com_pin.setBrush(
            pg.mkBrush(255 * red[0], 255 * red[1], 255 * red[2], 255))
        # self.com_pin.setPen(pg.mkPen(255, 255, 255, 255, width=1))
        # self.com_pin.setBrush(
        #     pg.mkBrush(255, 255, 255, 255))
        self.view_objective.addItem(self.com_pin)
        # plot the cardinal directions
        self.plot_cardinal_directions()

    def plot_cardinal_directions(self):
        """This will (re)plot the cardinal directions based on the size of the incoming image."""
        # remove any cardinal labels if present
        if "cardinal_labels" in dir(self):
            for label in self.cardinal_labels:
                self.view_objective.removeItem(label)
            del self.cardinal_labels
        # plot ticks at the extent of the 0, pi/2, pi, and 2*pi/2 axes
        radius = (max(self.img_height, self.img_width))/2 + self.border_pad + 50
        self.cardinal_labels = []
        for ang, lbl in zip([0, np.pi/2, np.pi, 3*np.pi/2], ["0", "90", "180", "270"]):
            x, y = radius*np.cos(ang), radius*np.sin(ang)
            label = pg.TextItem(lbl, color='white', anchor=(.5, .5), angle=(ang - np.pi/2) * 180 / np.pi)
            self.view_objective.addItem(label)
            label.setPos(x, y)
            self.cardinal_labels += [label]

    def setup_sliders(self):
        ## Ring Detector Options ##
        # make a layout for the sliders
        self.sliders_layout = QtWidgets.QHBoxLayout()
        # self.sliders_widget = QtWidgets.QWidget()
        # self.sliders_widget.setLayout(self.sliders_layout)
        # self.menu_layout.addWidget(self.sliders_widget)
        # make three sliders:
        # 1. for controlling the pixel value threshold
        self.threshold_slider = Slider(0, 255, var_lbl='thresh:')
        # self.layout.addWidget(self.threshold_slider, 0, 1, 1, 1)
        self.sliders_layout.addWidget(self.threshold_slider)
        # 2. for controlling the inner ring
        radius_max = min(self.img_height, self.img_width) / 2.
        self.inner_slider = Slider(0, radius_max, var_lbl='head r:')
        # self.layout.addWidget(self.inner_slider, 0, 2, 1, 1)
        self.sliders_layout.addWidget(self.inner_slider)
        # 3. control outer ring
        self.outer_slider = Slider(0, radius_max, var_lbl='tail r:')
        self.sliders_layout.addWidget(self.outer_slider)
        self.menu_layout.addLayout(self.sliders_layout, 1)
        if self.wingbeat_analysis:
            # 4. control wing ring
            self.wing_slider = Slider(0, radius_max, var_lbl='wing r:')
            self.sliders_layout.addWidget(self.wing_slider)
            self.menu_layout.addLayout(self.sliders_layout, 1)
        # connect the radius sliders to the ring radius
        def update_val(value=None, abs_value=None, slider=self.inner_slider,
                       ring=self.inner_ring):
            slider.setLabelValue(value=value, abs_value=abs_value)
            ring.setRect(self.center_x - slider.x, self.center_y - slider.x,
                         2 * slider.x, 2 * slider.x)
            # self.update_plots()
            self.save_vars()
        self.inner_slider.slider.valueChanged.connect(
            partial(update_val, slider=self.inner_slider, ring=self.inner_ring))
        self.outer_slider.slider.valueChanged.connect(
            partial(update_val, slider=self.outer_slider, ring=self.outer_ring))
        if self.wingbeat_analysis:
            self.wing_slider.slider.valueChanged.connect(
                partial(update_val, slider=self.wing_slider, ring=self.wing_ring))
            self.wing_slider.setLabelValue(abs_value=self.wing_radius)
        # set the slider to default values
        self.threshold_slider.setLabelValue(abs_value=self.thresh)
        self.inner_slider.setLabelValue(abs_value=self.inner_radius)
        self.outer_slider.setLabelValue(abs_value=self.outer_radius)

    def setup_kalman_menu(self):
        # make a layout for the Kalman Filter
        self.kalman_layout = QtWidgets.QVBoxLayout()
        self.kalman_widget = QtWidgets.QWidget()
        self.kalman_widget.setLayout(self.kalman_layout)
        self.menu_layout.addWidget(self.kalman_widget)
        # add two input boxes to define the model jerk std and the modelled noise std
        label = QtWidgets.QLabel("Kalman Settings")
        label.setStyleSheet("color: white")
        label.setAlignment(QtCore.Qt.AlignBottom)
        # self.kalman_widget.setFixedHeight(100)
        self.kalman_layout.addWidget(label)
        sublayout = QtWidgets.QHBoxLayout()
        label = QtWidgets.QLabel("Jerk Std.")
        label.setStyleSheet("color: white")
        sublayout.addWidget(label)
        # self.kalman_layout.addWidget(label)
        self.kalman_jerk_std_box = QtWidgets.QLineEdit(str(self.kalman_jerk_std))
        self.kalman_jerk_std_box.setValidator(QtGui.QDoubleValidator())
        self.kalman_jerk_std_box.setMaximumWidth(50)
        self.kalman_jerk_std_box.returnPressed.connect(self.save_vars)
        self.kalman_jerk_std_box.setStyleSheet("color: white")
        sublayout.addWidget(self.kalman_jerk_std_box)
        # self.kalman_layout.addWidget(self.kalman_jerk_std_box)
        label = QtWidgets.QLabel("Noise Std.")
        label.setStyleSheet("color: white")
        sublayout.addWidget(label)
        # self.kalman_layout.addWidget(label)
        self.kalman_noise_box = QtWidgets.QLineEdit(str(self.kalman_noise))
        self.kalman_noise_box.setValidator(QtGui.QDoubleValidator())
        self.kalman_noise_box.setMaximumWidth(50)
        self.kalman_noise_box.returnPressed.connect(self.save_vars)
        self.kalman_noise_box.setStyleSheet("color: white")
        sublayout.addWidget(self.kalman_noise_box)
        self.kalman_layout.addLayout(sublayout)
        # self.menu_layout.addLayout(self.kalman_layout, 1)

    def setup_trial_options(self):
        config = configparser.ConfigParser()
        config.read(self.config_fn)
        # make a layout for the buttons
        self.buttons_layout = QtWidgets.QVBoxLayout()
        # add layouts to the main layout hierarchicaly
        self.menu_layout.addLayout(self.buttons_layout, 1)
        # self.buttons_layout.addLayout(self.kalman_layout, 8)
        # add checkboxes for options
        # invert image:
        self.invert_check = QtWidgets.QCheckBox("invert")
        self.invert_check.setChecked(self.invert)
        # self.invert_check.setCheckState(self.invert)
        self.invert_check.toggled.connect(self.save_vars)
        self.invert_check.setStyleSheet("color: white")
        self.buttons_layout.addWidget(self.invert_check, 1)
        # threshold image (default to False):
        self.thresholding_check = QtWidgets.QCheckBox("threshold")
        self.thresholding_check.setStyleSheet("color: white")
        self.buttons_layout.addWidget(self.thresholding_check, 1)
        # threshold image (default to False):
        self.flip_check = QtWidgets.QCheckBox("flip")
        self.flip_check.setStyleSheet("color: white")
        self.flip_check.toggled.connect(self.save_vars)
        self.buttons_layout.addWidget(self.flip_check, 1)
        # add an input box for each experiment parameter in the config file
        for param in config["experiment_parameter_options"]:
            combobox = QtWidgets.QComboBox()
            vals = [val for val in config['experiment_parameter_options'][param].split(',')]
            combobox.addItems(vals)
            combobox.setStyleSheet("color: white; background-color: black")
            # set the combobox based on the saved experiment parameter
            current_val = config['experiment_parameters'][param]
            combobox.setCurrentText(current_val)
            combobox.currentIndexChanged.connect(self.save_vars)
            self.experiment_parameters[param] = combobox
            self.buttons_layout.addWidget(combobox, 1)

    def setup_fly_markers(self, size=10, cmap='viridis'):
        """Place the markers of the config file, and the wing lines.

        The markers are in the subjective view, where the fly keeps
        still: drag one with the mouse to move it. From each wing hinge
        a line goes along the front edge of the stroke of that wing, as
        far as the wing ring. The objective view shows the same hinges
        and lines where they are in the picture, so there they move
        with the heading and the center of mass of the fly.

        Parameters
        ----------
        size : int
            The size of the marker.
        cmap : str
            The colormap to use for the markers.
        """
        # make a layout for the buttons
        self.marker_menu = QtWidgets.QVBoxLayout()
        # add layouts to the main layout hierarchicaly
        self.menu_layout.addLayout(self.marker_menu, 1)
        label = QtWidgets.QLabel("Markers (drag them in the subjective view)")
        label.setStyleSheet("color: white")
        label.setWordWrap(True)
        label.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        self.marker_menu.addWidget(label)
        # room for the names of the markers next to their boxes
        self.menu_widget.setFixedWidth(300)
        # get nice colors for the markers using the default colormap
        num_markers = len(self.marker_coords.keys())
        try:
            colors = pg.colormap.get(cmap).map(np.linspace(0, 1, num_markers), mode='float')
        except Exception:
            # an older pyqtgraph without that colormap: any distinct colors do
            colors = np.array([pg.intColor(num, max(num_markers, 1)).getRgbF() for num in range(num_markers)])
        # plot each of the markers and store as an attribute
        for num, ((key, coords), color) in enumerate(zip(self.marker_coords.items(), colors)):
            # add the marker to both the subjective view and marker menu
            self.markers[key] = Marker(key, coords, color, self.marker_menu,
                                       self.view_relative, self)
        # whether the strokes are angles about the hinges or about the center of the ring
        self.hinge_check = QtWidgets.QCheckBox("wing angles about the hinges")
        self.hinge_check.setChecked(bool(self.wing_about_hinges))
        self.hinge_check.setStyleSheet("color: white")
        self.hinge_check.setToolTip(
            "not ticked: each stroke is the angle of the wing edge about the center of the wing ring\n"
            "ticked: the angle about its hinge marker, which is larger and changes more")
        self.hinge_check.toggled.connect(self.set_about_hinges)
        self.marker_menu.addWidget(self.hinge_check)
        # plot the wing edges as lines starting at the left and right wing marker coordinates
        brushes = []
        for lbl, marker in self.markers.items():
            if 'hinge' in lbl:
                edge_side = lbl.split("_")[-1]
                color = marker.color
                pen = pg.mkPen(255 * color[0], 255 * color[1], 255 * color[2], 150,
                               width=size/2)
                marker.line_pen = pen
                # one line in each view
                for view, edges in ((self.view_relative, self.wing_edges),
                                    (self.view_objective, self.wing_edges_objective)):
                    line = pg.PlotCurveItem()
                    line.setData([0, 0], [0, 0], pen=self.standby_pen)
                    line.setZValue(10)
                    edges[edge_side] = line
                    view.addItem(line, ignoreBounds=True)
                brushes.append(pg.mkBrush(255 * color[0], 255 * color[1], 255 * color[2], 255))
        # the hinges in the objective view: dots that go with the fly
        self.hinge_brushes = brushes
        self.hinge_dots = pg.ScatterPlotItem(size=size, pen=pg.mkPen(255, 255, 255, 200, width=1.5))
        self.hinge_dots.setZValue(11)
        self.view_objective.addItem(self.hinge_dots, ignoreBounds=True)
        self.update_wing_lines()

    def set_about_hinges(self, on=True):
        """Measure the strokes about the hinges (the camera reads this
        from the config file within a few seconds)."""
        self.wing_about_hinges = bool(on)
        self.wing_amps = {}
        self.save_vars()
        self.update_wing_lines()

    def get_com_shift(self):
        """The center of mass of the fly in the objective view, or zeros."""
        try:
            shift = np.asarray(self.com_shift, dtype=float).ravel()
        except (TypeError, ValueError):
            return np.zeros(2)
        if len(shift) != 2 or not np.all(np.isfinite(shift)):
            return np.zeros(2)
        return shift

    def get_view_heading(self):
        """The heading that the views were last drawn with (radians)."""
        heading = self.heading
        if heading is None or not np.isfinite(heading):
            return getattr(self, 'heading_shown', np.pi / 2)
        self.heading_shown = float(heading)
        return self.heading_shown

    def fly_to_objective(self, points):
        """Places in the frame of the fly as places in the objective view.

        The frame of the fly is that of the subjective view: from the
        center of mass, with the head up. The subjective view shows the
        video shifted by the center of mass and then turned by a
        quarter turn less the heading, and this is the way back.
        """
        points = np.atleast_2d(np.asarray(points, dtype=float))
        ang = self.get_view_heading() - np.pi / 2
        cos, sin = np.cos(ang), np.sin(ang)
        shift = self.get_com_shift()
        return np.array([cos * points[:, 0] - sin * points[:, 1] + shift[0],
                         sin * points[:, 0] + cos * points[:, 1] + shift[1]]).T

    def objective_to_fly(self, points):
        """Places in the objective view as places in the frame of the fly."""
        points = np.atleast_2d(np.asarray(points, dtype=float)) - self.get_com_shift()
        ang = np.pi / 2 - self.get_view_heading()
        cos, sin = np.cos(ang), np.sin(ang)
        return np.array([cos * points[:, 0] - sin * points[:, 1],
                         sin * points[:, 0] + cos * points[:, 1]]).T

    def wing_tip(self, side, amp):
        """Where the front edge of a stroke meets the wing ring, in the
        frame of the fly.

        Parameters
        ----------
        side : 'left' or 'right'
        amp : float
            The stroke amplitude (radians): the angle from the tail to
            the edge, about the hinge or about the center of the ring.
        """
        # in the frame of the fly the head is up and the tail is down, with
        # the left wing on the right: the stroke reaches this far from the tail
        ang = 3 * np.pi / 2 + (amp if side == 'left' else -amp)
        direction = np.array([np.cos(ang), np.sin(ang)])
        radius = self.wing_slider.x if 'wing_slider' in dir(self) else self.wing_radius
        # the rings are around the center of the picture
        center = self.objective_to_fly([0., 0.])[0]
        if not self.wing_about_hinges:
            return center + radius * direction
        # along the wing from its hinge, as far as the ring
        hinge = np.asarray(self.markers[f"wing_hinge_{side}"].coord, dtype=float)
        rel = hinge - center
        along = rel @ direction
        inside = along ** 2 - (rel @ rel - radius ** 2)
        reach = -along + np.sqrt(inside) if inside >= 0 else radius
        return hinge + max(reach, 0.) * direction

    def update_wing_lines(self):
        """Draw the wing hinges and the edges of the strokes in both views."""
        if not self.wingbeat_analysis or 'left' not in self.wing_edges or 'right' not in self.wing_edges:
            return
        hinges = []
        for side in ['left', 'right']:
            angle = np.nan
            if f"wing_{side}" in self.data.keys() and len(self.data[f"wing_{side}"]) > 0:
                angles = np.atleast_1d(self.data[f"wing_{side}"][-1])
                no_nans = np.isnan(angles) == False
                if np.any(no_nans):
                    angle = angles[no_nans][-1]
            marker = self.markers[f"wing_hinge_{side}"]
            hinge = np.asarray(marker.coord, dtype=float)
            hinges.append(hinge)
            if np.isnan(angle):
                # no edge now: the last one that there was (pointing at
                # the tail before there was any), in the standby color
                pen = self.standby_pen
                angle = self.wing_amps.get(side, 0.)
            else:
                pen = marker.line_pen
                self.wing_amps[side] = angle
            tip = self.wing_tip(side, angle)
            # in the subjective view, where the hinges keep still
            edge = self.wing_edges[side]
            edge.setPen(pen)
            edge.setData([hinge[0], tip[0]], [hinge[1], tip[1]])
            # and in the objective view, where they go with the fly
            ends = self.fly_to_objective([hinge, tip])
            edge = self.wing_edges_objective[side]
            edge.setPen(pen)
            edge.setData(ends[:, 0], ends[:, 1])
        if self.hinge_dots is not None:
            spots = self.fly_to_objective(hinges)
            self.hinge_dots.setData(x=spots[:, 0], y=spots[:, 1], brush=self.hinge_brushes)

    def update_frame(self, frame):
        # check if the frame size chaged. if so, we've added a border
        old_shape = (self.img_height, self.img_width)
        if old_shape != frame.shape:
            self.border_pad = int(round(abs(self.img_height - frame.shape[0])/2))
            self.plot_cardinal_directions()
        pad = self.border_pad
        # threshold the image
        if self.thresholding_check.isChecked():
            if pad > 0:
                frame[pad:-pad, pad:-pad] = 255 * (frame[pad:-pad, pad:-pad] > self.threshold_slider.x).astype('uint8')
            else:
                frame = 255 * (frame > self.threshold_slider.x).astype('uint8')
        # invert the values in the frame with the fly
        if self.invert_check.isChecked():
            if pad > 0:
                frame[pad:-pad, pad:-pad] = 255 - frame[pad:-pad, pad:-pad]
            else:
                if frame.ndim == 2:
                    frame = 255 - frame
                elif frame.ndim == 3:
                    frame[..., :3] = 255 - frame[..., :3]
        # save the image for troubleshooting
        # plt.imsave("test.png", frame.astype('uint8'))
        # update the image
        if self.rotate270:
            self.image_objective.setImage(frame[::-1, ::-1])
            self.image_relative.setImage(frame[::-1, ::-1])
        else:
            self.image_objective.setImage(frame)
            self.image_relative.setImage(frame)

    def update_data(self, **data):
        """Update the data used for plotting."""
        any_changed = False
        for key, vals in data.items():
            # passed data include 1) a frame ('img'), 2) raw and smoothed heading data ('heading', 'heading_smooth')
            # 3) the center of mass shift ('com_shift'), and 4) the wing angle data ('wing_left' and 'wing_right')
            # if not isinstance(vals, list):
            #     print(key, vals)
            if len(vals) > 0:
                try:
                    vals = np.concatenate(vals)
                except:
                    print(vals[-5:])
                if len(vals) > 0:
                    if key != 'img':
                        # make special changes to the heading data
                        if key in ['heading', 'heading_smooth']:
                            # vals = [np.pi - val for val in vals]
                            vals = np.pi - vals
                            data[key] = vals
                        val = vals[-1]
                        # store current value as an attribute
                        self.__setattr__(key, val)
                        if key in self.data.keys():
                            # self.data[key] += [vals]
                            if len(self.data[key]) > 0:
                                self.data[key] = np.concatenate([self.data[key], vals], axis=0)
                            else:
                                self.data[key] = vals
                        else:
                            self.data[key] = vals
                        any_changed = True
        # # go through the heading and heading_smooth datasets, removing any NaNs
        for key in ['heading', 'heading_smooth']:
            # replace NaNs in vals_arr with nearest value
            vals_arr = self.data[key]
            if len(vals_arr) > 0:
                nans = np.isnan(vals_arr)
                if np.any(nans):
                    nan_inds = np.where(nans)[0]
                    non_nans = np.where(~nans)[0]
                    # for each nan_ind, replace it with the nearest non-NaN value
                    for nan_ind in nan_inds:
                        # find the previous non-NaN value
                        prev_non_nan = max(np.where(non_nans[:nan_ind])[0])
                        # replace the NaN with the nearest non-NaN value
                        vals_arr[nan_ind] = vals_arr[prev_non_nan]
                    self.data[key] = vals_arr
        #print(self.wing_left, self.heading)
        if any_changed:
            self.current_time = time.time()

    def update_plots(self):
        """Update the plotted data."""
        # check if the config file has been updated every 5 seconds
        if time.time() - self.config_update_time > 5:
            self.config_update_time = time.time()
            self.import_config()
        if self.heading_smooth == 0:
            print(self.data['heading_smooth'])
        if np.isnan(self.heading):
            # print(self.data['heading'])
            self.tracking_active = False
            self.head_line.setPen(self.standby_pen)
        else:
            if not self.tracking_active:
                self.tracking_active = True
                self.head_line.setPen(self.head_pen)
            # center the objective image around (0, 0)
            transform = QtGui.QTransform()
            dy, dx = -self.img_height/2 - self.border_pad, -self.img_width/2 - self.border_pad
            # shift the objective image based on the shift in the center of mass
            if self.com_shift is not None:
                # move the center of mass dot
                com_transform = QtGui.QTransform()
                com_transform.translate(self.com_shift[0], self.com_shift[1])
                self.com_pin.setTransform(com_transform)
            transform.translate(dx, dy)
            # transform.translate(-self.img_height/2, -self.img_width/2)
            self.image_objective.setTransform(transform)
            # update position of head pin based on the heading and inner radius
            dy = self.inner_slider.x * np.sin(self.heading)
            dx = self.inner_slider.x * np.cos(self.heading)
            self.head_pin.setPos(dx, dy)
            # update the position of the second point in the heading line
            self.head_line.setData([0, dx], [0, dy])
            # and rotate the relative image by the heading angle
            transform = QtGui.QTransform()
            transform.rotate(-self.heading * 180 / np.pi + 90)
            dx, dy = -self.img_height/2 - self.border_pad, -self.img_width/2 - self.border_pad
            if self.com_shift is not None:
                dx -= self.com_shift[0]
                dy -= self.com_shift[1]
            transform.translate(dx, dy)
            self.image_relative.setTransform(transform)
            for vars, plot in zip([['heading', 'heading_smooth']], [self.heading_plot]):
                for num, var in enumerate(vars):
                    if var in self.data.keys():
                        vals = self.data[var]
                        if len(vals) > 0:
                            # vals_arr = np.concatenate(vals)
                            vals_arr = vals
                            if var in ['heading', 'heading_smooth']:
                                # replace NaNs in vals_arr with nearest value
                                vals_arr = np.unwrap(vals_arr)
                                # replace any NaNs with the
                            # if var == 'wing_left':
                            #     vals_arr = 3*np.pi/2 - vals_arr
                            vals_arr *= 180 / np.pi
                            # if np.any(abs(np.diff(vals_arr)) > 45):
                            #     print(vals_arr)
                            if vals is not None:
                                # xs = np.linspace(0, len(vals_arr)/self.framerate, len(vals_arr))
                                # self.heading_plot.dataItems[num].setData(x=xs, y=vals_arr)
                                xs = np.linspace(0, self.current_time - self.start_time, len(vals_arr))
                                plot.dataItems[num].setData(x=xs, y=vals_arr)
                            # if var == 'heading' and self.heading_plot.saveState()['view']['autoRange'] == [True, True]:
                            if var == 'heading':
                                # if relative axis is hidden, show it
                                self.heading_relative_axis.show()
                                miny, maxy = vals_arr[-1] - self.heading_pad, vals_arr[-1] + self.heading_pad
                                # and the y ticks to be multiples of 45 degrees within the range
                                # find the lowest multiple of 45 that is greater than miny
                                # update the y-axis range to be +/- self.heading_pad of the last value
                                plot.setYRange(miny, maxy)
                                # update the x-axis range to be the last 10 seconds before the current time
                                minx, maxx = self.current_time - self.start_time - self.time_scale, self.current_time - self.start_time
                                plot.setXRange(minx, maxx)
                                # and the x ticks to be every second
                                time_scale = self.time_scale
                            # else:
                            #     miny, maxy = plot.viewRange()[1]
                            #     # if autorange is on, hide the relative axis
                            #     self.heading_relative_axis.hide()
                            #     # plot x and y ticks based on the auto ranges
                            #     minx, maxx = 0, self.current_time - self.start_time
                            #     time_scale = self.current_time - self.start_time
                            #     plot.setXRange(minx, maxx)
                            # and the x ticks to be relative to the time range
                            if time_scale <= 10:
                                tick_interval = 1
                            elif time_scale <= 60:
                                tick_interval = 5
                            else:
                                tick_interval = 10
                            # set the y ticks to be multiples of 45 degrees within the range
                            miny_rnd = int(45 * np.ceil(miny / 45))
                            maxy_rnd = int(45 * np.floor(maxy / 45))
                            plot.getAxis('left').setTicks([[(i, str(i)) for i in range(miny_rnd, maxy_rnd + 1, 45)]])
                            # similarly, set the x ticks to be multiples of tick_interval within the range
                            minx_rnd = max(0, int(tick_interval * np.ceil(minx / tick_interval)))
                            maxx_rnd = int(tick_interval * np.floor(maxx / tick_interval))
                            plot.getAxis('bottom').setTicks([[(i, str(i)) for i in range(minx_rnd, maxx_rnd+tick_interval, tick_interval)]])
            # calculate and plot the L-R and L+R WBA data
            if 'wing_left' in self.data.keys() and 'wing_right' in self.data.keys() and self.wingbeat_analysis:
                left_wing = np.asarray(self.data['wing_left'], dtype=float).ravel()
                right_wing = np.asarray(self.data['wing_right'], dtype=float).ravel()
                count = min(len(left_wing), len(right_wing))
                if count > 0:
                    left_wing, right_wing = left_wing[-count:], right_wing[-count:]
                    # the stroke amplitudes come in radians, from the tail to the
                    # front edge of each stroke. Left - right is positive when
                    # the fly steers towards larger headings
                    lmr = np.degrees(left_wing - right_wing)
                    lpr = np.degrees(left_wing + right_wing)
                    span = self.current_time - self.start_time
                    xs = np.linspace(0, span, len(lmr))
                    # the time runs up the plots if the window that holds
                    # this display has turned them (trace_layout)
                    vertical = getattr(self, 'trace_layout', 'horizontal') == 'vertical'
                    times = (span - self.time_scale, span)
                    self.set_wing_axes(vertical)
                    # the ranges, from what is in the time that is shown
                    shown = xs >= times[0]
                    if self.wing_diff_pad > 0:
                        self.wing_diff_range = (-float(self.wing_diff_pad), float(self.wing_diff_pad))
                    else:
                        self.wing_diff_range = self.fit_range(lmr[shown], self.wing_diff_range, step=5., least=10.)
                    self.wing_sum_range = self.fit_range(lpr[shown], self.wing_sum_range, step=10., least=20.)
                    # both lines are drawn on the scale of left less right:
                    # left plus right is moved and stretched to fill it, and
                    # the red axis has the numbers that go with that
                    (d_lo, d_hi), (s_lo, s_hi) = self.wing_diff_range, self.wing_sum_range
                    scale = (d_hi - d_lo) / (s_hi - s_lo)
                    drawn = d_lo + (lpr - s_lo) * scale
                    if vertical:
                        self.wba_lmr.setData(x=lmr, y=xs, connect='finite')
                        self.wba_lpr.setData(x=drawn, y=xs, connect='finite')
                    else:
                        self.wba_lmr.setData(x=xs, y=lmr, connect='finite')
                        self.wba_lpr.setData(x=xs, y=drawn, connect='finite')
                    self.set_wing_ranges(vertical, times)
        self.update_wing_lines()

    def fit_range(self, vals, last, step=10., least=20.):
        """A range that holds the values, with ends at multiples of step.
        It stays as it was while the values fit in it without leaving
        more than half of it empty, so that it does not jump about."""
        vals = np.asarray(vals, dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            return last
        low, high = step * np.floor(vals.min() / step), step * np.ceil(vals.max() / step)
        if high - low < least:
            middle = step * np.round((low + high) / 2. / step)
            low, high = middle - least / 2., middle + least / 2.
        if last is not None and last[0] <= low and high <= last[1] and last[1] - last[0] <= 2 * (high - low):
            return last
        return (float(low), float(high))

    def set_wing_axes(self, vertical):
        """Put the axes of the wing plot where the layout wants them.

        Left less right has the blue axis and left plus right the red
        one: at the bottom and at the top when the time runs up the
        plot, on the left and on the right when it runs along it.
        """
        if self.wing_axes == vertical:
            return
        self.wing_axes = vertical
        plot = self.wba_plot
        diff_axis, sum_axis, time_axis, spare = (('bottom', 'top', 'left', 'right') if vertical
                                                 else ('left', 'right', 'bottom', 'top'))
        plot.hideAxis(spare)
        for name, text, color in ((diff_axis, 'L-R (°)', self.wing_colors[0]), (sum_axis, 'L+R (°)', self.wing_colors[1])):
            axis = plot.getAxis(name)
            plot.showAxis(name)
            axis.setStyle(showValues=True)
            axis.setPen(pg.mkPen(*color))
            axis.setTextPen(pg.mkPen(*color))
            axis.setLabel(text, color='#%02x%02x%02x' % color)
            axis.setTicks(None)
        axis = plot.getAxis(time_axis)
        plot.showAxis(time_axis)
        axis.setStyle(showValues=True)
        axis.setPen()
        axis.setTextPen()
        axis.setTicks(None)
        axis.showLabel(False)
        self.wing_ticks = None
        # the line at no difference runs along the time
        self.wba_zero_line.setAngle(90 if vertical else 0)

    def set_wing_ranges(self, vertical, times):
        """The ranges of the wing plot, and the numbers on its red axis.

        Left less right shows wing_diff_pad degrees either side of 0 (or
        fits what is there, when that is 0), and left plus right fits
        what is there. The time is that of the heading plot: the last
        time_scale seconds.

        Parameters
        ----------
        vertical : bool
            Whether the time runs up the plot.
        times : tuple
            The first and last time to show (s).
        """
        (d_lo, d_hi), (s_lo, s_hi) = self.wing_diff_range, self.wing_sum_range
        value, time_axis = ('x', 'y') if vertical else ('y', 'x')
        self.wba_plot.getViewBox().setRange(padding=0, **{value + 'Range': (d_lo, d_hi), time_axis + 'Range': times})
        key = (vertical, d_lo, d_hi, s_lo, s_hi)
        if key != self.wing_ticks:
            # the numbers of left plus right, at the places where the red
            # line has those values
            self.wing_ticks = key
            for step in (5, 10, 20, 50, 100, 200):
                if (s_hi - s_lo) / step <= 5:
                    break
            scale = (d_hi - d_lo) / (s_hi - s_lo)
            vals = np.arange(step * np.ceil(s_lo / step), s_hi + 1e-9, step)
            ticks = [(float(d_lo + (val - s_lo) * scale), str(int(val))) for val in vals]
            self.wba_plot.getAxis('top' if vertical else 'right').setTicks([ticks])

    def save_vars(self):
        config = configparser.ConfigParser()
        config.read(self.config_fn)
        vars = ['inner_r', 'outer_r', 'thresh']
        vals = [self.inner_slider.x, self.outer_slider.x, self.threshold_slider.x]
        if self.wingbeat_analysis:
            vars += ['wing_r']
            vals += [self.wing_slider.x]
            if 'hinge_check' in dir(self):
                vars += ['wing_about_hinges']
                vals += [self.hinge_check.isChecked()]
        for var, val in zip(vars, vals):
            config.set('video_parameters', var, str(val))
        # set the new values
        if 'invert_check' in dir(self):
            config.set('video_parameters', 'invert',
                    str(self.invert_check.isChecked()))
        if 'flip_check' in dir(self):
            config.set('video_parameters', 'flipped',
                    str(self.flip_check.isChecked()))
        # save experiment parameter options
        for key, val in self.experiment_parameters.items():
            config.set('experiment_parameters', key, val.currentText())
        # set the kalman settings
        for var, val in zip(['kalman_jerk_std', 'kalman_noise'], ['kalman_jerk_std_box', 'kalman_noise_box']):
            if val in dir(self):
                new_val = self.__getattribute__(val).text()
                if float(new_val) > 0 and float(new_val) != np.nan:
                    config.set('video_parameters', var, new_val)
        # update marker_coords using the stored markers
        for lbl, marker in self.markers.items():
            self.marker_coords[lbl] = marker.coord
        # save the marker coordinates
        for key, coord in self.marker_coords.items():
            # convert to a string
            string = f"{int(round(coord[0]))},{int(round(coord[1]))}"
            # replace the old coordinate
            config.set('fly_markers', key, string)
        # save config file
        with open(self.config_fn, 'w') as configfile:
            config.write(configfile)

    def reset_plots(self):
        """Reset the line plot data."""
        # reset the plots
        self.start_time = time.time()
        self.current_time = time.time()
        for key in self.data.keys():
            # empty each array other than the image
            if key != 'img':
                self.data[key] = []



class FrameUpdater():
    def __init__(self, height, width, display_rate=120., buffer_fn='_buffer.npy', config_fn='./video_player.config', wingbeat_analysis=False):
        self.buffer_fn = buffer_fn
        self.height = height
        self.width = width
        self.interval = int(round(1000./display_rate))
        self.ind = 0
        self.gui = VideoGUI(img_height=self.height, img_width=self.width, config_fn=config_fn, wingbeat_analysis=wingbeat_analysis)
        # setup a QTimer to update the frame values instead of a simple for loop
        self.timer = QtCore.QTimer()
        self.timer.setInterval(self.interval)
        if isinstance(buffer_fn, str):
            self.timer.timeout.connect(self.update_val_from_file)
        else:
            self.timer.timeout.connect(self.update_val_from_PIPE)
        self.timer.start()

    def __del__(self):
        if 'timer' in dir(self):
            if self.timer.isActive():
                self.timer.stop()

    def update_val_from_file(self):
        try:
            # grab packets of data from the saved ndarray
            val = np.load(self.buffer_fn)
            # update the frame
            self.gui.update_frame(val)
            # update the heading variable
            heading = np.load("_heading.npy")
            # get the test headings data
            fn = "_headings.npy"
            fn_smooth = "_headings_smooth.npy"
            if os.path.exists(fn):
                headings = np.load(fn)
            if os.path.exists(fn_smooth):
                headings_smooth = np.load(fn_smooth)
            self.gui.update_plots(headings, headings_smooth)
        except:
            pass

    def update_val_from_PIPE(self):
        buffer_size = sys.stdin.buffer.read(4)
        if len(buffer_size) < 4:
            # the pipe closed, so the program sending the frames is gone
            self.timer.stop()
            QtWidgets.QApplication.quit()
            return
        length_prefix = struct.unpack('I', buffer_size)[0]
        # grab the data from the buffer
        buffer = sys.stdin.buffer.read(length_prefix)
        if len(buffer) < length_prefix:
            self.timer.stop()
            QtWidgets.QApplication.quit()
            return
        data = pickle.loads(buffer)
        if 'com_shift' not in data.keys():
            data['com_shift'] = [0]
        # test: is com_shift in the data?
        # print(data['com_shift'])
        # if data is a reset signal, delete all stored data
        if 'reset' in data.keys():
            self.gui.reset_plots()
        else:
            # otherwise, if data is the supplied data, then update the plots
            # extract the new frame and the headings data
            img = data['img']
            if isinstance(img, cp.ndarray) and cupy_loaded:
                img = cp.asnumpy(img)
            # heading, heading_smooth, com_shift = data['heading'].get(), data['heading_smooth'].get(), data['com_shift']
            # split the above into 3 lines
            heading = data['heading']
            heading_smooth = data['heading_smooth']
            com_shift = data['com_shift']
            wing_left, wing_right = data['wing_left'], data['wing_right']
            # print(f"shift = {com_shift}")
            # update the frame and heading
            self.gui.update_frame(img)
            # update the stored data
            self.gui.update_data(heading=heading, heading_smooth=heading_smooth, com_shift=com_shift, wing_left=wing_left, wing_right=wing_right)
            self.gui.update_plots()


if __name__ == "__main__":
    # get optional arguments
    arg_list = list(sys.argv[1:])
    # check for the height and width arguments
    arg_dict = {}
    arg_dict['height'], arg_dict['width'] = 480, 640
    for key, var, dtype in zip(
            ['-h', '-w', '-config_fn', '-wingbeat'], ['height', 'width', 'config_fn', 'wingbeat_analysis'], [int, int, str, bool]):
        inds = [key == arg for arg in arg_list]
        if any(inds):
            ind = np.where(inds)[0][0]
            if dtype == bool:
                arg_dict[var] = dtype(arg_list[ind + 1] == 'True')
            else:
                arg_dict[var] = dtype(arg_list[ind + 1])
    app = pg.mkQApp()
    animation = FrameUpdater(buffer_fn=None, **arg_dict)
    sys.exit(app.exec_())
