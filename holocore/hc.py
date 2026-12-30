# instantiate the classes needed for 5 sided holocore operation and
# set up the namespace for import by run and experiments

import holocore.control as control
import holocore.windows as windows
import holocore.schedulers as schedulers
import holocore.stimuli as stim
import holocore.arduino as ard
import holocore.tools as tools
import holocore.camera as cameras
import holocore.multiplexer as mux
import holocore.daq as daqs
import holocore.provenance as provenance
import holocore.gui_link as gui_link

# objects we need in run and exps
control = control.Control_Window()
window = windows.Holocube_Window()
scheduler = schedulers.Scheduler()
arduino = ard.Arduino()

# for closed loop experiments on a magnetic tether (from magnocube).
# These touch no hardware until they are started, as in run_magno.py
camera = cameras.Camera(window=window, com_correction=True)
multiplexer = mux.Multiplexer()
daq = daqs.DAQ()

# keeps the seeds and the scripts of each run with its data and seals
# the files, once it is started (see provenance.py), as in run_magno.py
recorder = provenance.recorder

# the link to the GUI (run_gui.py). Without one, its methods do nothing,
# so an experiment can always set display options with hc.gui.set
gui = gui_link.GuiLink()
