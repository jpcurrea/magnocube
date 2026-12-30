#! /usr/bin/env python
"""Run the magnetic tether rig from one window.

    python run_gui.py --camera dummy --viewport desk_viewport.config

The window shows the video of the fly with the stimulus around it, the
tracking settings, the output of the stimulus program and a button for
each experiment. It starts run_magno.py as its own process and takes
the same options:  python run_magno.py --help

    python run_gui.py --play data/revolving_fbar/2026_12_24_13_30_21.h5

plays a recording back in the same window: its video, its headings and
its stimulus, drawn again from the script and the seeds stored with it.

    python run_gui.py --build
    python run_gui.py --build magno_experiments/bar_exp.json

opens the window that puts an experiment together from forms, and
writes its script (see holocore/builder.py).
"""
import sys

from holocore.gui import main

if __name__ == '__main__':
    sys.exit(main())
