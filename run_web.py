#! /usr/bin/env python
"""Show experiments on a phone, or on anything else with a browser.

This computer tracks the fly and is a small web server. The phone opens
the page that it serves and draws the stimulus, in closed loop with the
headings that this computer sends it.

    python run_web.py web_experiments/revolving_bar.json --camera dummy-saccades

Then open the address that it prints on the phone, and type 1 here to
run the experiment. The experiments are descriptions: the json files
that holocore.build and the builder window (run_gui.py --build) make.
The settings (the port, where the phone is, the patch for a photodiode)
are in web.config, which is made the first time.

    python run_web.py --help    for the options

See "Stimulus on a phone or another device" in the README.
"""
import sys

from holocore import web

if __name__ == '__main__':
    sys.exit(web.main())
