"""Tools for interacting with the Sable Systems Intelligent Multiplexer

Ported from magnocube (https://github.com/jpcurrea/magnocube).

Here is an object for easily interacting with the multiplexer within
the holocore environment. It's easy to set the active channel of the multiplexer
using the serial connection. The connection requires a special USB to Serial RS232
Adapter Cable with COM retention (StarTech.com), which comes with a downloadable
driver. Once installed, you can communicate using the pyserial library by setting
the device to to Serial mode (looks like "SERIAL 000 - 255"). Then, it will interpret
bytestrings of the following form:

"mmux:{1-255}\n"

The number is determined by the binary encoding of the desired channels. It
is effectively the decimal form of the binary code where the first digit corresponds
to channel 1, the second channel 2, and so on:

num = 1 * (channel_1) + 2 * (channel_2) + 4 * (channel_3) + 8 * (channel_4)

where each channel variable is a boolean (1 means ON)

The object here establishes the serial port connection and allows for easy
conversion to the binary values.

As with the arduino in holocore, making the object does not touch the
serial port. Call start with the name of the port, or with 'dummy' to
run without a multiplexer:

    hc.multiplexer.start('COM3')
"""
from collections import deque
import serial
import time


class Multiplexer:
    def __init__(self, port=None, baudrate=9600):
        """Initialize the multiplexer object

        With a port, this connects right away, as it did in magnocube.
        Otherwise it waits for start.
        """
        self.port = port
        self.baudrate = baudrate
        self.channels = [False] * 8
        self.num = 0
        self.ser = None
        self.dummy = False
        # the last numbers a dummy multiplexer was told, for testing
        self.hist = deque(maxlen=1000)
        if port is not None:
            self.start(port, baudrate)

    def start(self, port='COM3', baudrate=None):
        """Open the serial connection, or none at all for the port 'dummy'"""
        self.port = port
        if baudrate is not None:
            self.baudrate = baudrate
        if port == 'dummy':
            self.dummy = True
            self.ser = None
        else:
            self.dummy = False
            self.ser = serial.Serial(port=self.port, baudrate=self.baudrate)

    def set_channel(self, channel, state):
        """Set the state of a single channel on the multiplexer"""
        self.channels[channel] = state

    def set_channels(self, channels):
        """Set the state of all channels on the multiplexer by passing a list of booleans"""
        self.channels = channels
        self.write()

    def all_off(self):
        """Turn all channels off"""
        self.channels = [False] * 8
        self.write()

    def write(self):
        """Write the current state of the channels to the multiplexer"""
        self.num = int(sum([2**i * bool(self.channels[i]) for i in range(8)]))
        if self.dummy:
            self.hist.append(self.num)
        elif self.ser is None:
            raise RuntimeError("The multiplexer has not been started. Try "
                               "start with the name of its port, or 'dummy'.")
        else:
            self.ser.write(f"mmux:{self.num}\n".encode())
        # print(f"mmux:{self.num}\n")

    def close(self):
        if self.ser is not None:
            self.all_off()
            self.ser.close()
            self.ser = None
            print('Multiplexer closed')


if __name__ == "__main__":
    mux = Multiplexer('COM3')
    mux.all_off()
    mux.set_channel(0, True)
    mux.write()
    time.sleep(2)
    mux.set_channel(1, True)
    mux.write()
    time.sleep(2)
    mux.all_off()
    mux.set_channel(2, True)
    mux.write()
    time.sleep(2)
    mux.set_channel(3, True)
    mux.write()
    time.sleep(2)
    mux.close()
