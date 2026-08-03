#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Functions for better visualization
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import seaborn as sns


class pcolors:
    """
    Colors for beautiful print
    Add a color string at the beginning of a print
    Add the EndColor string at the end of a print

    e.g. print(f"{pcolors.WarnRed}Warning: ?{pcolors.EndC}")
    """

    WarnRed = "\033[91m"
    OkGreen = "\033[92m"
    OkYellow = "\033[93m"
    OkBlue = "\033[94m"
    OkPurple = "\033[95m"
    EndC = "\033[0m"

    def disable(self):
        self.WarnRed = ""
        self.OkGreen = ""
        self.OkYellow = ""
        self.OkBlue = ""
        self.OkPurple = ""
        self.EndColor = ""


if __name__ == "__main__":
    print(f"{pcolors.WarnRed}hello{pcolors.EndC}")
    print(f"{pcolors.OkGreen}hello{pcolors.EndC}")
    print(f"{pcolors.OkYellow}hello{pcolors.EndC}")
    print(f"{pcolors.OkBlue}hello{pcolors.EndC}")
    print(f"{pcolors.OkPurple}hello{pcolors.EndC}")
    print("hello")
