#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Functions for data information
"""

import os
from pathlib import Path

from viz import *


def check_cwd():
    """check current working directory"""
    print(
        f"{pcolors.OkPurple}Current working directory{pcolors.EndC}: " f"{os.getcwd()}"
    )
    if os.getcwd().endswith("code_py"):
        os.chdir("../")
        print(
            f"{pcolors.OkPurple}Change working directory{pcolors.EndC}: "
            f"{os.getcwd()}"
        )


# 使用示例
if __name__ == "__main__":
    check_cwd()
