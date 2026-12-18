"""checkpoint.py: the name under which the loop of driver03 (the STOP file) calls the checkpoint; it is checkpoint04.

usage: python checkpoint.py <tier name | partial>"""
import sys

import checkpoint04

if __name__ == "__main__":
    checkpoint04.main(sys.argv[1])
