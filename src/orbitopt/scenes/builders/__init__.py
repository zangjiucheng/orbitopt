"""One module per built-in mission: solve it, verify it and return its scene document. No Qt.

Import the submodules directly. This file must not import anything: the builders need the compute stack, and
:mod:`orbitopt.scenes.missions` loads them only when a mission is opened.
"""
