"""Consistency under mild texture suppression for NEU-CLS defect classification."""

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled_in_scale", "scratches"]
CONDITIONS = ["A", "B", "C", "C2", "D"]
PAIRED = ["B", "C", "C2"]          # use the bilateral view T(x)
CONSISTENCY = ["C", "C2"]          # use lambda
