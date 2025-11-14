# --------------------------------------------------------------------------
# model size configurations
SIZE_DICT = {
    "small": {"width": 512, "layers": 8, "heads": 8},
    "smallplus": {"width": 512, "layers": 12, "heads": 8},
    "middle": {"width": 768, "layers": 8, "heads": 12},
    "base": {"width": 768, "layers": 12, "heads": 12},
    "baseplus": {"width": 896, "layers": 16, "heads": 14},
    "large": {"width": 1024, "layers": 24, "heads": 16},
    "xl": {"width": 1152, "layers": 28, "heads": 16},
    "huge": {"width": 1280, "layers": 32, "heads": 16},
}
