import math

EARTH_RADIUS = 6371.0  # km
EARTH_CIRCUMFERENCE = 2 * math.pi * EARTH_RADIUS  # km
EQUATORIAL_CIRCUMFERENCE_METERS = 40075016.686  # meters
EQUTORIAL_CIRCUMFERENCE_METERS = (
    EQUATORIAL_CIRCUMFERENCE_METERS  # backwards-compat alias
)
TILE_SIZE = 256  # pixels
MAX_ZOOM_LEVEL = 20  # maximum zoom level
MIN_ZOOM_LEVEL = 1  # minimum zoom level
MAX_LATITUDE = 90  # degrees
MIN_LATITUDE = -90  # degrees
MAX_LONGITUDE = 180  # degrees
MIN_LONGITUDE = -180  # degrees
