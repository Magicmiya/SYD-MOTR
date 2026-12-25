# SYD-MOTR - Track states
# Adapted from TAQ-MOTR (MIT), module/nn/life_cycle_management.py

from enum import IntEnum


class TrackState(IntEnum):
    """Lifecycle states shared by state management and query construction."""

    NEW = 0
    RELIABLE = 1
    RECOVER = 2  # Reserved for checkpoint/state-order compatibility; current LCM does not create it.
    CONFUSED = 3
    LOST = 4
    DEAD = 5
    FAKE = 6
    NOISE = 7
