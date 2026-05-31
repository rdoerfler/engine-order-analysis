"""Default configuration for engine order analysis."""

DEFAULTS = dict(
    sample_rate=16000,
    chunk_size=65536,          # 4.096 s at 16 kHz
    num_periods=20,            # P: Blackman window spans P fundamental periods
    zero_pad_factor=4,         # z: zero-padding factor
    window="blackman",         # analysis window type
    order_min=0.5,             # lowest engine order
    order_max=64.0,            # highest engine order
    order_step=0.5,            # order spacing (half-integer for four-stroke engines)
    taper_fraction=0.25,       # sigmoid tapering fraction for centroid window
    audio_channels=[0, 1],     # stereo audio channels
    rpm_channel=-2,            # RPM control channel
    torque_channel=-1,         # torque control channel
    rpm_scale=10_000,          # RPM normalization boundary
    torque_scale=1_000,        # torque normalization boundary (Nm)
    min_rpm=600,               # minimum RPM for valid frames
)
