"""One continuous demonstration and its predetermined arrivals. Same port as trials."""

from .panel import part


def sequence(key):
    if key != "film":
        raise KeyError(key)
    # The first three are development shapes. The twelve arrivals are new templates.
    initial = (
        part("Rake", -388, -64, 8, scale=0.92),
        part("Crank", -453, 78, -21, scale=0.93),
        part("Slotted", -312, 106, 25, scale=0.87),
    )
    # Shape, launch time, lateral offset, longitudinal speed, lateral speed, yaw, spin.
    throws = [
        ("Carabiner", 2.42, -219, 1.51, 0.12, 22, -2.1),
        ("Rotor", 10.32, -6, 1.43, -0.10, 12, 3.6),
        ("Flange", 18.90, 177, 1.54, -0.14, 15, 1.6),
        ("Serpentine", 27.43, -128, 1.49, -0.05, 32, -4.0),
        ("ClipRail", 36.2, 71, 1.52, -0.08, 61, -3.1),
        ("Tripod", 44.3, -174, 1.51, 0.07, -9, 2.9),
        ("Crown", 52.7, 146, 1.47, -0.09, -5, 6.0),
        ("Keyplate", 61.8, -70, 1.46, 0.07, 19, -3.3),
        ("Link", 70.12, 184, 1.54, -0.16, -12, -2.1),
        ("Clamp", 78.50, -184, 1.61, 0.08, 17, 2.0),
        ("Anvil", 87.1, 57, 1.43, -0.09, 21, -2.6),
        ("Caliper", 95.4, -95, 1.54, 0.02, 27, 1.8),
    ]
    extra = []
    for i, (k, t, y, v, w, a, s) in enumerate(throws):
        # Stagger depth and release height to keep waiting bodies physically apart.
        tier = i // 4
        extra.append(
            part(
                k,
                -826 - tier * 98,
                y,
                a,
                z=243 + (i % 4) * 31 + 7 * tier,
                release=t,
                velocity=(v + tier * 0.32, w, 0.24),
                spin=s,
                scale=0.84 + 0.025 * (i % 5),
            )
        )
    return initial + tuple(extra), 0.00038, 29
