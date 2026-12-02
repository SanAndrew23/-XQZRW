import math

G = 9.81


def ballistics(v0, alpha_deg, h_throw, h_catch):
    a = math.radians(alpha_deg)
    v0x = v0 * math.cos(a)
    v0y = v0 * math.sin(a)
    disc = v0y**2 + 2 * G * (h_throw - h_catch)
    t = (v0y + math.sqrt(disc)) / G if disc >= 0 else 0.0
    h = h_throw + (v0y**2) / (2 * G)
    S = v0x * t
    v_land = math.sqrt(v0x ** 2 + (v0y - G * t) ** 2)
    return {"h": h, "t": t, "S": S, "v_land": v_land, "v0": v0, "alpha": alpha_deg}


def rotation_energy(I, omega):
    return {"L": I * omega, "E": 0.5 * I * omega ** 2}


def catch_force(m, v, dt):
    return {"F_avg": m * v / dt if dt > 0 else float("inf")}
