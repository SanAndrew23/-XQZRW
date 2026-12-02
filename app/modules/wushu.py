G = 9.81

def jump_height(v_y):
    return v_y**2 / (2 * G)

def rotation_angle(omega, t_flight):
    return omega * t_flight

def landing_load(m, v_land, dt_impact):
    return m * v_land / dt_impact if dt_impact > 0 else float("inf")

def inertia_grouping(m, r1, r2):
    return {"I_straight": m * r1**2, "I_tuck": m * r2**2}