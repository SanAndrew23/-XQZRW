import math
from flask import Blueprint, render_template, request, jsonify
from .modules import gymnastics, wushu

main = Blueprint("main", __name__)

@main.route("/")
def index():
    return render_template("index.html")

@main.route("/gymnastics")
def gym_page():
    return render_template("gymnastics.html")

@main.route("/wushu")
def wushu_page():
    return render_template("wushu.html")

@main.route("/api/calc", methods=["POST"])
def calc():
    data = request.get_json(force=True)
    sport = data.get("sport")
    try:
        if sport == "gym":
            v0 = float(data["v0"]); alpha = float(data["alpha"])
            h_throw = float(data["h_throw"]); h_catch = float(data["h_catch"])
            m = float(data["m"]); I = float(data["I"]); omega = float(data["omega"]); dt = float(data["dt"])
            ball = gymnastics.ballistics(v0, alpha, h_throw, h_catch)
            rot = gymnastics.rotation_energy(I, omega)
            cat = gymnastics.catch_force(m, ball["v_land"], dt)
            metrics = {**ball, **rot, **cat}
            rec = []
            if metrics["h"] - h_throw < 2.0:
                rec.append("Увеличить вертикальную составляющую скорости броска на 10–15%.")
            if cat["F_avg"] > 50:
                rec.append("Увеличить время амортизации кисти: dt ≥ 0,12 с.")
            return jsonify({"metrics": metrics, "recommendations": rec}), 200
        elif sport == "wushu":
            v_y = float(data["v_y"]); omega = float(data["omega"]); t_f = float(data["t_flight"])
            m = float(data["m"]); r1 = float(data["r1"]); r2 = float(data["r2"]); dt = float(data["dt"])
            h = wushu.jump_height(v_y)
            angle = wushu.rotation_angle(omega, t_f)
            load = wushu.landing_load(m, v_y, dt)
            iner = wushu.inertia_grouping(m, r1, r2)
            metrics = {"h": h, "angle_deg": math.degrees(angle), "load_N": load, **iner}
            rec = []
            if math.degrees(angle) < 360:
                rec.append("Увеличить угловую скорость или время полёта для докрута.")
            if load > 3000:
                rec.append("Снизить скорость приземления за счёт амортизации.")
            return jsonify({"metrics": metrics, "recommendations": rec}), 200
        return jsonify({"error": "unknown sport"}), 400
    except (KeyError, ValueError) as e:
        return jsonify({"error": str(e)}), 400