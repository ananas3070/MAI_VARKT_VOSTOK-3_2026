import csv
import math
import time
import numpy as np
import krpc

# === ЦЕЛЕВЫЕ ПАРАМЕТРЫ МИССИИ «ВОСТОК-3» (масштаб Кербина) ===
LAUNCH_HEADING = 20.8      # Азимут для наклонения орбиты ~65° (как у Восток-3: 64.98°)
PITCH_END_ALT = 55000.0    # Высота полного перехода в горизонт (м)
TARGET_APOAPSIS = 105000.0 # Целевой апоцентр (м)
TARGET_PERIAPSIS = 85000.0 # Целевой перицентр (м)
ORBITS_COUNT = 2           # Количество орбитальных витков на ускорении времени
DEORBIT_PERIAPSIS = 25000.0 # Перицентр для входа в атмосферу (м)
R_KERBIN = 600000.0
CSV_FILE = "vostok_flight.csv"


def main():
    conn = krpc.connect(name="Vostok-3 Autopilot")
    sc = conn.space_center
    vessel = sc.active_vessel
    body = vessel.orbit.body

    surf_ref = body.reference_frame
    orb_ref = body.non_rotating_reference_frame
    flight_surf = vessel.flight(surf_ref)
    flight_orb = vessel.flight(orb_ref)

    # Поиск двигателей по названиям из inspect_rocket.py
    booster_engines = [e for e in vessel.parts.engines if "Медведь" in e.part.title]
    core_engines = [e for e in vessel.parts.engines if "Рысь" in e.part.title]
    stage3_engines = [e for e in vessel.parts.engines if "Гепард" in e.part.title]
    tdu_engines = [e for e in vessel.parts.engines if "Терьер" in e.part.title]

    print(f"Найдено двигателей: 1ст={len(booster_engines)}, 2ст={len(core_engines)}, "
          f"3ст={len(stage3_engines)}, ТДУ={len(tdu_engines)}")

    # Начальная точка для расчёта дальности по поверхности
    p0 = np.array(vessel.position(surf_ref), dtype=float)
    p0_norm = np.linalg.norm(p0)

    start_ut = sc.ut

    csv_file = open(CSV_FILE, mode="w", newline="", encoding="utf-8")
    writer = csv.writer(csv_file)
    writer.writerow([
        "Time", "Phase", "Altitude", "VerticalSpeed", "HorizontalSpeed",
        "SurfaceSpeed", "OrbitalSpeed", "Downrange", "Mass", "Thrust",
        "Drag", "Pitch", "GForce", "Apoapsis", "Periapsis",
        "Inclination", "Eccentricity", "Period"
    ])

    def log_state(phase_name):
        ut = sc.ut - start_ut
        alt = flight_surf.mean_altitude
        v_vert = flight_surf.vertical_speed
        v_horiz = flight_surf.horizontal_speed
        v_surf = flight_surf.speed
        v_orb = flight_orb.speed

        p = np.array(vessel.position(surf_ref), dtype=float)
        cos_ang = np.clip(np.dot(p0, p) / (p0_norm * np.linalg.norm(p)), -1.0, 1.0)
        downrange = R_KERBIN * math.acos(cos_ang)

        drag_vec = flight_surf.drag
        drag = math.sqrt(sum(c * c for c in drag_vec))

        writer.writerow([
            round(ut, 3), phase_name, round(alt, 2), round(v_vert, 3),
            round(v_horiz, 3), round(v_surf, 3), round(v_orb, 3),
            round(downrange, 2), round(vessel.mass, 2), round(vessel.thrust, 2),
            round(drag, 2), round(flight_surf.pitch, 2), round(flight_surf.g_force, 3),
            round(vessel.orbit.apoapsis_altitude, 2),
            round(vessel.orbit.periapsis_altitude, 2),
            round(math.degrees(vessel.orbit.inclination), 3),
            round(vessel.orbit.eccentricity, 5),
            round(vessel.orbit.period, 2)
        ])

    def stage_down_to(target_stage, delay=0.15):
        while vessel.control.current_stage > target_stage:
            vessel.control.activate_next_stage()
            time.sleep(delay)

    try:
        # === ПОДГОТОВКА И СТАРТ ===
        sc.rails_warp_factor = 0
        vessel.control.sas = False
        vessel.control.rcs = False
        vessel.control.throttle = 1.0

        ap = vessel.auto_pilot
        ap.reference_frame = vessel.surface_reference_frame
        ap.target_roll = float("nan")
        ap.target_pitch_and_heading(90.0, LAUNCH_HEADING)
        ap.engaged = True

        print("3... 2... 1... ПУСК «Восток-3»!")
        start_ut = sc.ut
        stage_down_to(11, delay=0.1)  # Старт 4х Медведь + сброс опор

        # === ФАЗА 1: РАБОТА 1-Й СТУПЕНИ (БОКОВЫЕ БЛОКИ) ===
        print("[ФАЗА 1] Активный участок: 1-я ступень (4 × RK-7 «Медведь»)")
        while any(e.has_fuel for e in booster_engines):
            alt = flight_surf.mean_altitude
            pitch = max(0.0, 90.0 * (1.0 - max(0.0, alt) / PITCH_END_ALT))
            ap.target_pitch_and_heading(pitch, LAUNCH_HEADING)
            log_state("stage1")
            time.sleep(0.15)

        t_sep1 = sc.ut - start_ut
        print(f"Отсечка 1-й ступени на t={t_sep1:.1f} с, h={flight_surf.mean_altitude/1000:.1f} км")

        # Отстрел боковушек (ступень 10 = отделители FL-C1000, ступень 9 = TT-38K) + запуск Рыси (8)
        stage_down_to(10, delay=0.05)
        stage_down_to(9, delay=0.15)
        stage_down_to(8, delay=0.1)
        for e in core_engines:
            e.active = True

        # === ФАЗА 2: РАБОТА 2-Й СТУПЕНИ (ЦЕНТРАЛЬНЫЙ БЛОК А) ===
        print("[ФАЗА 2] Активный участок: 2-я ступень (Блок А, «Рысь»)")
        while (vessel.orbit.apoapsis_altitude < TARGET_APOAPSIS
               and any(e.has_fuel for e in core_engines)):
            alt = flight_surf.mean_altitude
            pitch = max(0.0, 90.0 * (1.0 - max(0.0, alt) / PITCH_END_ALT))
            ap.target_pitch_and_heading(pitch, LAUNCH_HEADING)
            log_state("stage2")
            time.sleep(0.15)

        vessel.control.throttle = 0.0
        log_state("stage2")
        t_meco = sc.ut - start_ut
        print(f"Отсечка 2-й ступени на t={t_meco:.1f} с | h={flight_surf.mean_altitude/1000:.1f} км | "
              f"Ap={vessel.orbit.apoapsis_altitude/1000:.1f} км")

        # === ФАЗА 3: ВЫХОД ИЗ АТМОСФЕРЫ И ПЕРЕЛЁТ К АПОЦЕНТРУ ===
        print("[ФАЗА 3] Пассивный полёт к апоцентру...")
        ap.reference_frame = vessel.orbital_reference_frame
        ap.target_direction = (0.0, 1.0, 0.0)  # Проград

        while flight_surf.mean_altitude < 70500.0:
            log_state("coast")
            time.sleep(0.3)

        # Отделение Блока А (ступень 7) и подготовка 3-й ступени Блок Е (ступень 6)
        print("Выход за границу атмосферы (70 км). Отделение 2-й ступени, готовность Блока Е.")
        stage_down_to(6, delay=0.4)
        for e in stage3_engines:
            e.active = True

        # Ждём подхода к апоцентру (с ускорением времени при большом запасе)
        while True:
            t_ap = vessel.orbit.time_to_apoapsis
            log_state("coast")
            if t_ap > 35.0:
                sc.rails_warp_factor = 2  # 10x
                time.sleep(0.3)
            else:
                sc.rails_warp_factor = 0
                if t_ap <= 12.0 or t_ap > vessel.orbit.period * 0.8:
                    break
                time.sleep(0.2)

        # === ФАЗА 4: ДОВЫВЕДЕНИЕ НА ОРБИТУ (БЛОК Е, «ГЕПАРД») ===
        print("[ФАЗА 4] Включение 3-й ступени («Гепард») — выход на целевую орбиту...")
        ap.reference_frame = vessel.orbital_reference_frame
        ap.target_direction = (0.0, 1.0, 0.0)

        while (vessel.orbit.periapsis_altitude < TARGET_PERIAPSIS
               and any(e.has_fuel for e in stage3_engines)):
            if vessel.orbit.periapsis_altitude > TARGET_PERIAPSIS - 15000.0:
                vessel.control.throttle = 0.25
            else:
                vessel.control.throttle = 1.0
            log_state("circularize")
            time.sleep(0.1)

        vessel.control.throttle = 0.0
        log_state("circularize")

        print("=" * 60)
        print("КОРАБЛЬ «ВОСТОК-3» ВЫВЕДЕН НА ОРБИТУ!")
        print(f"  Апоцентр:    {vessel.orbit.apoapsis_altitude/1000:.2f} км")
        print(f"  Перицентр:   {vessel.orbit.periapsis_altitude/1000:.2f} км")
        print(f"  Наклонение:  {math.degrees(vessel.orbit.inclination):.2f}°")
        print(f"  Эксцентриситет: {vessel.orbit.eccentricity:.5f}")
        print(f"  Период:      {vessel.orbit.period/60:.2f} мин ({vessel.orbit.period:.1f} с)")
        print("=" * 60)

        # Отделение 3-й ступени (ступень 4) и подготовка ТДУ-1 «Терьер» (ступень 3)
        time.sleep(1.0)
        stage_down_to(3, delay=0.5)
        for e in tdu_engines:
            e.active = True

        # === ФАЗА 5: ОРБИТАЛЬНЫЙ ПОЛЁТ (2 ВИТКА НА УСКОРЕНИИ) ===
        orbit_duration = vessel.orbit.period * ORBITS_COUNT
        t_orb_end = sc.ut + orbit_duration
        print(f"[ФАЗА 5] Орбитальный этап: {ORBITS_COUNT} витка ({orbit_duration/60:.1f} мин игрового времени)...")
        sc.rails_warp_factor = 4  # 100x
        while sc.ut < t_orb_end:
            log_state("orbit")
            if t_orb_end - sc.ut < 60.0:
                sc.rails_warp_factor = 1
            time.sleep(0.3)

        sc.rails_warp_factor = 0
        time.sleep(2.0)

        # === ФАЗА 6: ТОРМОЗНОЙ ИМПУЛЬС (СХОД С ОРБИТЫ, ТДУ-1 «ТЕРЬЕР») ===
        print("[ФАЗА 6] Ориентация на торможение (ретроград)...")
        ap.reference_frame = vessel.orbital_reference_frame
        ap.target_direction = (0.0, -1.0, 0.0)
        ap.engaged = True

        t_align_start = time.time()
        while ap.error > 3.0 and (time.time() - t_align_start) < 20.0:
            log_state("deorbit_align")
            time.sleep(0.2)

        print("Включение ТДУ-1 («Терьер») — тормозной импульс...")
        vessel.control.throttle = 0.8
        while (vessel.orbit.periapsis_altitude > DEORBIT_PERIAPSIS
               and any(e.has_fuel for e in tdu_engines)):
            log_state("deorbit_burn")
            time.sleep(0.1)

        vessel.control.throttle = 0.0
        log_state("deorbit_burn")
        print(f"ТДУ-1 выключена. Перицентр снижен до {vessel.orbit.periapsis_altitude/1000:.1f} км.")

        # Отделение приборного отсека (ступень 2). Ступень 1 (тепловой щит) НЕ трогаем!
        time.sleep(1.5)
        print("Отделение приборного отсека. Спускаемый аппарат готов ко входу в атмосферу.")
        stage_down_to(2, delay=0.3)
        ap.engaged = False  # Шар KV-1 с тепловым щитом сам стабилизируется щитом вперёд

        # === ФАЗА 7: ВХОД В АТМОСФЕРУ И ПОСАДКА НА ПАРАШЮТЕ ===
        print("[ФАЗА 7] Снижение к границе атмосферы...")
        while flight_surf.mean_altitude > 72000.0:
            sc.rails_warp_factor = 3  # 50x
            log_state("reentry_coast")
            time.sleep(0.3)

        sc.rails_warp_factor = 0
        print("Вход в атмосферу Кербина (70 км)!")
        chute_deployed = False

        while vessel.situation not in (
            sc.VesselSituation.landed,
            sc.VesselSituation.splashed
        ):
            alt = flight_surf.mean_altitude
            spd = flight_surf.speed
            log_state("landing" if chute_deployed else "reentry")

            if (not chute_deployed) and alt < 3500.0 and spd < 250.0:
                print(f"Раскрытие парашюта Mk16 на высоте {alt:.0f} м, скорость {spd:.1f} м/с!")
                for p in vessel.parts.parachutes:
                    p.deploy()
                chute_deployed = True

            time.sleep(0.25)

        log_state("landed")
        print("=" * 60)
        print(f"ПОСАДКА ВЫПОЛНЕНА УСПЕШНО! Статус: {vessel.situation.name}")
        print(f"Телеметрия сохранена в файл: {CSV_FILE}")
        print("=" * 60)

    finally:
        vessel.control.throttle = 0.0
        sc.rails_warp_factor = 0
        csv_file.close()


if __name__ == "__main__":
    main()