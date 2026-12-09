import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# Константы Кербина
G = 6.6743e-11
M_KERBIN = 5.2915158e22
MU = G * M_KERBIN        # 3.5316e12 м^3/с^2
R_K = 600000.0           # радиус Кербина, м
G0 = 9.80665             # стандартное ускорение свободного падения, м/с^2
RHO0 = 1.225             # плотность воздуха у поверхности, кг/м^3
H_ATM = 5600.0           # характерная высота атмосферы Кербина, м

# Характеристики нашей ракеты Восток-3 (из KSP)
M0 = 62551.5             # стартовая масса, кг
M_BOOSTERS_DRY = 8620.0  # сбрасываемая масса 4 боковых блоков, кг

# 1-я ступень: 4 двигателя RK-7 "Медведь" (ограничение тяги 75%)
T1_ASL = 741600.0        # суммарная тяга у поверхности, Н
T1_VAC = 780000.0        # суммарная тяга в вакууме, Н
ISP1_VAC = 300.0         # удельный импульс в вакууме, с
MDOT1 = T1_VAC / (ISP1_VAC * G0)  # расход топлива, кг/с

# 2-я ступень: центральный блок А, двигатель LV-TX87 "Рысь"
T2_ASL = 374600.0        # тяга у поверхности, Н
T2_VAC = 400000.0        # тяга в вакууме, Н
ISP2_VAC = 310.0         # удельный импульс в вакууме, с
MDOT2 = T2_VAC / (ISP2_VAC * G0)  # расход топлива, кг/с

# Тайминги активного участка
T_ST1_END = 90.5         # отсечка 1-й ступени, с
T_ST2_START = 93.0       # запуск 2-й ступени после отделения блоков, с
T_ST2_END = 214.8        # выключение 2-й ступени при достижении апоцентра, с

# Аэродинамика и закон тангажа (как в автопилоте)
PITCH_END_ALT = 55000.0  # высота выхода в горизонт, м
CD_S1 = 9.5              # произведение Cx * S для 1-й ступени, м^2
CD_S2 = 5.8              # произведение Cx * S для 2-й ступени, м^2


def rocket_ode(t, y, stage):
    """
    Система ДУ движения ракеты в нормальной форме Коши:
    y = [x, vx, h, vy, m]
    """
    x, vx, h, vy, m = y
    h_pos = max(h, 0.0)

    # Плотность атмосферы по барометрической формуле
    if h_pos < 70000.0:
        p_rel = np.exp(-h_pos / H_ATM)
    else:
        p_rel = 0.0
    rho = RHO0 * p_rel

    # Тяга, расход топлива и аэродинамика в зависимости от ступени
    if stage == 1:
        thrust = T1_VAC - (T1_VAC - T1_ASL) * p_rel
        mdot = MDOT1
        cd_s = CD_S1
    elif stage == 0:
        # Короткая пауза на отделение боковых блоков
        thrust = 0.0
        mdot = 0.0
        cd_s = CD_S2
    else:
        thrust = T2_VAC - (T2_VAC - T2_ASL) * p_rel
        mdot = MDOT2
        cd_s = CD_S2

    # Сила сопротивления воздуха
    v = np.hypot(vx, vy)
    drag = 0.5 * rho * v * v * cd_s
    if v > 1e-3:
        drag_x = drag * (vx / v)
        drag_y = drag * (vy / v)
    else:
        drag_x = 0.0
        drag_y = 0.0

    # Угол тангажа к горизонту (линейная программа разворота)
    pitch_deg = max(0.0, 90.0 * (1.0 - h_pos / PITCH_END_ALT))
    pitch = np.radians(pitch_deg)

    # Гравитация и центробежная поправка на кривизну Кербина
    r = R_K + h_pos
    g = MU / (r * r)
    a_cent = (vx * vx) / r

    # Правые части уравнений Коши
    dx = vx
    dvx = (thrust * np.cos(pitch) - drag_x) / m
    dh = vy
    dvy = (thrust * np.sin(pitch) - drag_y) / m - g + a_cent
    dm = -mdot

    return [dx, dvx, dh, dvy, dm]


def calc_rel_error(y_mod, y_ksp):
    """Относительная погрешность в % (с ограничением до 100% вблизи нуля)."""
    abs_err = np.abs(y_mod - y_ksp)
    denom = np.where(np.abs(y_ksp) >= 1.0, np.abs(y_ksp), 1.0)
    rel = (abs_err / denom) * 100.0
    return np.minimum(rel, 100.0)


def main():
    # 1. Начальные условия на стартовом столе
    y0 = [0.0, 0.0, 73.0, 0.0, M0]

    # 2. Численное решение методом Рунге-Кутта 4-5 порядка (RK45)
    t1_eval = np.linspace(0.0, T_ST1_END, 500)
    sol1 = solve_ivp(rocket_ode, [0.0, T_ST1_END], y0, args=(1,), method="RK45", t_eval=t1_eval)

    # Отделение 4 боковых блоков
    y_pause = sol1.y[:, -1].copy()
    y_pause[4] -= M_BOOSTERS_DRY
    tp_eval = np.linspace(T_ST1_END, T_ST2_START, 20)
    sol_p = solve_ivp(rocket_ode, [T_ST1_END, T_ST2_START], y_pause, args=(0,), method="RK45", t_eval=tp_eval)

    # Работа 2-й ступени (Блок А)
    y2_0 = sol_p.y[:, -1].copy()
    t2_eval = np.linspace(T_ST2_START, T_ST2_END, 600)
    sol2 = solve_ivp(rocket_ode, [T_ST2_START, T_ST2_END], y2_0, args=(2,), method="RK45", t_eval=t2_eval)

    # Объединяем массивы по времени
    t_mod = np.concatenate([sol1.t, sol_p.t[1:], sol2.t[1:]])
    x_mod = np.concatenate([sol1.y[0], sol_p.y[0, 1:], sol2.y[0, 1:]])
    vx_mod = np.concatenate([sol1.y[1], sol_p.y[1, 1:], sol2.y[1, 1:]])
    h_mod = np.concatenate([sol1.y[2], sol_p.y[2, 1:], sol2.y[2, 1:]])
    vy_mod = np.concatenate([sol1.y[3], sol_p.y[3, 1:], sol2.y[3, 1:]])
    m_mod = np.concatenate([sol1.y[4], sol_p.y[4, 1:], sol2.y[4, 1:]])

    # 3. Загрузка телеметрии из KSP
    df = pd.read_csv("vostok_flight.csv")
    ascent = df[df["Phase"].isin(["stage1", "stage2"])].copy()
    t_ksp = ascent["Time"].values

    # Интерполяция модельных значений на моменты времени из KSP для расчёта ошибок
    h_m_i = np.interp(t_ksp, t_mod, h_mod)
    vy_m_i = np.interp(t_ksp, t_mod, vy_mod)
    vx_m_i = np.interp(t_ksp, t_mod, vx_mod)
    x_m_i = np.interp(t_ksp, t_mod, x_mod)
    m_m_i = np.interp(t_ksp, t_mod, m_mod)

    # Вывод сводки погрешностей (на участке t > 30 с)
    mask = t_ksp > 30.0
    print("=== СРАВНЕНИЕ МАТМОДЕЛИ И KSP (t > 30 с) ===")
    for label, col, arr_m in [
        ("Высота (м)", "Altitude", h_m_i),
        ("Вертикальная скорость (м/с)", "VerticalSpeed", vy_m_i),
        ("Горизонтальная скорость (м/с)", "HorizontalSpeed", vx_m_i),
        ("Дальность по горизонтали (м)", "Downrange", x_m_i),
        ("Масса ракеты (кг)", "Mass", m_m_i),
    ]:
        arr_k = ascent[col].values
        rel = calc_rel_error(arr_m[mask], arr_k[mask])
        print(f"{label:32s} | KSP кон.: {arr_k[-1]:8.1f} | Модель кон.: {arr_m[-1]:8.1f} | Средняя отн. ошибка: {rel.mean():5.2f}%")

    # 4. Аналитическая проверка орбитального этапа и тормозного импульса
    orb = df[df["Phase"] == "orbit"]
    r_ap = R_K + orb["Apoapsis"].mean()
    r_pe = R_K + orb["Periapsis"].mean()
    a_orb = 0.5 * (r_ap + r_pe)
    e_orb = (r_ap - r_pe) / (r_ap + r_pe)
    T_orb = 2.0 * np.pi * np.sqrt(a_orb ** 3 / MU)
    v_pe = np.sqrt(MU * (2.0 / r_pe - 1.0 / a_orb))
    v_ap = np.sqrt(MU * (2.0 / r_ap - 1.0 / a_orb))

    print("\n=== ПРОВЕРКА ОРБИТАЛЬНОГО ЭТАПА ===")
    print(f"Период: теория = {T_orb:.2f} с ({T_orb/60:.2f} мин), KSP = {orb['Period'].mean():.2f} с")
    print(f"Эксцентриситет: теория = {e_orb:.5f}, KSP = {orb['Eccentricity'].mean():.5f}")
    print(f"Скорость в перицентре: теория = {v_pe:.2f} м/с, KSP = {orb['OrbitalSpeed'].max():.2f} м/с")
    print(f"Скорость в апоцентре:  теория = {v_ap:.2f} м/с, KSP = {orb['OrbitalSpeed'].min():.2f} м/с")

    deorb = df[df["Phase"] == "deorbit_burn"]
    m_start = deorb["Mass"].iloc[0]
    m_end = deorb["Mass"].iloc[-1]
    r_burn = R_K + deorb["Altitude"].mean()
    r_pe_new = R_K + deorb["Periapsis"].iloc[-1]
    a_new = 0.5 * (r_burn + r_pe_new)
    dv_vis_viva = np.sqrt(MU * (2.0 / r_burn - 1.0 / a_orb)) - np.sqrt(MU * (2.0 / r_burn - 1.0 / a_new))
    dv_tsiolkovsky = 345.0 * G0 * np.log(m_start / m_end)
    print(f"Тормозной импульс ТДУ-1: расчёт = {dv_vis_viva:.2f} м/с, по Циолковскому = {dv_tsiolkovsky:.2f} м/с")

    # 5. Построение и сохранение графиков
    plt.rcParams.update({"font.size": 11})

    def save_pair_plot(filename, title, ylabel, mod_full, ksp_vals, mod_interp):
        plt.figure(figsize=(9, 4.8))
        plt.plot(t_mod, mod_full, label="Математическая модель", color="#1f77b4", linewidth=2)
        plt.plot(t_ksp, ksp_vals, label="Симуляция KSP", color="#ff7f0e", linewidth=2, linestyle="--")
        plt.plot(t_ksp, np.abs(mod_interp - ksp_vals), label="Абсолютная погрешность", color="#d62728", linewidth=1.5)
        plt.axvline(T_ST1_END, color="gray", linestyle=":", linewidth=1.2, label="Отделение 1-й ступени")
        plt.title(title)
        plt.xlabel("Время, с")
        plt.ylabel(ylabel)
        plt.grid(True, alpha=0.35)
        plt.legend()
        plt.tight_layout()
        plt.savefig(filename, dpi=200)
        plt.close()

    save_pair_plot("graph_altitude.png", "Высота полёта от времени (1-я и 2-я ступени)", "Высота, м",
                   h_mod, ascent["Altitude"].values, h_m_i)
    save_pair_plot("graph_vy.png", "Вертикальная скорость от времени", "Вертикальная скорость, м/с",
                   vy_mod, ascent["VerticalSpeed"].values, vy_m_i)
    save_pair_plot("graph_vx.png", "Горизонтальная скорость от времени", "Горизонтальная скорость, м/с",
                   vx_mod, ascent["HorizontalSpeed"].values, vx_m_i)
    save_pair_plot("graph_mass.png", "Изменение массы ракеты-носителя от времени", "Масса, кг",
                   m_mod, ascent["Mass"].values, m_m_i)
    save_pair_plot("graph_downrange.png", "Горизонтальная дальность полёта от времени", "Дальность, м",
                   x_mod, ascent["Downrange"].values, x_m_i)

    # Общий график относительных погрешностей (на участке t >= 15 с)
    m15 = t_ksp >= 15.0
    plt.figure(figsize=(9, 4.8))
    plt.plot(t_ksp[m15], calc_rel_error(h_m_i[m15], ascent["Altitude"].values[m15]), label="Высота", linewidth=2)
    plt.plot(t_ksp[m15], calc_rel_error(vy_m_i[m15], ascent["VerticalSpeed"].values[m15]), label="Вертикальная скорость", linewidth=2)
    plt.plot(t_ksp[m15], calc_rel_error(vx_m_i[m15], ascent["HorizontalSpeed"].values[m15]), label="Горизонтальная скорость", linewidth=2)
    plt.plot(t_ksp[m15], calc_rel_error(m_m_i[m15], ascent["Mass"].values[m15]), label="Масса", linewidth=2)
    plt.axvline(T_ST1_END, color="gray", linestyle=":", linewidth=1.2, label="Отделение 1-й ступени")
    plt.title("Относительные погрешности математической модели (t ≥ 15 с)")
    plt.xlabel("Время, с")
    plt.ylabel("Относительная погрешность, %")
    plt.ylim(0, 35)
    plt.grid(True, alpha=0.35)
    plt.legend()
    plt.tight_layout()
    plt.savefig("graph_errors.png", dpi=200)
    plt.close()

    # Профиль полной миссии в KSP (высота и перегрузка на входе в атмосферу)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.2), sharex=False)
    ax1.plot(df["Time"] / 60.0, df["Altitude"] / 1000.0, color="#1f77b4", linewidth=2)
    ax1.axhline(70.0, color="gray", linestyle="--", linewidth=1, label="Граница атмосферы Кербина (70 км)")
    ax1.set_title("Полный профиль высоты миссии «Восток-3» в KSP (взлёт, 2 витка, посадка)")
    ax1.set_xlabel("Время полёта, мин")
    ax1.set_ylabel("Высота, км")
    ax1.grid(True, alpha=0.35)
    ax1.legend()

    reent = df[df["Phase"].isin(["reentry", "landing"])]
    ax2.plot(reent["Time"] - reent["Time"].iloc[0], reent["GForce"], color="#d62728", linewidth=2)
    ax2.set_title("Перегрузка на этапе спуска в атмосфере и посадки")
    ax2.set_xlabel("Время от входа в атмосферу, с")
    ax2.set_ylabel("Перегрузка, g")
    ax2.grid(True, alpha=0.35)

    plt.tight_layout()
    plt.savefig("graph_full_mission.png", dpi=200)
    plt.close()

    print("\nГрафики сохранены: graph_altitude.png, graph_vy.png, graph_vx.png, graph_mass.png, graph_downrange.png, graph_errors.png, graph_full_mission.png")


if __name__ == "__main__":
    main()
