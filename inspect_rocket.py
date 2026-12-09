import krpc

conn = krpc.connect(name='Vostok Inspect')
vessel = conn.space_center.active_vessel

print(f"Корабль: {vessel.name}")
print(f"Стартовая масса: {vessel.mass:.1f} кг | Сухая масса: {vessel.dry_mass:.1f} кг")
print(f"Текущая ступень (control.current_stage): {vessel.control.current_stage}")
print("-" * 60)

print("ДВИГАТЕЛИ:")
for e in vessel.parts.engines:
    p = e.part
    print(
        f"  stage={p.stage} | decouple={p.decouple_stage} | "
        f"title='{p.title}' | max_thrust={e.max_thrust/1000:.1f} кН | "
        f"vac_thrust={e.max_vacuum_thrust/1000:.1f} кН | "
        f"isp_asl={e.kerbin_sea_level_specific_impulse:.0f} с | "
        f"isp_vac={e.vacuum_specific_impulse:.0f} с"
    )

print("-" * 60)
print("МАССЫ И ТОПЛИВО ПО СТУПЕНЯМ ОТДЕЛЕНИЯ (decouple_stage):")
stages = sorted({p.decouple_stage for p in vessel.parts.all}, reverse=True)
for st in stages:
    parts_st = [p for p in vessel.parts.all if p.decouple_stage == st]
    wet = sum(p.mass for p in parts_st)
    dry = sum(p.dry_mass for p in parts_st)
    fuel = wet - dry
    print(f"  decouple_stage={st:2d} | деталей={len(parts_st):2d} | полная={wet:8.1f} кг | сухая={dry:8.1f} кг | топливо={fuel:8.1f} кг")