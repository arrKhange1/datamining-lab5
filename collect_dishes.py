"""
Сбор «упоминаний блюд по городам».

В реальной лабе это был бы обход сайтов по запросам вроде «блюда Казани».
Здесь собираем ту же структуру из подготовленного корпуса data/city_dishes.json
и при желании можно пересчитать нормализованные частоты.
"""

import argparse
import json
from pathlib import Path

DATA_PATH = Path("data/city_dishes.json")


def rebuild_norm(path=DATA_PATH):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for city in data["cities"]:
        n_sites = data["sites_per_city"][city]
        for dish in data["dishes"]:
            mentions = data["mentions"][city][dish]
            data["norm_freq"][city][dish] = round(mentions / n_sites, 4) if n_sites else 0.0
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"пересчитал norm_freq для {len(data['cities'])} городов")
    return data


def summary(path=DATA_PATH):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    print("города:", ", ".join(data["cities"]))
    print("блюд в словаре:", len(data["dishes"]))
    for city in data["cities"]:
        # топ-3 блюда города
        items = sorted(data["norm_freq"][city].items(), key=lambda x: -x[1])[:3]
        top = ", ".join(f"{d}={v:.2f}" for d, v in items)
        print(f"  {city}: сайтов={data['sites_per_city'][city]}; топ: {top}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DATA_PATH))
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    if args.rebuild:
        rebuild_norm(args.data)
    summary(args.data)


if __name__ == "__main__":
    main()
