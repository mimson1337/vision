import pandas as pd
import numpy as np

# Wczytaj CSVs
deepsort_speeds = pd.read_csv('result_deepsort_full_speeds.csv')
centroid_speeds = pd.read_csv('result_centroid_full_speeds.csv')

deepsort_counts = pd.read_csv('result_deepsort_full_counts.csv')
centroid_counts = pd.read_csv('result_centroid_full_counts.csv')

print("=" * 70)
print("PORÓWNANIE TRACKERÓW: DeepSORT vs SimpleCentroid")
print("=" * 70)

print("\n📊 LICZBA POJAZDÓW")
print("-" * 70)
print(f"{'Klasa':<15} {'DeepSORT':<15} {'Centroid':<15} {'Różnica':<15}")
print("-" * 70)

for idx, row in deepsort_counts.iterrows():
    vehicle_class = row['class']
    ds_count = row['count']
    c_count = centroid_counts[centroid_counts['class'] == vehicle_class]['count'].values
    c_count = c_count[0] if len(c_count) > 0 else 0
    diff = ds_count - c_count
    sign = "+" if diff > 0 else ""
    print(f"{vehicle_class:<15} {ds_count:<15} {c_count:<15} {sign}{diff:<15}")

ds_total = deepsort_counts['count'].sum()
c_total = centroid_counts['count'].sum()
print("-" * 70)
print(f"{'RAZEM':<15} {ds_total:<15} {c_total:<15} {ds_total - c_total:<15}")

print("\n🚗 STATYSTYKI PRĘDKOŚCI (tylko 'car')")
print("-" * 70)
ds_car_speeds = deepsort_speeds[deepsort_speeds['vehicle_class'] == 'car']['speed_km_h'].dropna()
c_car_speeds = centroid_speeds[centroid_speeds['vehicle_class'] == 'car']['speed_km_h'].dropna()

stats = {
    'Średnia (km/h)': (ds_car_speeds.mean(), c_car_speeds.mean()),
    'Mediana (km/h)': (ds_car_speeds.median(), c_car_speeds.median()),
    'Std Dev': (ds_car_speeds.std(), c_car_speeds.std()),
    'Min (km/h)': (ds_car_speeds.min(), c_car_speeds.min()),
    'Max (km/h)': (ds_car_speeds.max(), c_car_speeds.max()),
    'Liczba pomiarów': (len(ds_car_speeds), len(c_car_speeds)),
}

print(f"{'Metryka':<20} {'DeepSORT':<20} {'Centroid':<20} {'Zmiana':<15}")
print("-" * 70)
for metric, (ds_val, c_val) in stats.items():
    if metric == 'Liczba pomiarów':
        diff = ds_val - c_val
        print(f"{metric:<20} {ds_val:<20.0f} {c_val:<20.0f} {diff:+.0f}")
    else:
        diff = ((ds_val - c_val) / c_val * 100) if c_val != 0 else 0
        print(f"{metric:<20} {ds_val:<20.2f} {c_val:<20.2f} {diff:+.1f}%")

print("\n⏱️ WYDAJNOŚĆ")
print("-" * 70)
print(f"DeepSORT:  4.3 FPS (388.0s)")
print(f"Centroid:  5.7 FPS (292.3s)")
print(f"Opóźnienie: {(1/4.3 - 1/5.7)*1000:.1f}ms na frame")

print("\n🎯 WNIOSKI")
print("-" * 70)

# Analiza duplikatów i quality
print(f"DeepSORT - Pomiary/Pojazdy (cars): {4248/23:.1f} (wyższa = więcej duplikatów)")
print(f"Centroid - Pomiary/Pojazdy (cars): {3937/23:.1f}")
diff_ratio = (4248/23) - (3937/23)
if diff_ratio > 0:
    print(f"  → DeepSORT ma {diff_ratio:.1f} więcej pomiarów/pojazd (gorsza ścieżka)")
else:
    print(f"  → DeepSORT ma {abs(diff_ratio):.1f} mniej pomiarów/pojazd (lepsza ścieżka)")

# Accuracy
ds_buses = deepsort_counts[deepsort_counts['class'] == 'bus']['count'].values[0]
c_buses = centroid_counts[centroid_counts['class'] == 'bus']['count'].values[0]
print(f"\nBusy: DeepSORT={ds_buses}, Centroid={c_buses} (różnica={ds_buses - c_buses})")
print(f"  → Centroid liczy więcej busów (+{c_buses - ds_buses}) = więcej false positives")

print("\n" + "=" * 70)
