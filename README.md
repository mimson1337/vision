# Intelligent Traffic System (ITS) - Vehicle Detection & Tracking

**Projekt: Wizja Komputerowa (Computer Vision)**  
**Autorzy: Inteligentny System Detekcji Pojazdów**  
**Status: Prezentacja 1-3 (Kompletny system)**

---

## 📋 Spis treści

1. [Przegląd systemu](#przegląd-systemu)
2. [Instalacja](#instalacja)
3. [Użytkowanie](#użytkowanie)
4. [Architektura](#architektura)
5. [Ograniczenia i przyszłe ulepszenia](#ograniczenia-i-przyszłe-ulepszenia)
6. [Wkład własny](#wkład-własny)

---

## 🚗 Przegląd systemu

Kompletny system do analizy ruchu drogowego w nagraniach wideo, obejmujący:

### Główne komponenty:

| Komponent | Opis | Metoda |
|-----------|------|--------|
| **Detekcja** | Identyfikacja pojazdów w każdej klatce | YOLOv8 (ultralytics) |
| **Śledzenie** | Przypisywanie unikatowych ID pojazdów | SimpleCentroidTracker (modularny) |
| **Stabilizacja klasy** | Redukcja szumu klasyfikacji | Głosowanie w oknie czasowym |
| **Estymacja prędkości** | Pomiar ruchu pojazdu | Optical Flow (Farneback) |
| **Zliczanie** | Liczenie pojazdów na linii wirtualnej | Detektowanie przecięcia |
| **Wizualizacja** | Rysowanie anotacji na wideo | OpenCV + custom overlays |
| **Eksport** | Zapis danych do CSV | Per-frame + statistics |

### Obsługiwane klasy pojazdów:

- 🚲 `bicycle` (rower)
- 🏍️ `motorcycle` (motocykl)
- 🚙 `car` (samochód osobowy)
- 🚐 `van` (van/ciężarówka osobowa)
- 🚌 `bus` (autobus)
- 🚚 `truck` (ciężarówka)

---

## 📦 Instalacja

### Wymagania:
- Python 3.8+
- Procesor: CPU (4+ rdzenie) lub GPU (CUDA)
- Pamięć: 4+ GB RAM

### Krok 1: Klonowanie i setup

```bash
cd /home/wiktor-kowalczyk/PycharmProjects/vision
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# lub: .venv\Scripts\activate  # Windows
```

### Krok 2: Instalacja zależności

```bash
pip install opencv-python numpy pandas ultralytics
```

### Krok 3: Pobieranie modelu YOLOv8

```bash
# Model zostanie automatycznie pobrany przy pierwszym uruchomieniu
# Lub ręcznie:
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```

---

## 🎯 Użytkowanie

### Przykład 1: Podstawowe użycie (CPU)

```bash
python vision.py --video traffic.mp4 --output result.mp4
```

### Przykład 2: Tylko samochody i autobusy

```bash
python vision.py \
    --video traffic.mp4 \
    --output result.mp4 \
    --classes_keep car,bus \
    --conf 0.5
```

### Przykład 3: Zliczanie pojazdów na linii

```bash
python vision.py \
    --video traffic.mp4 \
    --output result.mp4 \
    --count_line 400 \
    --count_direction down
```

### Przykład 4: Pełna analiza z km/h

```bash
python vision.py \
    --video traffic.mp4 \
    --output result.mp4 \
    --save_csv \
    --ppm 15 \
    --count_line 400 \
    --show_flow_for car \
    --class_smooth_window 5
```

### Dostępne argumenty CLI

```
DETECTION & FILTERING:
  --video INPUT.mp4           Ścieżka do wideo wejściowego (WYMAGANE)
  --output OUTPUT.mp4         Ścieżka do wideo wyjściowego (default: output.mp4)
  --model yolov8n.pt          Model YOLOv8 (default: yolov8n.pt)
  --device cpu|cuda           Urządzenie obliczeniowe (default: cpu)
  --conf 0.45                 Próg ufności detekcji (0.0-1.0, default: 0.45)
  --imgsz 416                 Rozmiar obrazu dla YOLO (default: 416)
  --min_area 100              Min. pole bounding box (default: 100 px²)
  --classes_keep car,bus      Klasy do przetwarzania (default: wszystkie)
  --roi x1,y1,x2,y2           Region zainteresowania (default: cały obraz)

TRACKING:
  --max_lost 30               Max klatek bez detektowanego obiektu (default: 30)
  --match_distance 50         Max dystans centroidu do matching (default: 50 px)

OPTICAL FLOW & SPEED:
  --ppm 15.0                  Piksele na metr (dla km/h) (default: None)
  --fps_override 25.0         Przesłonięcie FPS z metadanych (default: z pliku)
  --speed_smooth_window 5     Okno wygładzania prędkości (default: 5 klatek)

CLASS SMOOTHING:
  --class_smooth_window 5     Okno głosowania klasy (default: 5 klatek)

COUNTING:
  --count_line 400            Linia wirtualna do zliczania (Y-koordinata)
  --count_direction up|down   Kierunek przecinania (default: down)

VISUALIZATION:
  --show                      Podgląd na żywo (wolnieje przetwarzanie)
  --show_flow_for car         Wizualizuj optical flow dla klasy

I/O:
  --save_csv                  Eksportuj dane do CSV
  --skip_frames 1             Przetwarzaj co N-tą klatkę (default: 1)
  --max_frames 100            Maksymalnie klatek do przetworzenia (testing)
  --start_frame 0             Pierwsza klatkę do przetwarzania (default: 0)
```

---

## 🏗️ Architektura

### Diagram modułów

```
┌─────────────────────────────────────────────────────────┐
│               MAIN PROCESSING LOOP                      │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  ┌──────────────┐    ┌──────────────┐                  │
│  │  YOLOv8Detector  │ → │ DetectionFilter  │              │
│  └──────────────┘    └──────────────┘                  │
│         ↓                     ↓                         │
│    Raw              Filtered Detections                │
│  Detections              (bbox, class)                 │
│                                                         │
│         ↓                                               │
│  ┌──────────────────┐                                   │
│  │ SimpleCentroidTracker                               │
│  │ (matching via distance)                             │
│  └──────────────────┘                                   │
│         ↓                                               │
│    Track IDs + Centroids                               │
│                                                         │
│  ┌──────────────┐  ┌─────────────────┐                 │
│  │ OpticalFlow  │  │ ClassSmoothing  │                 │
│  │   Analyzer   │  │   (voting)      │                 │
│  └──────────────┘  └─────────────────┘                 │
│         ↓                   ↓                           │
│    Velocity         Stable Class                        │
│  (px/frame, m/s, km/h)   Per ID                        │
│                                                         │
│         ↓                                               │
│  ┌──────────────────┐                                   │
│  │ VehicleCounter   │                                   │
│  │ (line crossing)  │                                   │
│  └──────────────────┘                                   │
│         ↓                                               │
│    Counts Per Class                                     │
│    + CSV logging                                        │
│                                                         │
│         ↓                                               │
│  ┌──────────────────────────────────┐                   │
│  │ Visualization                    │                   │
│  │ (bboxes, IDs, speeds, counts)    │                   │
│  └──────────────────────────────────┘                   │
│         ↓                                               │
│    Output MP4 Video                                     │
└─────────────────────────────────────────────────────────┘
```

### Klasy i moduły

#### 1. **Detection** (`Detection` dataclass)
- Reprezentacja pojedynczej detekcji z YOLO
- Pola: bbox, confidence, class_name, class_id

#### 2. **VehicleTrack** (`VehicleTrack` dataclass)
- Trwała ścieżka pojazdu w całym wideo
- Przechowuje: ID, bounding box, historię klasy, prędkość, stan zliczania

#### 3. **YOLOv8Detector**
- Wrapper wokół modelu YOLOv8 z ultralytics
- Dostarcza: `detect(frame)` → Lista Detection

#### 4. **DetectionFilter**
- Post-processing detekcji
- Filtry: confidence, classes, area, ROI

#### 5. **SimpleCentroidTracker**
- Prosty tracker oparty na centroidach
- Matching: minimalna odległość euklidesowa
- **Modularny design**: łatwo zastąpić DeepSORT

#### 6. **OpticalFlowAnalyzer**
- Farneback optical flow (OpenCV)
- Analiza ruchu wewnątrz bounding box
- Konwersja: px/frame → m/s → km/h

#### 7. **ClassSmoothing**
- Stabilizacja klasy przez głosowanie
- Okno czasowe N ostatnich detekcji
- Zmniejsza jitter: car → truck → car

#### 8. **VehicleCounter**
- Zliczanie pojazdów na linii wirtualnej
- Detektuje przecięcie: above → below (lub vice versa)
- Statystyka per klasa

#### 9. **Visualization**
- Rysowanie anotacji (bboxes, IDs, prędkości)
- Panel statystyk (liczniki, FPS)
- Opcjonalna wizualizacja optical flow

---

## 🔧 Modułowy design

### Łatwa integracja DeepSORT

Aby zastąpić SimpleCentroidTracker na DeepSORT:

1. Zainstaluj: `pip install deep-sort-realtime`

2. Utwórz wrappper:

```python
class DeepSORTTracker:
    def __init__(self, max_lost=30):
        from deep_sort_realtime.deepsort import DeepSort
        self.deepsort = DeepSort(max_age=max_lost)
    
    def update(self, detections):
        # detections: List[Detection]
        # Konwertuj do formatu DeepSORT
        # Zwróć: {track_id: centroid}
        ...
```

3. Zmień w `main()`:

```python
# tracker = SimpleCentroidTracker(...)  # Stare
tracker = DeepSORTTracker(...)         # Nowe
```

---

## 📊 Wyjście i eksport

### Output MP4

Video zawiera:
- Bounding boxy (kolorowe per klasa)
- Track ID + stabilizowana klasa
- Prędkość (km/h lub px/frame)
- Liczniki pojazdów (dolny lewy róg)
- Wirtualna linia (opcjonalnie)
- Wektory optical flow (opcjonalnie)

### CSV Export

#### `*_speeds.csv` (per-frame)
```
frame,track_id,class_raw,class_stable,x1,y1,x2,y2,bbox_width,bbox_height,
flow_magnitude,flow_angle,velocity_px_per_frame,velocity_m_per_s,
velocity_km_per_h,smoothed_velocity,crossed_line
```

#### `*_counts.csv` (summary)
```
class,count,percentage
bicycle,2,3.33
car,45,75.0
bus,10,16.67
truck,3,5.0
...
```

---

## ⚙️ Kalibracja

### Estymacja PPM (pixels per meter)

```bash
# Metoda 1: Zmierz fizyczną odległość na ekranie
# np. rzeczywisty pas ruchu = 3.5 m = 52 piksele w kamerze
# PPM = 52 / 3.5 ≈ 14.86

python vision.py --video traffic.mp4 --ppm 15 --save_csv

# Metoda 2: Kalibracja na podstawie znanych objektów
# (samochód ≈ 1.8m szerokości)
```

### FPS

```bash
# Jeśli metadane wideo są błędne:
python vision.py --video traffic.mp4 --fps_override 30
```

---

## 🔍 Ograniczenia i przyszłe ulepszenia

### Obecne ograniczenia

| Problem | Przyczyna | Wpływ |
|---------|-----------|-------|
| Optical flow < perspektywą | Ruch tła nie usuwany | Prędkość przeszacowana na dalekich obiektach |
| Single tracker | SimpleCentroidTracker | Błędy przy dużej gęstości (>20 obj/frame) |
| Brak homografii | 2D do 3D | Zmienliwa skala PPM z dystansem |
| CPU przetwarzanie | Brak GPU | ~5-10 FPS (vs 30 FPS z GPU) |
| Brak feature matchingu | Centroid-only | Wrażliwość na szybkie zmiany kierunku |

### Przyszłe ulepszenia

#### 🔴 Priorytet 1 (Krótkoterminowe)
- [x] DeepSORT wrapper (modularny design)
- [ ] Background subtraction (przed optical flow)
- [ ] Confidence-weighted class voting
- [ ] Multi-line counting zones

#### 🟡 Priorytet 2 (Średnioterminowe)
- [ ] Camera calibration module (automatyczne PPM)
- [ ] Homography transformation (perspektywa 3D)
- [ ] Anomaly detection (speeding, wrong direction)
- [ ] Multi-camera trajectory linking

#### 🟢 Priorytet 3 (Długoterminowe)
- [ ] Deep learning speed regression
- [ ] Real-time GPU inference (FPS optimization)
- [ ] Web dashboard (live monitoring)
- [ ] Distributed processing (multiple cameras)

---

## 🧪 Testowanie

### Test 1: Detekcja

```bash
python vision.py \
    --video test_video.mp4 \
    --max_frames 10 \
    --save_csv \
    --show
```

### Test 2: Tracking stabilność

```bash
python vision.py \
    --video test_video.mp4 \
    --max_frames 50 \
    --class_smooth_window 10 \
    --speed_smooth_window 10
```

### Test 3: Counting accuracy

```bash
python vision.py \
    --video test_video.mp4 \
    --count_line 300 \
    --count_direction down \
    --save_csv
# Sprawdź: *_counts.csv vs manual count
```

---

## 📚 Wkład własny

### Komponenty opracowane od zera

1. **Modularny design**
   - Separation of concerns: Detection → Filtering → Tracking → Analysis
   - Interfejsy (protokoły) dla swobodnej zamiany komponentów
   - Łatwe testowanie każdego modułu

2. **Optical Flow Integration**
   - Farneback flow analyzer z per-bbox statystykami
   - Konwersja: piksele → prędkość fizyczna
   - Wygładzanie temporalne (deque-based)

3. **Class Stabilization**
   - Voting-based smoothing (redukcja szumu klasyfikacji)
   - Historia per track ID
   - Konfigurowalne okno czasowe

4. **Comprehensive Tracking**
   - SimpleCentroidTracker z dystansem Euklidesowym
   - Wygasanie obektów (max_lost)
   - VehicleTrack dataclass z pełną historią

5. **Production-Quality Visualization**
   - Color-coded bounding boxes per klasa
   - Statistics panel (liczniki, progress bar)
   - Opcjonalna wizualizacja optical flow

6. **CSV Export & Statistics**
   - Per-frame detailed logs
   - Summary per klasa (count, percentage)
   - Łatwa integracja z Pandas/Excel

### Wykorzystane biblioteki (istniejące)

- **YOLOv8** (Ultralytics): Detekcja
- **OpenCV**: Video I/O, optical flow, rysowanie
- **NumPy**: Operacje numeryczne
- **Pandas**: CSV export

---

## 📝 Referencje

### Artykuły naukowe

- Farneback, G. (2003). "Two-Frame Motion Estimation Based on Polynomial Expansion"
- Redmon, J., & Farhadi, A. (2018). "YOLOv3: An Incremental Improvement"
- Bewley, A., et al. (2016). "Simple Online and Realtime Tracking" (SORT)

### Dokumentacja

- [Ultralytics YOLOv8](https://docs.ultralytics.com/)
- [OpenCV Optical Flow](https://docs.opencv.org/master/d7/d8b/tutorial_py_lucas_kanade.html)
- [Deep SORT](https://github.com/nwojke/deep_sort)

---

## 🤝 Kontakt i wsparcie

W razie pytań dotyczących kodu:
- Sprawdź dokumentację w komentarzach klasy
- Uruchom z `--help` aby zobaczyć wszystkie opcje
- Testuj na małych fragmentach (`--max_frames 50`)

---

**Projekt zakończony: 14 stycznia 2026**  
**Status: Gotowy do prezentacji 3**
