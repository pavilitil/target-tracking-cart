# 🤖 Target Tracking Assistant Cart (Роботизований візок-помічник)

Автономна мобільна 4WD-платформа, яка розпізнає та супроводжує конкретного власника на дистанції **1.0–1.5 м**, перевозить вантаж **5–10 кг**, має круговий **360° захист від перешкод (< 35 см)** та керується з браузера смартфона або ноутбука.

---

## 💻 Швидкий запуск на ноутбуці (Windows / Linux / macOS — для розробки й тестів)

Для розробки, верстки Web UI та тестування логіки **не потрібні** ні Raspberry Pi, ні ESP32, ні CSI-камера:
- Якщо веб-камера ноутбука підключена — система автоматично візьме її (`OPENCV`), інакше запустить вбудований **`DEMO_SIMULATOR`** із рухомою моделлю людини.
- Якщо ESP32 не підключено по USB — UART автоматично переходить у **`SIM MODE`** із віртуальними 360° датчиками.

### 1. Клонування репозиторію
```bash
git clone https://github.com/pavilitil/target-tracking-cart.git
cd target-tracking-cart
```

### 2. Створення `venv` і встановлення залежностей

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# CPU-версія PyTorch (не качає зайві 3+ ГБ CUDA, якщо немає NVIDIA GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt ncnn
```

**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt ncnn
```

### 3. Перевірка (8 наборів автотестів) і запуск сервера
```bash
# Автотести (ПІД, 360° захист, FUSED_US, обхід кутів, розворот 180°, Re-ID, UART, API)
python test_system.py

# Запуск веб-сервера
python app.py
```

Відкрийте у браузері: **http://127.0.0.1:5000**

> **Гарячі клавіші на ноутбуці (у режимі «Ручний»):** `W A S D` або стрілки — керування, `Пробіл` — миттєвий **СТОП**.

---

## 🍓 Запуск з нуля на Raspberry Pi 4 (64-bit, CSI-камера OV5647)

### 1. Системні пакети та права на USB/камеру
```bash
sudo apt update
sudo apt install -y python3-picamera2 rpicam-apps python3-venv python3-pip git libopenblas-dev libgl1
sudo usermod -aG dialout,video "$USER"
```

### 2. Увімкнення драйвера CSI-камери Waveshare OV5647
```bash
cd /home/pi/target-tracking-cart
chmod +x enable_camera.sh run.sh
sudo ./enable_camera.sh
sudo reboot
```
Після перезавантаження перевірте, що камера визначена:
```bash
rpicam-hello --list-cameras
```

### 3. Віртуальне середовище (`--system-site-packages` обов'язково для `picamera2`!)
```bash
cd /home/pi/target-tracking-cart
python3 -m venv --system-site-packages venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
./venv/bin/pip install -r requirements.txt ncnn
```
*(Або просто запустіть `./run.sh` — скрипт автоматично виконає ці кроки при першому запуску.)*

### 4. Експорт моделі YOLOv8n у швидкий формат NCNN (для ARM64)
```bash
cd /home/pi/target-tracking-cart
mkdir -p models
./venv/bin/python -c "from ultralytics import YOLO; m = YOLO('models/yolov8n.pt'); m.export(format='ncnn', imgsz=320)"
```

### 5. Перевірка та запуск
```bash
./venv/bin/python test_system.py
./run.sh
```
Веб-інтерфейс доступний з будь-якого телефону/ноутбука в тій же Wi-Fi мережі:
**`http://<IP_Raspberry_Pi>:5000`** *(дізнатися IP на RPi: `hostname -I`)*.

### 6. (Опціонально) Автозапуск після ввімкнення живлення (`systemd`)
```bash
sudo cp /home/pi/target-tracking-cart/robot-cart.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now robot-cart.service
# Перевірити статус / логи:
sudo systemctl status robot-cart.service
```

---

## 🔌 Прошивка ESP32 та схема підключення

- **Прошивка Slave (Arduino IDE / PlatformIO):** [`esp32_firmware/esp32_slave/esp32_slave.ino`](esp32_firmware/esp32_slave/esp32_slave.ino)
  - Плата: `ESP32 Dev Module` (DevKit V1 30-pin), порт USB `/dev/ttyUSB0` @ `115200 baud`.
  - Привід: **2× L298N (2 кГц PWM)** + **4× JGY-370 12V 160 RPM (4WD)**.
  - Датчики 360°: **D1 Перед (`US-025A`, 3.3V)**, **D2 Зад (`HC-SR04`)**, **D3 Ліво (`HC-SR04`)**, **D4 Право (`HC-SR04`)**.
  - Апаратні захисти: блокування вперед (`D1 < 35 см`), блокування назад (`D2 < 35 см`), Watchdog `400 мс`, стендовий байпас `<CMD,L,R,1>`.
- **Детальна розпіновка:** [`PINOUT.md`](PINOUT.md)
- **Інженерні правила живлення/GPIO/терміки RPi4:** [`RPI4_DATASHEET_RULES.md`](RPI4_DATASHEET_RULES.md)

---

## 🗂️ Огляд структури коду (що де лежить)

| Файл | Призначення |
| :--- | :--- |
| `app.py` | Головний цикл керування (30 FPS) + Flask сервер (`:5000`), REST API та PWA `/manifest.json` |
| `config.py` | Усі **31 налаштувань** системи (`settings.json`), валідація та скидання до заводських |
| `vision_tracker.py` | Камера (`Picamera2`/`OpenCV`/`DEMO`), `YOLOv8n-NCNN`, Alpha-Beta фільтр, 360° Re-ID сканер (`operators.json`), Thermal Guard (`SLEEP_IDLE`/`ECO_IDLE`) |
| `pid_controller.py` | Dual PID (курс + дистанція), Sensor Fusion (`FUSED_US`), обхід кутів (`PASS_CORNER`), авто-розворот 180° (`SEARCH_PIVOT`), 360° захист |
| `uart_comm.py` | Обмін із ESP32 `<CMD,L,R[,1]>` / `<STAT,D1,D2,D3,D4,STATE>`, швидкий `STOP < 10 мс`, автоперепідключення |
| `templates/index.html`, `static/` | 3-вкладковий темний Web UI («Пульт / Датчики / Система»), 360° радар, джойстик/кнопки/`WASD`, 31 параметр і діагностика |
| `test_system.py` | 8 наборів автотестів — запускайте після будь-яких змін! |
