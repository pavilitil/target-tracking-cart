# Target Tracking Assistant Cart

Автономна 4WD-платформа, яка розпізнає та супроводжує зареєстрованого оператора на дистанції 1.0–1.5 м, перевозить вантаж 5–10 кг, зупиняється перед перешкодами (< 35 см) та керується через браузер з телефону чи ноутбука.

## Залізо

- **Master:** Raspberry Pi 4 (Debian 64-bit) + CSI-камера Waveshare OV5647 (`640x480 @ 30 FPS`; кут огляду в конфігу `60.6°` не підтверджений даташитом — стандартний OV5647 має ~53.5° по горизонталі).
- **Slave:** ESP32 DevKit V1 (30-pin), підключення по USB UART (`/dev/ttyUSB0`, `115200 baud`).
- **Привід:** 2× L298N (2 кГц PWM) + 4× JGY-370 12V 160 RPM (4WD).
- **Датчики:** 4× `HC-SR04` — D1 спереду, D2 ззаду, D3 зліва, D4 справа.

Детальна розпіновка й обмеження живлення/GPIO — у [PINOUT.md](PINOUT.md).

## Запуск на ноутбуці (розробка й тести)

Працює без Raspberry Pi, ESP32 та CSI-камери: якщо є вебкамера, бере її через OpenCV, інакше вмикає `DEMO_SIMULATOR`. Без підключеного ESP32 UART-модуль переходить у режим симуляції.

```bash
git clone https://github.com/pavilitil/target-tracking-cart.git
cd target-tracking-cart
```

Windows (PowerShell):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt ncnn
```

Linux / macOS:

```bash
python3 -m venv venv
source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt ncnn
```

Тести та запуск:

```bash
python test_system.py
python app.py
```

Інтерфейс піднімається на `http://127.0.0.1:5000`. У ручному режимі працює керування з `WASD` / стрілок, `Space` — зупинка.

## Запуск на Raspberry Pi 4

1. Встановити системні пакети й додати користувача в групи `dialout` і `video`:

   ```bash
   sudo apt update
   sudo apt install -y python3-picamera2 rpicam-apps python3-venv python3-pip git libopenblas-dev libgl1
   sudo usermod -aG dialout,video "$USER"
   ```

2. Увімкнути CSI-камеру OV5647 та перезавантажити плату:

   ```bash
   cd /home/pi/target-tracking-cart
   chmod +x enable_camera.sh run.sh
   sudo ./enable_camera.sh
   sudo reboot
   ```

   Перевірка після перезавантаження: `rpicam-hello --list-cameras`.

3. Створити `venv` із `--system-site-packages` (потрібно для `picamera2`) — або просто запустити `./run.sh`, який зробить це сам при першому старті:

   ```bash
   python3 -m venv --system-site-packages venv
   ./venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   ./venv/bin/pip install -r requirements.txt ncnn
   ```

4. Експортувати `YOLOv8n` у формат NCNN під ARM64:

   ```bash
   mkdir -p models
   ./venv/bin/python -c "from ultralytics import YOLO; YOLO('models/yolov8n.pt').export(format='ncnn', imgsz=320)"
   ```

5. Прогнати тести й запустити сервер:

   ```bash
   ./venv/bin/python test_system.py
   ./run.sh
   ```

   Web UI доступний у локальній мережі за адресою `http://<IP_RPi>:5000` (IP можна подивитися через `hostname -I`).

### Автозапуск через systemd

```bash
sudo cp /home/pi/target-tracking-cart/robot-cart.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now robot-cart.service
```

## Підключення по SSH

SSH-сервер можна увімкнути одразу під час запису SD-карти в Raspberry Pi Imager (*Services → Enable SSH*) або на самій платі:

```bash
sudo systemctl enable --now ssh
```

Підключення з ПК чи ноутбука в тій самій мережі (Windows PowerShell, Linux, macOS):

```bash
ssh pi@pi.local
```

Якщо `.local` (mDNS) не резолвиться в мережі, дізнайся IP на Raspberry Pi командою `hostname -I` (або в таблиці клієнтів роутера) і підключайся за адресою:

```bash
ssh pi@<IP_RPi>
```

### Вхід за SSH-ключем (без пароля)

Linux / macOS:

```bash
ssh-keygen -t ed25519
ssh-copy-id pi@pi.local
```

Windows (PowerShell):

```powershell
ssh-keygen -t ed25519
type $env:USERPROFILE\.ssh\id_ed25519.pub | ssh pi@pi.local "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"
```

### Remote SSH в IDE та тунель для Web UI

- **VS Code (Remote - SSH):** підключитися до `pi@pi.local` (або `pi@<IP_RPi>`) і відкрити папку `/home/pi/target-tracking-cart`.
- **SSH-тунель до Web UI** (якщо прямий доступ до `:5000` обмежений):
  ```bash
  ssh -L 5000:127.0.0.1:5000 pi@pi.local
  ```
  Після підключення інтерфейс доступний локально на `http://127.0.0.1:5000`.
- **Керування сервісом по SSH:**
  ```bash
  sudo systemctl status robot-cart.service
  journalctl -u robot-cart.service -f
  sudo systemctl restart robot-cart.service
  ```

## Прошивка ESP32

Скетч лежить у [esp32_firmware/esp32_slave/esp32_slave.ino](esp32_firmware/esp32_slave/esp32_slave.ino) (плата `ESP32 Dev Module`). Підтримує ESP32 Arduino Core v2.x і v3.x, блокування руху вперед/назад при дистанції `<= 35 см` (гістерезис до `42 см`), watchdog `400 мс` і стендовий байпас `<CMD,L,R,1>`.

## Структура

| Файл | Опис |
| :--- | :--- |
| `app.py` | Цикл керування (30 FPS), Flask-сервер (`:5000`), REST API та PWA-маніфест |
| `config.py` | 31 параметр системи, збереження в `settings.json`, валідація та скидання |
| `vision_tracker.py` | Захоплення відео (`Picamera2` / OpenCV / `DEMO_SIMULATOR`), `YOLOv8n-NCNN`, Alpha-Beta фільтр, HSV Re-ID (`operators.json`), контроль нагріву CPU |
| `pid_controller.py` | Два ПІД-регулятори (курс і дистанція), `FUSED_US`, обхід кутів (`PASS_CORNER`), розворот пошуку (`SEARCH_PIVOT`), блокування руху по датчиках |
| `uart_comm.py` | Протокол `<CMD,L,R[,1]>` / `<STAT,D1,D2,D3,D4,STATE>`, пріоритетний `STOP`, автоперепідключення |
| `templates/`, `static/` | Web UI / PWA з трьома вкладками (пульт, датчики, система), радаром, джойстиком і діагностикою |
| `esp32_firmware/esp32_slave/` | Прошивка ESP32 для L298N (2 кГц PWM) та ультразвукових датчиків |
| `test_system.py` | Набір юніт- та API-тестів |
