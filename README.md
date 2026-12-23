# Target Tracking Assistant Cart

Автономна 4WD-платформа (`follow-v2`), яка розпізнає та плавно супроводжує зареєстрованого оператора на дистанції 1.0–1.5 м (геометрична оцінка відстані + ультразвук, пропорційне керування без «зайця», пошук у бік останнього руху по повному колу), зупиняється перед перешкодами з живим налаштуванням порогу на ESP32 v2.0.1 (10–80 см), прошивається напряму з Raspberry Pi та керується через офлайн-вебінтерфейс (AP `CART-AP` / `192.168.4.1` + QR-код).

## Залізо

- **Master:** Raspberry Pi 4 (Debian 64-bit) + CSI-камера Waveshare OV5647 (`640x480 @ 30 FPS`; стандартний OV5647 має `53.5°` HFOV, у налаштуваннях стоїть `36.0°` за одним заміром `65 см` на `1.00 м` — його треба перевірити рулеткою: `101 см` на `1.00 м` означає `53.5°`. Висота об'єктива `0.14 м`, нахил `~+20°`; рекомендовано `0…+5°`, щоб камера бачила ноги).
- **Шасі:** 4WD skid-steer, колеса `Ø105 мм`, база `29 см`, колія `22.5 см`.
- **Slave:** ESP32 DevKit V1 (30-pin), підключення по USB UART (`/dev/ttyUSB0`, `115200 baud`, відкриття без скидання `dtr=False, rts=False`).
- **Привід:** 2× L298N (2 кГц PWM) + 4× JGY-370 12V 160 RPM (4WD).
- **Датчики:** усі 4 — `HC-SR04` (5V): D1 спереду, D2 ззаду, D3 зліва, D4 справа. **Увага:** входи ESP32 не толерантні до 5V, тому на кожній лінії `ECHO` потрібен резисторний дільник `1 кОм + 2 кОм` на `GND` (на поточному стенді дільники ще не встановлені — варто додати).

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
pip install -r requirements.txt
```

Linux / macOS:

```bash
python3 -m venv venv
source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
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
   ./venv/bin/pip install -r requirements.txt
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

### Оновлення візка однією командою

```bash
cd ~/target-tracking-cart && git fetch origin fix/follow-v2-safety && git show FETCH_HEAD:tools/update_cart.sh > /tmp/update_cart.sh && bash /tmp/update_cart.sh
```

Скрипт зупиняє візок, зберігає старий стан (гілка `backup/pi-<час>`, `git stash`, `settings.json.v1.bak`), перемикає код, проганяє тести, перезапускає сервіс, прошиває ESP32, якщо прошивка старіша, і друкує підсумок із командою відкату. Якщо тести не пройшли, повертається попередній код. Триває кілька хвилин через компіляцію прошивки на Малині.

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

## Прошивка ESP32 (v2.0.1) та скрипти налаштування

Скетч лежить у [esp32_firmware/esp32_slave/esp32_slave.ino](esp32_firmware/esp32_slave/esp32_slave.ino) (`FW_VERSION = "2.0.1"`, плата `ESP32 Dev Module`). Підтримує ESP32 Arduino Core v2.x/v3.x/v4.x, живі пороги через `<CFG,stop,rel,min_pwm,accel,decel,estop,wd_ms>` (`stop` не нижче `10 см`), запит стану `<GETINFO>` / `<INFO,...>`, швидке гальмування лише на сповільненні (`slewStep`), watchdog `400 мс` і стендовий байпас `<CMD,L,R,1>` (з автоскиданням через 60 с на RPi).

### Перепрошивка ESP32 самою Raspberry Pi

```bash
./tools/flash_esp32.sh /dev/ttyUSB0
```

Скрипт компілює скетч через `arduino-cli`, на час запису зупиняє `robot-cart.service`, перевіряє відповідь `<INFO,FW=2.0.1,...>` і запускає сервіс назад. Також є кнопка «Оновити прошивку ESP32» у вкладці «Система» (працює лише в режимі `STOP`).

### Мережа без інтернету (AP-фолбек + QR-код)

```bash
sudo ./tools/setup_network.sh
```

Налаштовує пріоритет стаціонарного Wi-Fi (`50`), створює резервну точку доступу `CART-AP` (`192.168.4.1/24`, пріоритет `80`, **без** миттєвої активації, пароль вводиться інтерактивно і не потрапляє в git), hostname `cart`, єдину адресу **`http://cart.local`** (через `avahi-daemon` у Wi-Fi/хотспоті та через локальний DNS `dnsmasq-shared.d` у `CART-AP`) і перенаправлення портів `80 → 5000` через `nftables`. У вкладці «Система» відображається режим мережі та локально згенерований QR-код (без CDN). Після перемикання мережі з вебінтерфейсу попередня мережа повертається через 2 хв, якщо сторінку візка не відкрили в новій.

Щоб додати мобільні точки доступу з вищим пріоритетом (`110–120` — вище стаціонарного Wi-Fi `50`), скопіюй шаблон `tools/wifi_profiles.conf.example` у gitignored `tools/wifi_profiles.conf` (`chmod 600`) і виконай `sudo ./tools/setup_wifi_profiles.sh`.

### Захист SD-карти (Рівень 1)

```bash
sudo ./tools/setup_sd_protect.sh
```

Встановлює вузьке sudoers-правило лише для `systemctl poweroff` (кнопка «Вимкнути Малину» в UI), додає `dtoverlay=gpio-shutdown` (кнопка на `GPIO3 ↔ GND`), обмежує журнал `journald` до 32 МБ із записом раз на 15 хв (журнал останнього запуску переживає ребут) і синхронізує `robot-cart.service`.

### Опційний PIN-захист адміністративних дій

Запишіть `CART_ADMIN_PIN=...` у `/etc/default/robot-cart` (`chmod 600`) і перезапустіть сервіс. PIN потрібен для всього, що рухає візок або міняє його стан: режими `AUTO`/`MANUAL`, джойстик, калібрування, оператори, налаштування, байпас, мережа, прошивка, вимкнення. `STOP` працює завжди без PIN.

## Структура

| Файл | Опис |
| :--- | :--- |
| `app.py` | Цикл керування (30 FPS), Flask-сервер (`:5000`), REST API (`/api/network`, `/api/video_mode`, `/api/calibrate_turn/*`, `/api/esp32/flash`, `/api/system/poweroff`), PWA-маніфест і `/sw.js` |
| `config.py` | 38 персистентних параметрів (`settings.json`, одноразова міграція старих файлів із резервною копією), валідація (включно з `obstacle_stop_cm >= 10`, `camera_hfov_deg` `25..120°`), `allow_simulation="auto"` |
| `vision_tracker.py` | `Picamera2`/OpenCV/`DEMO_SIMULATOR`, `YOLOv8n-NCNN`, геометрична оцінка дистанції (`US+GROUND → US → GROUND → BBOX_FULL → WIDTH → HOLD → UNKNOWN`), `VisualYawEstimator` (`phaseCorrelate`), HSV Re-ID (`operators.json`), контроль CPU. Відлуння D1 вважається відстанню до людини, лише якщо воно узгоджується з камерою; для зупинки перед перешкодою воно діє завжди |
| `pid_controller.py` | Пропорційний регулятор швидкості в метрах (`kp_lin`/`kd_lin`, лінеаризація мертвої зони), пропорційне кермо по куту цілі (`steer_kp_deg`, `steer_lead_s`, кривизна `k_curve` без реверсу внутрішнього борту), покроковий пошук `LOOK` (до повного кола) |
| `uart_comm.py` | Протокол `<CMD>`, `<STAT>`, `<CFG>`/`<CFGACK>`, `<GETINFO>`/`<INFO>`, відкриття порту без ресету (`dtr=False, rts=False`), fail-safe `ESP_DISCONNECTED` на реальній RPi |
| `templates/`, `static/` | Web UI / PWA (3 вкладки, офлайн-банер, локальний QR `qrcode.js`, Service Worker `sw.js`, економний відеопотік `480×360`, кнопка `СТОП ≥ 56 px`, `seq` + `AbortController` у ручному режимі) |
| `esp32_firmware/esp32_slave/` | Прошивка ESP32 v2.0.1 для 2× L298N (2 кГц PWM) та 4× HC-SR04 |
| `esp32_firmware/host_test/` | Запуск справжнього скетча на ПК із симуляцією часу й датчиків |
| `tools/` | `update_cart.sh` (оновлення Малини), `follow_sim.py` (симулятор слідування), `flash_esp32.sh`, `setup_network.sh`, `setup_sd_protect.sh` |
| `test_follow.py` | Набори 13–16: захист від перешкод, дистанція до людини, заблоковані розвороти й пошук, хибні відлуння. Окремо: `python test_follow.py` |
| `test_system.py` | 16 наборів тестів: `python test_system.py` або лише потрібні, наприклад `python test_system.py 5 10`. Не чіпають справжню камеру, порт і налаштування |
