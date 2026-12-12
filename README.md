# RoomWatch

Counts people in a room with a USB camera and raises an alarm when more than a set number
(default 5) are present. Built for the NVIDIA Jetson Orin Nano Super (JetPack 6.x).

- **Detection:** YOLO26 nano person detector, accelerated with TensorRT on the Jetson, plus
  ByteTrack tracking so each person keeps a stable ID.
- **Stable alarm:** the count is smoothed over 1 s and must stay over the limit for 3 s before
  the alarm starts, and stay under it for 5 s before it clears, so one bad frame never triggers it.
- **Alarm outputs:** the dashboard turns red and shows OVER CAPACITY, a photo is saved, the
  event is logged, and an optional buzzer on a GPIO pin beeps.
- **Temperatures:** with a Topdon TC001 thermal camera plugged in, each person's head temperature
  is shown on the video and the dashboard, and anyone at or above 38 °C is logged.
- **Dashboard:** live annotated video, count, status and recent events at `http://<jetson-ip>:8080`,
  usable from any phone or PC on the same network. Optional password.
- **Logs:** `data/events.csv` (every alarm, clear, high temperature and camera dropout),
  `data/counts.csv` (per-minute people count and highest person temperature), `data/snapshots/` (photo at each alarm).

## Install on the Jetson

1. Copy this folder to the Jetson (USB stick, or the zip).
2. Open the folder, right-click `install.sh` and choose **Run as a Program**, or open a terminal
   there and run:

   ```bash
   bash install.sh
   ```

3. Answer the three optional questions (room name, people limit, dashboard password), or just
   press Enter for each. Use `bash install.sh --yes` to skip the questions entirely.

The installer takes 15–30 minutes and needs internet. It installs system packages and PyTorch for
Jetson, downloads the model, builds the TensorRT engine, installs a service that starts at boot and
restarts on failure, and puts a **RoomWatch Dashboard** shortcut on the desktop.

Running it again updates the program and keeps your settings and data.

## Everyday use

| Command | What it does |
|---|---|
| `roomwatch status` | Is it running? |
| `roomwatch logs` | Live log (Ctrl+C to exit) |
| `roomwatch config` | Edit settings, then restarts automatically |
| `roomwatch events` | Recent alarms |
| `roomwatch open` | Open the dashboard |
| `roomwatch cameras` | List connected cameras |
| `roomwatch thermal-test` | Check the thermal camera |
| `roomwatch restart` / `stop` / `start` | Control the service |
| `roomwatch uninstall` | Remove it |

## Thermal camera (Topdon TC001)

Plug the TC001 into a USB-A port on the Jetson (USB-C to USB-A adapter). RoomWatch finds it by
itself; the dashboard's "Thermal camera" line shows `ok (/dev/videoN)` when it is working.

Check the camera on its own (this pauses RoomWatch for a few seconds):

```bash
roomwatch thermal-test
```

It prints the minimum, maximum and centre temperature and saves a picture to
`/opt/roomwatch/data/thermal-test.png`. `roomwatch cameras` lists every camera the Jetson sees.

This support was written from the TC001's published data format and has not yet been run against
a real camera. Readings are skin surface temperature, roughly ±2 °C, usually 32–36 °C for a healthy
person, and lower the further away they stand. It is not a medical measurement.

Some units report USB id `2bdf:0102` and send 256x392 frames instead of 256x384. For those, RoomWatch reads the camera's own minimum and maximum temperature from each frame and scales the sensor picture between them, so readings are approximate and have not been checked against a thermometer. `roomwatch thermal-dump` prints the raw frame layout for troubleshooting.

### Lining up the cameras

Mount both cameras rigidly side by side, pointing the same way. The thermal camera sees a narrower
area than most webcams, so people at the edges of the video get no reading.

The small thermal picture in the corner of the video shows a white box for each person's head area.
If the boxes do not sit on the warm heads, adjust `thermal.map` with `roomwatch config`:

- `scale_x`, `scale_y`: webcam field of view divided by thermal field of view (56° wide, 42° high).
  Logitech C920: about 1.25 and 1.0. Logitech C270: about 0.9 and 0.8.
- `offset_x`, `offset_y`: shift the boxes; 0.1 moves them a tenth of the thermal picture right or down.

## Remote access

Install Tailscale on the Jetson and on your own PC, signed in to the same account. Then, from anywhere:

```bash
ssh <jetson-user>@<jetson-tailscale-name>
```

and the dashboard is at `http://<jetson-tailscale-name>:8080`.

## Optional buzzer

Use a 5 V active buzzer **module** (with its own transistor). Wire VCC to pin 2 (5 V),
GND to pin 6, and the signal pin to header pin 7, then set `buzzer.enabled: true` with
`roomwatch config`. If it stays silent, the pin may need enabling as GPIO with
`sudo /opt/nvidia/jetson-io/jetson-io.py`.

## Tuning

- **Camera placement:** high in a corner, looking down at about 30–45°, so people overlap less.
- **People far away are missed:** set `detector.imgsz: 960` (slower) or move the camera closer.
- **False detections:** raise `detector.confidence` to 0.5.
- **Alarm too quick or slow:** change `alarm.trigger_seconds` and `alarm.clear_seconds`.
- **Speed:** for the Orin Nano Super's full performance, choose the highest power mode in the
  power menu at the top right of the Jetson desktop (MAXN SUPER).

## Try it on a Windows PC first

Install Python 3.10 or newer, then double-click `run_on_pc.bat`. It uses the PC's webcam and opens
the dashboard. The PC runs the model on the CPU, so it is slower than the Jetson, but everything
else behaves the same.

## Files

```
install.sh            one-click installer
uninstall.sh          removal
roomwatch-cli         the 'roomwatch' command
config.example.yaml   all settings, commented
roomwatch/            the program (Python)
tests/                unit tests:  python -m unittest discover tests
run_on_pc.bat         run on a Windows PC for testing
```
