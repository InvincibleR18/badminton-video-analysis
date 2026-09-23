# Arducam B0445 on a Raspberry Pi — recording rallies

The match camera. Imported by nothing in the pipeline; it only produces the video the
pipeline later reads.

The camera plugs into a Raspberry Pi by ribbon cable, the Pi sends the picture over
Wi-Fi, and the Mac shows it live and saves rallies to disk. The Mac never talks to the
camera directly — **a ribbon-cable camera has no USB plug and cannot be attached to a
laptop at all.**

## The parts

| | |
|---|---|
| camera | Arducam B0445 — Sony IMX296, colour, global shutter, 1456x1088 (4:3) sensor |
| recorded as | 1456x816 at 50 fps — the middle 16:9 band, cropped on the Pi |
| lens | M12 mount, 6 mm F/2.0, manual focus — 45 deg horizontal, 33 deg vertical |
| computer at the camera | Raspberry Pi 4 Model B, **2 GB** (`free -h` reads 1.8 Gi; the original setup note said 4 GB and was wrong), Raspberry Pi OS Lite 64-bit |
| computer you sit at | MacBook Pro, used only as a terminal and a screen |
| link between them | home Wi-Fi, 2.4 GHz |

Planned mounting: hung upside-down from a first-floor railing, about 5 m above the
court and about 1 m behind the near baseline.

## Files here

| file | runs on | what it does |
| --- | --- | --- |
| `stream.sh` | the Pi | encodes the camera and serves it on TCP port 8888 |
| `rally_recorder.py` | the Mac | shows the stream in a window, records rallies, saves them as `.mp4` |
| `check_exposure.py` | the Mac | measures brightness and flicker, to set `GAIN` from data rather than by eye |

The recorder keeps two jobs apart. Bytes off the network go straight into the file,
untouched, on their own thread; a separate copy is decoded only to draw the window. A
slow or stuck window cannot interrupt a recording, and a saved file is the Pi
encoder's own output, never re-encoded on the Mac.

Rallies land in `clips/`, which is gitignored.

---

## One-time setup on the Pi

Only needed on a fresh card. **Re-flashing the card undoes all of it.**

### 1. Tell the Pi which sensor is attached

This sensor is not detected automatically — without this step the camera does not
exist as far as the Pi is concerned. Open the boot configuration file:

```sh
sudo nano /boot/firmware/config.txt
```

Under the line `[all]`, make sure these two lines are present:

```
camera_auto_detect=0
dtoverlay=imx296
```

`nano` is a text editor that runs in the terminal. Save with `Ctrl+O` then `Enter`,
and leave with `Ctrl+X`. Then restart the Pi so it reads the file:

```sh
sudo reboot
```

Rebooting drops your connection. Wait about 30 seconds and connect again.

### 2. Check the camera is seen

```sh
rpicam-hello --list-cameras
```

Expect a line containing `imx296 [1456x1088 10-bit RGGB]`, and one mode,
`1456x1088` at about 60 fps. If instead it says no cameras are available, step 1
did not take effect, or the ribbon cable is not seated.

### 3. Stop Wi-Fi from sleeping

The Pi's Wi-Fi chip idles to save power, which interrupts a stream. Turn that off
permanently. First find the name of your Wi-Fi connection:

```sh
nmcli connection show
```

Then, using that name in place of `<name>`:

```sh
sudo nmcli connection modify "<name>" 802-11-wireless.powersave 2
sudo reboot
```

After it comes back, confirm with:

```sh
iw dev wlan0 get power_save
```

Expect `Power save: off`.

### 4. Keep logs across reboots

The Pi OS image throws away its logs every time it restarts, which makes any problem
that ends in a reboot impossible to investigate afterwards. Make them persistent:

```sh
sudo mkdir -p /etc/systemd/journald.conf.d
sudo tee /etc/systemd/journald.conf.d/99-persistent-storage.conf > /dev/null <<'EOF'
[Journal]
Storage=persistent
SyncIntervalSec=10s
EOF
sudo systemctl restart systemd-journald
```

### 5. Copy `stream.sh` to the Pi

`stream.sh` lives in this repository, but it has to run **on the Pi**. `scp` copies a
file to another machine over the same login that `ssh` uses.

Open a terminal **on the Mac**, in the repository root. Do not do this from the Pi
terminal — it would look for the file on the Pi, where it does not exist yet:

```sh
cd ~/Desktop/badminton_project
scp camera/arducam_b0445/stream.sh invincible_r@192.168.0.116:~/stream.sh
```

Read that last argument as three parts: the user to log in as, then `@` and the
machine's address, then `:` and where to put the file on it. `~` means that user's
home folder, so the file lands at `/home/invincible_r/stream.sh`.

It asks for the Pi's password — **nothing appears as you type it**, not even dots.
Type it and press Enter. Expect one progress line:

```
invincible_r@192.168.0.116's password:
stream.sh                                     100% 1491    1.2MB/s   00:00
```

`100%` means the whole file arrived. Then make it runnable. This one runs **on the
Pi**, so log in first:

```sh
ssh invincible_r@192.168.0.116
chmod +x ~/stream.sh
```

`chmod +x` marks the file as a program the Pi is allowed to execute; without it,
starting the stream fails with `Permission denied`. Check it worked:

```sh
ls -l ~/stream.sh
```

Expect the permissions at the start of the line to contain `x` three times, like
`-rwxr-xr-x`.

**If `scp` refuses with a warning about a changed host identity**, the card was
re-flashed since the Mac last connected. Clear the remembered identity on the Mac and
run the copy again:

```sh
ssh-keygen -R 192.168.0.116
```

**If the Pi's address has changed**, substitute the new one — the scan command under
*Step 1* below finds it.

### Re-copying after you edit it

`stream.sh` in this repository and `~/stream.sh` on the Pi are two separate files.
Editing the one here changes nothing on the Pi. Every time you change it — adding
`--hflip --vflip`, dropping to 30 fps — copy it over again and restart the stream:

```sh
# on the Mac, from the repository root
scp camera/arducam_b0445/stream.sh invincible_r@192.168.0.116:~/stream.sh

# then on the Pi
pkill -f stream.sh; pkill rpicam-vid
nohup ~/stream.sh > ~/stream.log 2>&1 &
```

The copy keeps the `x` mark, so `chmod` is a one-time step.

If you would rather edit it directly on the Pi, `nano ~/stream.sh` works — but then
the repository copy is the stale one, and the next `scp` overwrites your edit. Change
it here and copy across.

---

## Every recording session

### Step 1 — find the Pi and log in

The Pi's address is handed out by the router and can change between restarts. The name
`raspberrypi.local` does not resolve from this Mac (cause never found), so use the
address. If you do not know it, scan the network from the Mac:

```sh
for i in $(seq 1 254); do (nc -z -G 2 192.168.0.$i 22 2>/dev/null && echo "SSH open on 192.168.0.$i" &); done; sleep 12
```

This tries to open the remote-login port on every address on the network and prints the
ones that answer. It has most recently been `192.168.0.116`. Log in:

```sh
ssh invincible_r@192.168.0.116
```

If it refuses with a warning about a changed host identity, the card was re-flashed
since you last connected. Clear the remembered identity on the Mac and try again:

```sh
ssh-keygen -R 192.168.0.116
```

### Step 2 — start the camera stream on the Pi

In the terminal that is logged in to the Pi:

```sh
nohup ~/stream.sh > ~/stream.log 2>&1 &
```

`nohup ... &` means: keep this running after I disconnect, and give me my prompt back.
Nothing is displayed — the camera is now waiting for the Mac to connect. Check it
started:

```sh
tail ~/stream.log
```

You can close the Pi's terminal now; the stream keeps running.

**The stream serves one viewer at a time, and it must be started before the Mac
connects.** If you ever need two things looking at it, you cannot — stop one first.

### Step 3 — run the recorder on the Mac

In a Mac terminal, from the repository root:

```sh
venv/bin/python camera/arducam_b0445/rally_recorder.py --host 192.168.0.116
```

Expect:

```
Connecting to the Pi at 192.168.0.116:8888 ...
Connected.  r = start recording   s = save   x = discard   q = quit
```

A window titled **Badminton live** opens. Everything you need is drawn on the picture
itself — there is no reason to watch the terminal.

Options you may need:

| option | when |
| --- | --- |
| `--host <ip>` | the Pi's address changed |
| `--fps 50` | you changed the Pi's frame rate — **must match `stream.sh`** |
| `--size 1456x1088` | you set `CROP_16_9=no` — **must match what the Pi sends** |
| `--out <folder>` | save somewhere other than `camera/arducam_b0445/clips` |

### Step 4 — aim and focus

With the live window open and the camera in its final position:

- **Framing.** The whole court should be in frame. The 6 mm lens sees 45 degrees
  across, which covers a court's 6.10 m width only from 7.4 m back — further than most
  halls leave behind a baseline. If the sides are cut off, the fix is a wider M12
  lens, which screws into the same mount.
- **Upside down.** If the picture is inverted because the camera hangs from a railing,
  stop the stream, add `--hflip --vflip` to the `rpicam-vid` line in `~/stream.sh`, and
  start it again.
- **Focus.** The lens is manual — turn the barrel until the picture is sharp. Badminton
  is far enough away that this is close to the lens's infinity end.
- **The window shows 16:9, not everything the sensor sees.** The shuttle network is
  fed 16:9, so the middle band of the 4:3 frame is what matters and the rest is
  discarded later. Aim the court into the window and the crop is right by
  construction. The recorded file still holds the full 4:3 — see *Open issues*.

Then check the exposure with a measurement rather than by eye. Stop the recorder
first; the Pi serves one client at a time:

```sh
venv/bin/python camera/arducam_b0445/check_exposure.py --host 192.168.0.116 --seconds 10
```

It reports mean brightness, how much of the picture is clipped, and whether the
brightness is swinging. Gain and white balance are automatic by default, so normally
there is nothing to change — run it to confirm the picture is steady and usable, not
to tune it. Pin a setting in `stream.sh` only if this says one needs pinning, and
remember a fixed `AWBGAINS` tints the picture unless it matches the light.

### Step 5 — record rallies

Click the **video window** — the controls are there, not in the terminal:

| key | what it does |
| --- | --- |
| `r` | start recording a rally |
| `s` | stop and save it as an `.mp4` |
| `x` | stop and throw it away |
| `q` | quit — a rally still running is saved first |

The window says what it is doing: a green dot and `LIVE` when idle, a red dot with
`REC`, the elapsed seconds and a red border while recording, and the saved file's name
across the picture afterwards.

Recording begins at the next **keyframe** — a complete picture rather than a
description of what changed since the last one. One arrives every half second, so
press `r` a second before the serve rather than on it. Saving is a repackaging, not a
re-encode: it is instant and loses nothing.

Each saved rally becomes `clips/rally_<date>_<time>.mp4`.

### Step 6 — stop

Press `q` on the Mac. Then, logged in to the Pi:

```sh
pkill -f stream.sh; pkill rpicam-vid
```

Both commands must run: the first stops the loop that restarts the camera, the second
stops the camera. Stopping only the second lets the loop start it again.

---

## If something goes wrong

**"Could not connect."** The stream is not running on the Pi, or the address is wrong,
or something else is already connected to it. Log in to the Pi and check with
`tail ~/stream.log`.

**The picture stutters, or the log shows encoder errors.** The Pi 4's video encoder is
officially rated for 1080p at 30 fps, and neither 50 nor 60 has been confirmed on this
one. Drop to 25: set `FPS=25` in `stream.sh` (still flicker-free, since 25 divides into
100), copy it over, and pass `--fps 25` to the recorder. **The two must match** — a file
labelled with a frame rate it was not recorded at plays at the wrong speed, and every
speed the pipeline measures is per frame, so a wrong rate silently corrupts all of
them.

**The picture has a colour cast.** `AWBGAINS` is pinned to a pair that does not match
the light. A colour sensor's raw picture is green-heavy — the sensor grid has twice as
many green pixels as red or blue — and white balance corrects it by boosting red and
blue. Fixed gains that are too low leave green on top. Set `AWBGAINS=""` to hand it
back to the camera.

**The picture is dark, grainy, or blinking.** Run `check_exposure.py` — it says which
setting is wrong instead of leaving you to guess. `GAIN` is the brightness lever and
`SHUTTER` the blur lever, and they trade against each other: a global shutter removes
the skew that makes fast objects lean, but not blur, and at 1 ms a 300 km/h smash
still travels about 8 cm while the shutter is open. Raise gain before shutter.

Blinking specifically is the frame rate disagreeing with the lights. Mains here is
50 Hz, so the lights pulse 100 times a second, and a 1 ms exposure catches one thin
slice of that pulse — which slice decides the frame's brightness. At 50 fps every
frame lands on the same slice. At 60 the two drift apart and beat at 20 Hz, which is
what blinking looks like. `FPS=50` in `stream.sh` is set for this reason; 25 also
works, 30 and 60 do not.

**The Pi goes unreachable mid-session.** This happens and the cause has not been
found — see *Open issues*. The only known fix so far is to power-cycle it: unplug the
power, wait a few seconds, plug it back in. Rallies already saved are safe.

**`r` does nothing — the dot stays orange on `starting...`, and `s` says nothing was
recorded.** The recorder is waiting for a keyframe that never arrives. Check the
stream is alive with `tail ~/stream.log` on the Pi. This was a real bug until
2026-09-22: the recorder accepted a keyframe only if the stream repeated its format
headers *after* `r` was pressed, and this stream sends them once when the connection
opens, so it waited forever. It now remembers those headers from the moment it
connects.

**The saved file will not play.** A `.mp4` from here opens anywhere. A leftover
`.h264` file means the conversion failed; those play in VLC or `ffplay`, but not
QuickTime, and `ffmpeg -framerate 60 -i <file>.h264 -c copy <file>.mp4` converts one
by hand.

---

## Open issues

1. **The Pi reboots every few minutes — it is not a network fault.** `journalctl
   --list-boots` on 2026-09-22 showed **7 boots in 2.5 hours**, surviving 4.5 to 19
   minutes each when actually running. The symptom looked like Wi-Fi dropping only
   because from the Mac a rebooting Pi and an unreachable one are identical.

   Ruled out by measurement, not reasoning: temperature (45–50 °C against a throttle
   point of 80, and *falling* in the final minute before a stop), power as the Pi can
   detect it (`throttled=0x0` on all 75 samples of a 10-second logger), Wi-Fi itself
   (`router_ok` on every sample including the last, signal −56 to −71 dBm with no
   collapse), and memory (160 Mi used of 1.8 Gi, no OOM in `dmesg`).

   The logger stops mid-stride on a healthy sample with its 10-second cadence
   unbroken — the shape of an instantaneous reset, not a degradation.

   **A hardware watchdog is armed**: `systemd[1]: Watchdog running with a hardware
   timeout of 1min`. If anything stalls systemd for 60 seconds the Broadcom watchdog
   resets the board, leaving no log entry — which fits the evidence exactly. So either
   something hangs the system periodically, or the watchdog is firing spuriously.

   Leading untested suspect: **the power supply.** It runs from a phone charger over a
   USB-A to USB-C cable, and a Pi 4 wants a genuine 5 V 3 A supply. A brownout deep
   enough to reset the board can happen faster than the under-voltage flag is recorded,
   which is consistent with `throttled=0x0` and a clean log stop. Next step is to swap
   in the official supply and see whether the reboots stop before chasing anything else.
2. **Neither 50 nor 60 fps has been confirmed on this Pi.** 30 fps live view worked.
   50 is set because it is the lowest flicker-free rate that still samples a smash
   usefully; fall back to 25 if the encoder cannot keep up.
3. **Timing drifts if frames are lost.** A saved file assumes every frame is the same
   distance apart in time. If Wi-Fi stalls and frames go missing, the picture is still
   fine but the clock inside the file is wrong. If exact timing ever matters — for
   measuring speeds, or lining up two cameras — record on the Pi itself with
   `--save-pts`, which writes each frame's true timestamp alongside the video, and
   copy the files over afterwards.
4. **The 6 mm lens is probably too narrow** (see Step 4). A wider lens also bends
   straight lines outward near the edges of the picture, and `court_detection` assumes
   a straight court line stays straight, so swapping the lens means a one-time
   calibration with a printed chessboard.
5. **The frame is 4:3 and the shuttle network wants 16:9**, so 269 of the 1088 rows
   are discarded somewhere. Cropping on the Pi (`CROP_16_9=yes` in `stream.sh`) sends
   25% fewer pixels — less encoder work, less Wi-Fi — but it is permanent, and the
   vertical axis is the one carrying court **length**. From the planned mounting the
   picture must span 59.5 deg vertically to hold the whole court; a 2.8 mm lens gives
   67.7 deg at 4:3 but only 53.5 deg once cropped. So with the likely lens the crop is
   the difference between seeing the far court and losing it. It stays off until a
   real recording shows the court sitting inside the 16:9 band with room to spare. The
   live window already shows only that band, so it is visible while aiming.
6. **`stream.sh` does not start on its own.** Making it a service that runs at power-on
   would remove the login-and-start step from every session.
