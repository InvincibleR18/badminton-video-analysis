#!/bin/sh
# Runs on the Raspberry Pi, not the Mac. Encodes the camera to H.264 and serves it
# on TCP port 8888 to one client at a time (rally_recorder.py on the Mac).
#
# Copy it to the Pi and start it with:
#   nohup ~/stream.sh > ~/stream.log 2>&1 &
# Stop it with:
#   pkill -f stream.sh; pkill rpicam-vid

# ---- the three settings that get tuned at the venue -------------------------

FPS=50          # NOT 60. Mains here is 50 Hz, so the hall lights brighten and dim
                # 100 times a second - twice per cycle, once per half. A short
                # exposure catches one thin slice of that cycle, and the slice it
                # lands on decides how bright the frame comes out. At 50 fps every
                # frame samples the same point in the cycle and brightness holds
                # steady. 60 fps drifts against the 100 Hz and the two beat at
                # 20 Hz, which is the visible blinking. 25 works too; 30 and 60
                # do not. rally_recorder.py --fps must match this number.

SHUTTER=1000    # microseconds, so 1 ms. This is the motion-blur lever and the
                # reason for a global-shutter camera in the first place. A 300 km/h
                # smash travels about 8 cm in 1 ms, so the shuttle already smears to
                # a little over its own length; 2000 doubles that. Longer buys light
                # at the cost of the shuttle being detectable at all.

GAIN=8          # Brightness amplification, FIXED rather than automatic. Left
                # automatic, the camera re-measures every frame and chases the
                # flickering lights, which pumps brightness on its own - a second
                # source of blinking independent of the one above.
                #
                # 8 is a starting point, NOT a measured value: it is the only figure
                # ever tried, at home, where it came out too dark. Set it properly at
                # the venue with check_exposure.py, which reports whether the picture
                # is under-exposed, clipped, or still flickering. Every step up adds
                # noise, and the shuttle detector sees a 512x288 downscale where
                # noise costs accuracy, so use the lowest gain that is bright enough.

AWBGAINS="1.8,1.8"  # Red and blue gain, FIXED, which switches automatic white balance
                # off. Left automatic it re-measures the scene and re-weights the
                # colour channels continuously - and since those weights scale the
                # channels, overall brightness moves with them. With shutter and gain
                # already pinned, this is the last thing in the camera still adjusting
                # itself, and so the suspect for any slow brightness drift.
                #
                # 1.8,1.8 is a neutral starting pair, NOT a measured one. Colours may
                # look off until it is set for the venue's lights; brightness stability
                # is what it is here for. Set to "" to hand white balance back.
                #
                # CONFIRM THE FLAG EXISTS on your build before relying on it:
                #   rpicam-vid --help | grep -i awb
                # If the stream does not start after this change, ~/stream.log says why.

CROP_16_9=yes   # Record 16:9 (1456x816) rather than the sensor's native 4:3, by taking
                # the middle band at the source.
                #
                # WHY AT THE SOURCE. The shuttle network takes a fixed 512x288 picture
                # and squeezes whatever it is given into that box, so the shape of the
                # footage is part of the interface. A 4:3 frame squeezed into 512x288
                # is compressed 33% harder vertically than horizontally - the same
                # distortion that stopped the portrait phone clips finding a court -
                # so a 4:3 recording would need cropping before the pipeline could use
                # it, and nothing does that yet. Cropping here instead means the file
                # is ready as filmed, and sends 25% fewer pixels: less work for an
                # encoder that has never been confirmed above 30 fps, and less over a
                # Wi-Fi link that keeps dropping.
                #
                # WHAT IT COSTS. The 272 discarded rows are gone for good, and the
                # vertical axis is the one carrying court LENGTH. From the planned
                # mounting - 5 m up, 1 m behind the near baseline - the near baseline
                # sits 78.7 deg below horizontal and the far one 19.1 deg, so the
                # picture must span 59.5 deg vertically to hold the whole court:
                #
                #   lens     4:3     cropped 16:9
                #   6.0 mm   34.7    26.5     neither works - this lens is too narrow
                #   2.8 mm   67.7    53.5     4:3 works, cropped does not
                #   2.1 mm   83.6    67.9     both work
                #
                # That span is very sensitive to how far back the camera sits: at 3 m
                # behind the baseline rather than 1 m it falls to 42 deg and a 2.8 mm
                # lens is comfortable even cropped. So it is a venue measurement, not
                # a decision to make from here.
                #
                # Keeping 4:3 is NOT insurance against this. If the court does not fit
                # the 16:9 band, the model cannot be fed that footage either - the
                # answer is a wider lens or a different mounting, not more rows on
                # disk. The live window shows exactly this band, so a court that does
                # not fit is visible while aiming, before anything is recorded.
                #
                # Set to "no" only to film the full 4:3 while diagnosing framing. Pass
                # a matching --size to rally_recorder.py and check_exposure.py.

# ---- derived ----------------------------------------------------------------

INTRA=$((FPS / 2))      # a keyframe every half second. Recording can only start on
                        # one, so this is also the worst-case delay between pressing
                        # r and the first frame that lands in the file.

# ---- run --------------------------------------------------------------------
# The outer loop restarts rpicam-vid after the client disconnects, because --listen
# serves one connection and then exits.

if [ "$CROP_16_9" = "yes" ]; then
  # 816 of 1088 rows, taken from the middle. --roi is a fraction of the sensor, and
  # 816/1088 is exactly 3/4, so the band starts an eighth of the way down.
  #
  # 816 rather than the exact 16:9 height of 819, because H.264 cannot encode an odd
  # number of rows at all and every encoder prefers a multiple of 16. 1456x816 is
  # 1.7843 against 16:9's 1.7778 - a 0.4% stretch once the pipeline squeezes it into
  # 512x288, against the 33% that made portrait clips unreadable.
  GEOMETRY="--width 1456 --height 816 --roi 0,0.125,1,0.75"
else
  GEOMETRY="--width 1456 --height 1088"
fi

if [ -n "$AWBGAINS" ]; then
  WB="--awbgains $AWBGAINS"
else
  WB=""
fi

echo "starting: ${FPS} fps, shutter ${SHUTTER} us, gain ${GAIN}, wb ${AWBGAINS:-auto}, ${GEOMETRY}"

while true; do
  # shellcheck disable=SC2086  # GEOMETRY and WB are each several separate arguments
  rpicam-vid -t 0 -n $GEOMETRY $WB \
    --framerate "$FPS" --shutter "$SHUTTER" --gain "$GAIN" \
    --bitrate 12000000 --intra "$INTRA" --inline --level 4.2 --denoise cdn_off \
    --listen -o tcp://0.0.0.0:8888
  sleep 1
done

# --inline          repeats the format headers with each keyframe so a client joining
#                   mid-stream can decode. The recorder no longer depends on this - it
#                   remembers the headers sent when the connection opens - but it costs
#                   nothing and helps any other viewer.
# --level 4.2       an H.264 compatibility cap, nothing to do with the picture. Lifts
#                   the ceiling so 1456x1088 at this frame rate is allowed.
# --denoise cdn_off turns off noise smoothing, which the encoder cannot keep up with at
#                   these frame rates. It is a speed setting, not a picture setting.
#
# Add --hflip --vflip if the picture is upside down once the camera is hung.
