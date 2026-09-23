#!/bin/sh
# Runs on the Raspberry Pi. Encodes the camera to H.264 and serves it on TCP port
# 8888 to one client at a time (rally_recorder.py on the Mac).
#
#   start:  nohup ~/stream.sh > ~/stream.log 2>&1 &
#   stop:   pkill -f stream.sh; pkill rpicam-vid

# ---- settings ---------------------------------------------------------------
# An empty value means "let the camera decide", which is the right default: the
# camera adapts to the hall instead of holding a number chosen somewhere else.
# Pin one only when there is a measurement saying it needs pinning.

FPS=50          # Not 60. Mains here is 50 Hz, so the lights pulse 100 times a
                # second. 60 fps drifts against that and the two beat at 20 Hz,
                # which is visible blinking; 50 and 25 do not. This is the one
                # setting with a measurement behind it. rally_recorder.py --fps
                # must match.

SHUTTER=1000    # Microseconds. The motion-blur lever, and the reason for a
                # global-shutter camera: a 300 km/h smash moves 8 cm in 1 ms.

GAIN=""         # Brightness. Empty = automatic.
AWBGAINS=""     # Colour, as "red,blue". Empty = automatic white balance.
                # A fixed pair here tints the picture unless it matches the light -
                # 1.8,1.8 came out green in a white room.

CROP_16_9=yes   # Send the middle 16:9 band instead of the sensor's native 4:3.
                # The shuttle network squeezes any frame into 512x288, so a 4:3
                # recording arrives 33% too tall - the distortion that stopped
                # portrait clips finding a court. 816 rows rather than 16:9's exact
                # 819 because H.264 cannot encode an odd number of rows.
                # Set to "no" to film the full 4:3, and pass a matching --size to
                # rally_recorder.py and check_exposure.py.

# ---- build the arguments ----------------------------------------------------

if [ "$CROP_16_9" = "yes" ]; then
  # 816/1088 is exactly 3/4, so the band starts an eighth of the way down.
  GEOMETRY="--width 1456 --height 816 --roi 0,0.125,1,0.75"
else
  GEOMETRY="--width 1456 --height 1088"
fi

[ -n "$GAIN" ] && GAIN_ARG="--gain $GAIN" || GAIN_ARG=""
[ -n "$AWBGAINS" ] && WB_ARG="--awbgains $AWBGAINS" || WB_ARG=""

echo "starting: ${FPS} fps, shutter ${SHUTTER} us, gain ${GAIN:-auto}," \
     "wb ${AWBGAINS:-auto}, ${GEOMETRY}"

# ---- run --------------------------------------------------------------------
# The loop restarts rpicam-vid after a client disconnects, because --listen serves
# one connection and then exits.

while true; do
  # shellcheck disable=SC2086  # each of these is several separate arguments
  rpicam-vid -t 0 -n $GEOMETRY $GAIN_ARG $WB_ARG \
    --framerate "$FPS" --shutter "$SHUTTER" \
    --bitrate 12000000 --intra $((FPS / 2)) --inline --level 4.2 --denoise cdn_off \
    --listen -o tcp://0.0.0.0:8888
  sleep 1
done

# --intra   a keyframe every half second, which is also the worst-case delay
#           between pressing r and the first frame that lands in the file.
# --inline  repeats the format headers with each keyframe, so any viewer can join
#           mid-stream.
# --level / --denoise  encoder settings, not picture settings: they lift a
#           compatibility cap and turn off smoothing the encoder cannot keep up with.
#
# Add --hflip --vflip if the picture is upside down once the camera is hung.
