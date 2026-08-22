Overview
This is part of our badminton video analysis project. We are given videos of badminton rallies, and we have to figure out which player won the rally. 

Assumptions
- The frame index or video timestamp for the start of the rally and the end of the rally is known. OR The video contains only a single rally. 

Problem statement
- Figure out who won the rally: the nearer player or the farther player
- This is to be done for the rally videos in the tracknet v2 dataset (and can be tested for my own game theory match video). In the TrackNet v2 dataset, there are also shuttle-tracked positions present, and the videos might also have a scorecard. We do not want to use those, as we are building this, assuming that we have a generic rally video and we can figure who won. 
- We are trying to solve for a generic video of a badminton rally. It can be for different kinds of colors: green/red/blue/light brown/etc. The camera is present at a vertical height somewhere along the baseline. It is not specifically for a tracknet dataset, but in general it should work for any video. We are using the tracknet dataset for prototyping because it is easily available.
- The code in the TrackNet dataset has green floor, but assume that it can be other colors also, like red or blue or something else. 


Approach
- We don't have a lot of labeled data with rallies to winner dataset, so we are going to use the approach where a lot of data is not required. 
- We'll take the approach involving court detection, shuttle tracking, fault computation, etc. 
- With only one camera angle view, it is not possible to figure out the exact 3D coordinates of the shuttle. We are able to figure out 2d coordinates for the lines on court floor because plane-to-plane homography is possible, but it is not possible in 3d. Now tracknet detects the shuttle in the image and provides its pixels or 2D coordinates in the image. For figuring out which side won the rally, we have two options:
    1. We can use two cameras, so we'll have two camera angles. We will have the rally from two camera angles, then we can apply track net on both. Now we'll have the shuttle image and a location from two camera angles, so we can figure out the 3D coordinates.
    2. Humans are able to watch a video from only one camera angle and still figure out which side won the rally. This may be possible by tracking from which court to which court direction the shuttle is headed. 
        a. This can be done by two indicators: 
            i. a player has swung his racket 
            ii. the shuttle has changed its direction. 
        b. When these two things happen in the near vicinity simultaneously, this means that the player has hit the shuttle, and its direction has switched. 
        c. Also, we can track when a shuttle hits the floor or some obstacle, because then it would stop in the trajectory or there would be some anomalous reaction. We can figure out on which side of the code this happened in order to predict who won.

Rally terminal cases
1. Receiver didn't respond
    a. Shuttle landed outside valid bounds.
    b. Shuttle landed inside valid bounds.
    c. Shuttle hit receiver body
    d. Shuttle hit into net
2. During first serve, server screws up.
3. Etc (like double hit, racket crosses net)

Cases
- Easy: 1a and 1b

Requirements (for 1a and 1b)
1. Court bounds
2. Landing event
    a. shuttle hit
        i. shuttle speed and/or direction changed abruptly
    b. last shuttle hit
3. Player hitting shuttle (who hit the shuttle last before landing event?)
    a. shuttle hit
    b. player pose 
        i. swinging racket
    c. shuttle direction reversed
    d. all of the above happened simultaneously


Steps
1. First, we will only solve for the easy cases. First, let's tackle the court detection. 
2. Next, we will do shuttle detection.
3. Next, we will do shuttle hit detection .
4. We will figure out which player hit the shuttle.
5. Now we will detect which frame the landing happened in. 

Notes
- For quote line detection, there are two methods: LSD and Hough transform. LSD is much faster and can be advantageous for real-time or per-frame video processing, but Hough transform tolerates some gap or exclusion in the court boundary pixels or image. We can consider trying out LSD later on for speed advantage if needed. 


Questions/decisions for later
- Should we detect and maintain the court boundaries in pixel terms or coordinate terms?  - coordinate terms (the scaling might be decided)
- In the bottom left corner, there is a slight deviation in the diagnostic image, or basically the coat lines image, from the white paint. This might cause an issue, maybe in the homography, because the homography is slightly different. The shuttle or position prediction might also be different. 
- The tracknet takes in eight adjacent frames at a time and returns output for those. Currently, we are sliding those 8 frames one frame at a time. Each frame, in a way, is processed eight times across 8 windows, and we take the average across the 8 windows. This is computationally more time-consuming but is more accurate. If required, in the future we can change that to make it faster. 
- For shuttle hit detection for 2a and 3a in requirements, we can try open weight models that are available and check if they give better results. 
- In court detection, while testing in the other clips in tracknet dataset, it seems that in videos where the net is very close to the far baseline (like in professional_match2_1_06_08 and professional_match20_2_07_08), the court detection is slightly off. It mistakenly detects the net as the far baseline and is slightly off both the lines, so need to check if that can be fixed, but it doesn't affect the easy case. 
- In hit detection testing in tracknet dataset clips, there are some cases where, even after a hit, the shuttle's direction and speed do not seem to change much in the 2D camera view (kind of like in professional_match20_2_07_08 at frame 510), hence the hit is missed. This happens rarely, but it does happen. This might be solved using trajectory prediction and anomaly, which might take in a larger number of frames and check if there was a hit candidate in them, or maybe using two cameras. 
- When the shuttle hits the far end base line, it is kind of difficult, from the 2D camera angle video frames, to decide whether the landing point is inside or outside the line, even as a human. This can probably be solved with two camera angles. 
- Sometimes, when the shuttle goes out of frame or is not visible, the shuttle detection starts creating a second-best option, which is something else altogether, like player socks or something (like in frame 661 in test match 2 1_19_15). This, I think, can be smoothed out by the detected shuttle not being very far from its original, very confident values. We can use that to handle these cases. 
- Replacing hit detection based on hard-coded logic on speed and direction can fail in some cases. For example, when the angle or direction doesn't seem to change much in the 2D view, it can fail (like in frame 120 in test match 3 1_08_09). If you make the thresholds tighter, then the apex, where the shuttle direction and speed change, might start getting flagged, so it might be better to change it with a model.
- The model to use for pose detection, like rtm pose or hrnet, and whether to use CPU or GPU. This will impact hit attribution.
- Landing detection is just the last hit: the floor bends the shuttle's path the same way a racket does, so hit detection already finds it, and nothing after it can be a hit because the rally is over. Checked on all eight clips - the last hit is the frame the shuttle reaches the floor on five of them (professional_match18 344, professional_match1 619, professional_match20 399, test_match1 176, test_match3 204), and the three that are not are all failures of an earlier stage rather than of this rule.
- In professional_match2 the landing is marked at frame 292 while the shuttle actually reaches the floor around 296. This is issue 1 in issues.md and the cause is now known: the shuttle detector reported the identical position (488.2, 370.8) at frames 290, 291 and 292, so the velocity measured before 292 is exactly zero and the speed test passes by construction - any outgoing motion divided by itself is 1.0. That fake hit's raw velocity change (16.2px) outranks the real landing at 296 (12.7px, arriving at 13.9 and leaving at 1.2, which is the right signature), and the two are 4 frames apart inside a 7-frame refractory window, so the real landing is discarded as its neighbour. The fix belongs in hit detection: a candidate whose velocity has an exactly-zero side has no measurement to rank on. Applying that inside the cluster pick was measured and moves four events on this clip, including the serve from 59 to 61, where 59 is independently confirmed by find_serve_by_first_flight - so it needs the video looked at before it is taken.
- In professional_match23 the landing frame (557) is roughly right but its position is not: the detector loses the shuttle at contact, confidence 0.10, and the marker sits on the far player's shoulder. In test_match2 the landing (708) is worthless - that clip's track oscillates 284px between two static points at confidence 0.12-0.50 to the end. Both are shuttle detection failing, and neither is something the landing rule can see or repair.
- At the landing the attribution model claims a player hit it about half the time - FAR on professional_match1 and test_match1, NEAR on professional_match23 - which matches what its own notes predict for frames with no hit in them. It cannot be used to confirm a landing. 