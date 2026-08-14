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
2. Landing event (first time shuttle hits floor after rally starts)
    a. shuttle speed and direction changed abruptly
    b. shuttle direction changed a little (not completely reversed)
3. Who hit the shuttle last before landing event? - Keep track of the direction of play in the rally by toggling the last hitter using below info
    a. player swinged racket
    b. racket contact with shuttle
    c. shuttle direction and speed changed abruptly
    d. shuttle direction reversed
    e. all of the above happened simultaneously


Steps
1. First, we will only solve for the easy cases. First, let's tackle the court detection. 
2. Next, we will do shuttle detection.
3. We will figure out from which side of the court to which side the shuttle is heading. 

Notes
- For quote line detection, there are two methods: LSD and Hough transform. LSD is much faster and can be advantageous for real-time or per-frame video processing, but Hough transform tolerates some gap or exclusion in the court boundary pixels or image. We can consider trying out LSD later on for speed advantage if needed. 


Questions/decisions for later
- Should we detect and maintain the court boundaries in pixel terms or coordinate terms?  - coordinate terms (the scaling might be decided)
- In the bottom left corner, there is a slight deviation in the diagnostic image, or basically the coat lines image, from the white paint. This might cause an issue, maybe in the homography, because the homography is slightly different. The shuttle or position prediction might also be different. 
- The tracknet takes in eight adjacent frames at a time and returns output for those. Currently, we are sliding those 8 frames one frame at a time. Each frame, in a way, is processed eight times across 8 windows, and we take the average across the 8 windows. This is computationally more time-consuming but is more accurate. If required, in the future we can change that to make it faster. 
- For shuttle hit detection for 3c and 3d in requirements, we can try open weight models that are available and check if they give better results. 