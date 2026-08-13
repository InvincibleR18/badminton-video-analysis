Overview
This is part of our badminton video analysis project. We are given videos of badminton rallies, and we have to figure out which player won the rally. 

Assumptions
- The frame index or video timestamp for the start of the rally and the end of the rally is known. OR The video contains only a single rally. 

Problem statement
- Figure out who won the rally: the nearer player or the farther player
- This is to be done for the rally videos in the tracknet v2 dataset (and can be tested for my own game theory match video). In the TrackNet v2 dataset, there are also shuttle-tracked positions present, and the videos might also have a scorecard. We do not want to use those, as we are building this, assuming that we have a generic rally video and we can figure who won. 
- The code in the TrackNet dataset has green floor, but assume that it can be other colors also, like red or blue or something else. 


Approach
- We don't have a lot of labeled data with rallies to winner dataset, so we are going to use the approach where a lot of data is not required. 
- We'll take the approach involving court detection, shuttle tracking, fault computation, etc. 

Cases
1. Easy
    a. A player has won by hitting a clean shot into the court of the opponent's side, and the shuttle has hit towards the court center away from the lines.

Steps
1. First, we will only solve for the easy case, that is, 1a in cases. First, let's tackle the code detection. 

Notes
- For quote line detection, there are two methods: LSD and Hough transform. LSD is much faster and can be advantageous for real-time or per-frame video processing, but Hough transform tolerates some gap or exclusion in the court boundary pixels or image. We can consider trying out LSD later on for speed advantage if needed. 


Questions/decisions for later
- Should we detect and maintain the court boundaries in pixel terms or coordinate terms? 
- In the bottom left corner, there is a slight deviation in the diagnostic image, or basically the coat lines image, from the white paint. This might cause an issue, maybe in the homography, because the homography is slightly different. The shuttle or position prediction might also be different. 