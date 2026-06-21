# EV-Battery Guardian

A service robot for EV battery safety maintenance, built in MuJoCo.

## Overview
This submission demonstrates a complete end-to-end task of identifying an overheated battery cell, removing it, and inserting a replacement connector. It is designed to be robust, using minimum jerk trajectories, contact-gated grasping, and virtual attachment.

## Features
- **Cartesian Service Robot**: A simple 3-DOF gantry robot for reliable positioning.
- **Contact-Gated Grasping**: Uses touch sensors on the gripper to ensure contact before lifting.
- **Robust Virtual Attachment**: Employs a weld constraint for reliable payload transport during fast movements.
- **Stress Test Ready**: Domain randomization for robust evaluation.
