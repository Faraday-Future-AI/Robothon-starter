Dual-Arm Workspace Cleaning and Material Removal System

Competition: Robothon 2026
Participant UUID: f4a13041-42cb-4665-9b37-3edfc86b65e8

Project Overview

This project implements a dual-arm robotic workspace cleaning and material removal system within the MuJoCo physics simulation environment. The objective is to demonstrate cooperative robotic manipulation where two robotic arms continuously monitor a worktable, identify unwanted materials, retrieve them, and transport them to a designated collection area.

The system simulates an industrial production environment in which misplaced objects must be removed from the active workspace to maintain an organized and obstruction-free operating area. The robotic arms operate cooperatively to maximize workspace coverage and improve object handling efficiency.

System Description

The workspace consists of a central industrial table containing one or more removable objects. Two robotic manipulators are positioned on opposite sides of the table and are capable of rotating around their operating zones to inspect the workspace.

Each robot is equipped with:

* Base rotation joint
* Shoulder lifting joint
* Parallel-jaw gripper
* Position-controlled actuators

The robots continuously rotate within their assigned coverage areas to monitor the table surface. When an unwanted object is detected, the nearest robotic arm approaches the object, secures it using its gripper, lifts it from the workspace, and transports it to a designated disposal or collection zone.

Task Objectives

The system performs the following operations:

1. Workspace scanning through controlled arm rotation.
2. Detection and localization of unwanted material.
3. Robotic approach and positioning.
4. Object grasping using a parallel-jaw gripper.
5. Object transportation away from the workspace.
6. Placement within a designated collection area.
7. Return to monitoring position for the next cleaning cycle.

Workspace Components

The simulation environment contains:

* Ground plane
* Industrial worktable
* Unwanted material objects
* Collection zone
* Robotic Arm A
* Robotic Arm B
* Directional lighting system

Control Strategy

The controller operates using a Finite State Machine (FSM) that manages the following states:

Scanning

Both robotic arms rotate through predefined observation angles to monitor the table surface and identify removable objects.

Target Acquisition

The nearest available robot selects the target object and computes an approach path.

Grasping

The robot positions its gripper around the object and closes its fingers to establish a secure grasp.

Transport

The object is lifted from the table and transported toward the collection area.

Placement

The gripper opens to release the object into the designated collection zone.

Recovery

The robotic arm returns to its monitoring position and resumes scanning operations.

Repository Structure

submissions/dual_arm_workspace_cleaning/

├── scene.xml
Workspace geometry, robotic arms, and physical environment

├── simulation.py
Finite State Machine controller and simulation loop

├── registration.json
Participant information and submission metadata

├── demo_video.mp4
Demonstration video showing successful operation

├── README.md
Project documentation

Software Requirements

Python 3.x

MuJoCo

NumPy

Installation

Install the required dependencies:

pip install mujoco numpy

Running the Simulation

Execute the controller using:

python simulation.py

Expected Results

Upon execution, the MuJoCo viewer displays a worktable surrounded by two robotic arms. The arms rotate around their observation zones while monitoring the workspace. When unwanted material is present on the table, one of the robotic arms approaches the object, grasps it securely, lifts it from the workspace, and deposits it into the collection area. The robot then returns to its monitoring position and continues the cleaning cycle.

Project Goal

The goal of this project is to demonstrate stable robotic manipulation, object retrieval, workspace organization, and coordinated dual-arm operation in a realistic industrial simulation environment.
