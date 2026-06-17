# BlackBox Search - Post-Crash Black Box Locator

A MuJoCo robot simulation for Robothon 2026 where an autonomous robot searches for a crashed aircraft's black box (flight data recorder) in mountainous terrain.

## Overview

This project simulates a post-crash search and rescue scenario. A robot autonomously patrols a mountainous environment using a spiral search pattern, detects a black box (orange target) using proximity-based vision, and approaches it. The simulation demonstrates:

- Autonomous navigation in rough terrain
- Obstacle avoidance
- Target detection and approach
- Data collection (trajectory logging)
- Video recording for demonstration

## Features

- **Mountain terrain** with hills, rocks, trees, and airplane crash debris
- **Autonomous spiral search** pattern for efficient area coverage
- **Proximity-based detection** (15m radius, 180° FOV)
- **Obstacle avoidance** for rocks and terrain features
- **Video recording** (demo.mp4) for submission
- **Trajectory logging** (trajectory.json) with position and detection data

## Prerequisites

- Python 3.8 or higher
- MuJoCo 3.0+
- pip (Python package manager)

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/jaguard2021/Robothon-starter.git
cd Robothon-starter

