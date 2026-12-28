# 6-DOF Split-Brain Teleoperated Robotic Arm

**1st Prize — RoboClash Robotics Competition (Nov 2026)**  
**Demo Video:** [Watch 45s Live Teleoperation Demo](https://youtu.be/YOUR_UNLISTED_VIDEO_ID)

Real-time teleoperation of a 6-DOF robotic arm using a split-brain edge-compute architecture: macOS handles computer vision (`OpenCV` + `MediaPipe`) while an `ESP32` handles IMU filtering (`MPU-6050`), serial/UDP communication, and servo PWM actuation (`PCA9685`) at **~40 Hz**.

---

## System Architecture

- **Host Vision Pipeline (`hand_tracker.py`, `robotic_arm.py`):** 21-point hand landmark tracking using **Python**, **OpenCV**, and **MediaPipe**, mapped via analytical 2D planar inverse kinematics (`8.5 cm` shoulder height, `11.2 cm` gripper-tip offset) with dynamic ground clearance and pinch/flex gripper triggers.
- **Filtering & Smoothing (`kalman_filter.py`):** **1D Kalman filter** on MPU-6050 IMU angles paired with **Exponential Moving Average (EMA)** smoothing to reduce sensor jitter without adding heavy lag.
- **Embedded Actuation:** `115200`-baud UART/Serial (and UDP) control loop at **~40 Hz** sending target angles from the host to an **ESP32**, which drives 6 servos over I2C via a **PCA9685** 16-channel PWM driver on an external 5V/10A supply.

## Simulation & Mathematical Study (*Modern Robotics*)
- Separate kinematic study modeled in **CoppeliaSim** (UR5 manipulator) validating spatial mobility via Grübler's formula and forward/inverse kinematics via screw axes and Product of Exponentials (PoE) in $SE(3)$. *(Note: physical arm runs analytical 2D planar IK above.)*

## Tech Stack
- **Languages:** Python 3.8+, C++ (ESP32 firmware)
- **Libraries:** OpenCV, MediaPipe, NumPy, PySerial
- **Hardware:** ESP32 DevKit, MPU-6050 IMU, Flex Sensor, PCA9685 PWM Driver, 6x Servos, External 5V/10A SMPS

## Getting Started

```bash
git clone [https://github.com/raazankit/6dof-robotic-arm.git](https://github.com/raazankit/6dof-robotic-arm.git)
cd 6dof-robotic-arm
pip install -r requirements.txt
python robotic_arm.py
