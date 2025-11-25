# Drone Navigation System with Visual Odometry

## Overview

This project implements an autonomous drone navigation system that combines visual odometry, IMU data, and PID control to navigate along predefined waypoints. The system uses a DepthAI/OAK camera for visual odometry and communicates with a flight controller via MAVLink protocol.

## Features

- **Visual Odometry**: Uses ORB feature detection and matching to estimate drone movement
- **MAVLink Integration**: Communicates with flight controller using MAVLink protocol
- **PID Control**: Implements PID controllers for precise navigation
- **Kalman Filtering**: Applies Kalman filtering to smooth odometry estimates
- **Waypoint Navigation**: Follows predefined trajectory points with configurable tolerances
- **Neural Network Integration**: Optional integration with YOLO-based object detection server
- **Logging**: Comprehensive logging of flight data and system performance

## System Architecture

### Main Components

- `main.py`: Primary navigation system that orchestrates camera, IMU, and control systems
- `pid.py`: PID controller implementation for velocity control
- `kalman.py`: Kalman filter for sensor data smoothing
- `config.py`: Configuration parameters for the navigation system
- `visual_odometry.py`: Visual odometry algorithms
- `socket_yolo.py`: Network interface for neural network integration
- `tragectory_creator.py`: Tools for creating and processing navigation trajectories

### Hardware Requirements

- DepthAI/OAK camera (MonoCamera on CAM_B socket)
- Flight controller with MAVLink support (connected via `/dev/ttyACM0`)
- Drone platform with attitude control capabilities

## Configuration

The system behavior is controlled through `config.py`:

- `START_HEIGHT`: Minimum altitude before odometry starts (meters)
- `P_COEFFICIENT`, `I_COEFFICIENT`, `D_COEFFICIENT`: PID controller gains
- `MAX_ANGLE`: Maximum roll/pitch angle limits (degrees)
- `POINT_RADIUS`: Radius for waypoint arrival detection (meters)
- `TARGET_SPEED`: Desired navigation speed (m/s)
- `SEND_TO_SERVER`: Flag to enable/disable neural network integration

## Usage

1. **Setup**: Ensure all hardware connections are properly configured
2. **Trajectory**: Create a `tragectory.txt` file with waypoints in NED coordinates (North, East in meters)
3. **Configuration**: Adjust parameters in `config.py` as needed
4. **Execution**: Run `python main.py` to start the navigation system

## Trajectory Creation

The `tragectory_creator.py` script can download mission waypoints from a flight controller and convert them from geographic coordinates (lat/lon) to local NED coordinates (North, East in meters). The third waypoint is used as the origin for the local coordinate system.

## Neural Network Integration

The system can optionally integrate with a YOLO-based object detection server:
- Server connection details in `config.py` (HOST, PORT)
- Images are sent at configurable frequency (`IMAGE_SEND_FREQ`)
- Detection results are used to correct navigation coordinates when confidence exceeds `PROB_THRESOLD`

## Data Logging

The system creates a `logs` directory with:
- `data/`: Captured camera frames
- Flight trajectory data
- IMU readings
- System logs
- Neural network communication logs

## Key Algorithms

- **Visual Odometry**: Feature-based tracking using ORB descriptors and BF matching
- **Coordinate Transformation**: Camera image correction based on IMU attitude (pitch, roll, yaw)
- **Trajectory Following**: PID-based control to follow waypoints with speed regulation
- **Kalman Filtering**: Smoothing of visual odometry estimates

## Safety Considerations

- The system requires a minimum altitude (`START_HEIGHT`) before beginning navigation
- Roll/pitch angles are limited by `MAX_ANGLE` parameter
- Comprehensive error handling and logging for debugging

## Dependencies

- OpenCV
- NumPy
- DepthAI
- PyMAVLink
- PyProj (for coordinate transformations)

## Project Structure

```
/workspace/
├── main.py                 # Main navigation system
├── config.py               # Configuration parameters
├── pid.py                  # PID controller implementation
├── kalman.py               # Kalman filter
├── visual_odometry.py      # Visual odometry algorithms
├── socket_yolo.py          # Neural network interface
├── tragectory_creator.py   # Trajectory processing tools
├── utils.py                # Utility functions
├── ff.py                   # Flight controller interface functions
└── tragectory.txt          # Waypoint file
```

## License

[Specify license information if applicable]