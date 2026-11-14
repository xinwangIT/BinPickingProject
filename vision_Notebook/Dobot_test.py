from DobotTCP import Dobot
import time
import msvcrt

ROBOT_IP = "192.168.5.1"

from DobotTCP import Dobot
import time


from DobotTCP import Dobot
import time

class Robot:
    def __init__(self, ip):
        self.robot = Dobot(ip=ip)
        self.robot.Connect()
        self.robot.ClearError()
        self.robot.EnableRobot()
        self.robot.SpeedFactor(70)

    def get_pose(self):
        curr_pose = self.robot.GetPose()
        # Handle the case where the connection drops or returns None
        if curr_pose is None or len(curr_pose) < 2:
            print("Failed to get pose.")
            return None
            
        curr_pose_str = curr_pose[1] 
        coords = [float(val) for val in curr_pose_str.strip("{}").split(",")]

        current_x = coords[0]
        current_y = coords[1]
        current_z = coords[2]
        current_rx = coords[3]
        current_ry = coords[4]
        current_rz = coords[5]
        return (current_x, current_y, current_z, current_rx, current_ry, current_rz)

    def move_to_position(self, x, y, z, rx, ry, rz):
        new_pose = f"{{{x},{y},{z},{rx},{ry},{rz}}}"
        # We add coordType=1 to force Cartesian movement
        self.robot.MovL(f"pose={new_pose}")

    def disconnect(self):
        # Good practice to disconnect when finished
        self.robot.DisableRobot()
        self.robot.Disconnect()








class Gripper:
    def __init__(self, robot_instance):
        self.robot = robot_instance.robot
    def close(self):   
        self.robot.DO(2,0)
        time.sleep(0.1)
        self.robot.DO(1,1)
        time.sleep(1)
    def open(self):
        self.robot.DO(1,0)
        time.sleep(0.1)
        self.robot.DO(2,1)
        time.sleep(1)
    
    

def get_part(robot, gripper, x, y, z, rx, ry, rz):
    # Home uses your known safe coordinates. Note: home only has 4 values (X,Y,Z,R).
    # We'll assume the other two rotation angles for home are 0,0 based on your previous code.
    home = (-4.16, -229.7991, 222.649, -167.1188) 
    hover_z = 300

    print("Moving to Home...")
    # Pass home X,Y,Z and then home R, 0, 0
    robot.move_to_position(home[0], home[1], home[2], home[3], 0, 0)
    time.sleep(.5)
    gripper.open()
    time.sleep(1.5)
    
    print(f"Moving to Hover above part...")
    # Use the calculated rx, ry, rz for the part
    robot.move_to_position(x, y, hover_z, rx, ry, rz)
    time.sleep(1.5)
    
    print(f"Moving down to pick...")
    robot.move_to_position(x, y, z, rx, ry, rz)
    time.sleep(1.5)
    
    gripper.close()
    time.sleep(1.5)
    
    print(f"Moving back up to Hover...")
    robot.move_to_position(x, y, hover_z, rx, ry, rz)
    time.sleep(1.5)
    
    print("Returning Home...")
    robot.move_to_position(home[0], home[1], home[2] + 50, home[3], 0, 0)
    time.sleep(.2)
    robot.move_to_position(home[0], home[1], home[2], home[3], 0, 0)
    time.sleep(1.5)
    
    gripper.open()
    time.sleep(0.5)





def calibrate_robot(robot):
    step = 5
    
    # 1. Grab the starting position ONCE
    start_pose = robot.get_pose()
    if start_pose is None:
        print("Error: Could not get robot pose.")
        return
        
    x, y, z, r, ry, rz= start_pose
    
    print("\n--- Calibration Mode ---")
    print(f"Starting Position: X:{x}, Y:{y}, Z:{z}")
    print("Arrow Keys: Move X (Left/Right) and Y (Up/Down)")
    print("W / S: Move Z (Up/Down)")
    print("Press 'Q' to quit.\n")

    while True:
        key = msvcrt.getch()

        # Arrow Keys
        if key == b'\xe0': 
            key = msvcrt.getch()
            if key == b'K':   # Left Arrow
                x -= step
            elif key == b'M': # Right Arrow
                x += step
            elif key == b'H': # Up Arrow
                y += step
            elif key == b'P': # Down Arrow
                y -= step
            else:
                continue 
                
        # W/S Keys
        elif key.lower() == b'w':
            z += step
        elif key.lower() == b's':
            z -= step
        elif key.lower() == b'q':
            print("\nExiting calibration mode.")
            break
        else:
            continue 

        # Execute movement
        print(f"Target -> X:{x:.2f}, Y:{y:.2f}, Z:{z:.2f}, R:{r:.2f}")
        robot.move_to_position(x, y, z, r, 0, 0)
        
        # Small delay so the robot doesn't overflow its command buffer
        time.sleep(0.1)

def get_cords(cord):
    x,y,z,rx,ry,rz = cord
    return x,y,z,rx,ry,rz
