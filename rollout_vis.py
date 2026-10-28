import numpy as np
from vispy import app
from vispy.scene import visuals, SceneCanvas
import argparse

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

parser = argparse.ArgumentParser()
parser.add_argument("--gt_flag", type=str2bool, nargs='?', const=True, default=True,
                help="Visualise ground truth")
parser.add_argument("--obj_node_flag", type=str2bool, nargs='?', const=True, default=True,
                help="Visualise object surface nodes")
parser.add_argument("--rollout_id", type=int, default=0,
                    help="rollout id")
parser.add_argument("--rollout_folder", type=str,
                    help="name of rollout folder")
args, unknown = parser.parse_known_args()


#specify the folder of rollouts and the rollout to visualise
model = args.rollout_folder
rollout = args.rollout_id 


gt_flag = args.gt_flag # to visualise ground truth particle data
pred_flag = 1  # to visualise predicted particle data
obj_node_vis = args.obj_node_flag # to visualise mesh nodes





rollout_path = f'{model}/rollout_test_{rollout}.npz'
rollout_data = np.load(rollout_path)
gt_ = rollout_data['ground_truth_rollout']
pred_ = rollout_data['predicted_rollout']


liq_pt_gt = rollout_data['ground_truth_rollout']
liq_pt_pred = rollout_data['predicted_rollout']

if obj_node_vis:
    obj_pt_gt = rollout_data['mesh_position']

mesh_pose = rollout_data['mesh_pose']



liq_pt_gt = liq_pt_gt.astype(np.float32)
liq_pt_pred = liq_pt_pred.astype(np.float32)

if obj_node_vis:
    obj_pt_gt = obj_pt_gt.astype(np.float32)

num_frames = len(liq_pt_gt)


# Define the color of the particles
color = np.array([1, 1, 0, 0.05], dtype=np.float32)

# Create a canvas and OpenGL context
canvas = SceneCanvas(size=(800, 600), keys='interactive', bgcolor='grey')

# Create a ViewBox object to hold the Mark visual
view = canvas.central_widget.add_view()


# Create a Scatter visual to draw the points
if gt_flag: 
    points = visuals.Markers()
    points.set_data(pos=liq_pt_gt[0],face_color=color, size=5)

if pred_flag: 
    points_pred = visuals.Markers()
    points_pred.set_data(pos=liq_pt_pred[0],face_color=color, size=5)

if obj_node_vis:
    points_o = visuals.Markers()
    points_o.set_data(pos=obj_pt_gt[0], size=1)


# Add the Scatter visual to the ViewBox
if gt_flag:
    view.add(points)
if pred_flag:
    view.add(points_pred)
if obj_node_vis:
    view.add(points_o)

# 
# Set the camera position and direction
view.camera = 'turntable'
view.camera.distance = 13
view.camera.elevation = 29
view.camera.azimuth = -114
view.camera.center = (0.6536471000272006, 0.2559890219701245, 0.9487044121129922)

# Set up initial frame counter
frame = 0

def update_data(_frame):
    if gt_flag:
        points.set_data(liq_pt_gt[_frame],face_color=[.1, .1, .9, 0.3], size=7)
    if pred_flag:
        points_pred.set_data(liq_pt_pred[_frame],face_color=[.1, .9, .1, 1], size=7)
    if obj_node_vis:
        points_o.set_data(obj_pt_gt[_frame],face_color=[0, 0, 1, 0.6], size=1)

def update_frame(event):
    """Update function that will be called by the timer"""
    global frame
    frame = (frame + 1) % num_frames
    update_data(frame)
    canvas.update()

# Create a timer for automatic updates (30 FPS = 1/30 seconds per frame)
fps = 60
timer = app.Timer(1.0/fps, connect=update_frame, start=True)

# Set up key press handler for manual control
@canvas.events.key_press.connect
def on_key_press(event):
    global frame
    
    if event.key.name == 'Left':
        timer.stop()  # Stop automatic playback
        frame = max(frame - 1, 0)
        update_data(frame)
        canvas.update()
    
    elif event.key.name == 'Right':
        timer.stop()  # Stop automatic playback
        frame = min(frame + 1, num_frames - 1)
        update_data(frame)
        canvas.update()
    
    elif event.key.name == 'Space':
        # Toggle playback
        if timer.running:
            timer.stop()
        else:
            timer.start()

# Set up the canvas and start the event loop
canvas.show()

if __name__ == '__main__':
    app.run()
