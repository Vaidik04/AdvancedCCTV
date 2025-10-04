import cv2
import numpy as np
import datetime
import os
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import json
from collections import deque
import time


class CCTVApplication:
    def __init__(self):
        # Initialize main window
        self.root = tk.Tk()
        self.root.title("Advanced CCTV System")
        self.root.geometry("1200x800")

        # Camera and recording variables
        self.cap = None
        self.is_recording = False
        self.video_writer = None
        self.current_frame = None
        self.motion_detected = False
        self.face_cascade = None

        # Motion detection variables
        self.background_subtractor = cv2.createBackgroundSubtractorMOG2(detectShadows=True)
        self.motion_threshold = 1000
        self.motion_history = deque(maxlen=30)

        # Settings
        self.settings = {
            'motion_detection': True,
            'face_detection': True,
            'record_on_motion': True,
            'camera_index': 0,
            'resolution': (640, 480),
            'fps': 30,
            'output_directory': 'recordings'
        }

        # Create output directory
        if not os.path.exists(self.settings['output_directory']):
            os.makedirs(self.settings['output_directory'])

        # Initialize face detection
        self.load_face_cascade()

        # Setup GUI
        self.setup_gui()

        # Threading control
        self.running = False
        self.camera_thread = None

    def load_face_cascade(self):
        """Load the face cascade classifier"""
        try:
            # Try to load the face cascade
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            if self.face_cascade.empty():
                print("Warning: Could not load face cascade classifier")
                self.face_cascade = None
        except Exception as e:
            print(f"Error loading face cascade: {e}")
            self.face_cascade = None

    def setup_gui(self):
        """Setup the graphical user interface"""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Video display frame
        video_frame = ttk.LabelFrame(main_frame, text="Camera Feed", padding="5")
        video_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5)

        self.video_label = ttk.Label(video_frame, text="Camera feed will appear here")
        self.video_label.pack()

        # Control buttons frame
        control_frame = ttk.LabelFrame(main_frame, text="Controls", padding="5")
        control_frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=5, padx=(0, 5))

        self.start_btn = ttk.Button(control_frame, text="Start Camera", command=self.start_camera)
        self.start_btn.grid(row=0, column=0, padx=5, pady=2)

        self.stop_btn = ttk.Button(control_frame, text="Stop Camera", command=self.stop_camera, state='disabled')
        self.stop_btn.grid(row=0, column=1, padx=5, pady=2)

        self.record_btn = ttk.Button(control_frame, text="Start Recording", command=self.toggle_recording,
                                     state='disabled')
        self.record_btn.grid(row=0, column=2, padx=5, pady=2)

        self.snapshot_btn = ttk.Button(control_frame, text="Take Snapshot", command=self.take_snapshot,
                                       state='disabled')
        self.snapshot_btn.grid(row=0, column=3, padx=5, pady=2)

        # Settings frame
        settings_frame = ttk.LabelFrame(main_frame, text="Settings", padding="5")
        settings_frame.grid(row=1, column=1, sticky=(tk.W, tk.E), pady=5)

        # Motion detection checkbox
        self.motion_var = tk.BooleanVar(value=self.settings['motion_detection'])
        motion_cb = ttk.Checkbutton(settings_frame, text="Motion Detection", variable=self.motion_var)
        motion_cb.grid(row=0, column=0, sticky=tk.W)

        # Face detection checkbox
        self.face_var = tk.BooleanVar(value=self.settings['face_detection'])
        face_cb = ttk.Checkbutton(settings_frame, text="Face Detection", variable=self.face_var)
        face_cb.grid(row=1, column=0, sticky=tk.W)

        # Auto-record on motion checkbox
        self.auto_record_var = tk.BooleanVar(value=self.settings['record_on_motion'])
        auto_record_cb = ttk.Checkbutton(settings_frame, text="Auto-Record on Motion", variable=self.auto_record_var)
        auto_record_cb.grid(row=2, column=0, sticky=tk.W)

        # Camera selection
        ttk.Label(settings_frame, text="Camera:").grid(row=3, column=0, sticky=tk.W)
        self.camera_var = tk.IntVar(value=self.settings['camera_index'])
        camera_spin = ttk.Spinbox(settings_frame, from_=0, to=5, textvariable=self.camera_var, width=5)
        camera_spin.grid(row=3, column=1, sticky=tk.W)

        # Motion threshold
        ttk.Label(settings_frame, text="Motion Sensitivity:").grid(row=4, column=0, sticky=tk.W)
        self.threshold_var = tk.IntVar(value=self.motion_threshold)
        threshold_scale = ttk.Scale(settings_frame, from_=100, to=5000, variable=self.threshold_var,
                                    orient=tk.HORIZONTAL)
        threshold_scale.grid(row=4, column=1, sticky=(tk.W, tk.E))

        # Status frame
        status_frame = ttk.LabelFrame(main_frame, text="Status", padding="5")
        status_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)

        self.status_text = tk.Text(status_frame, height=8, width=80)
        scrollbar = ttk.Scrollbar(status_frame, orient="vertical", command=self.status_text.yview)
        self.status_text.configure(yscrollcommand=scrollbar.set)
        self.status_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))

        # Configure grid weights
        main_frame.columnconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(0, weight=1)
        status_frame.columnconfigure(0, weight=1)
        status_frame.rowconfigure(0, weight=1)

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

    def log_message(self, message):
        """Add a timestamped message to the status log"""
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = f"[{timestamp}] {message}\n"
        self.status_text.insert(tk.END, log_entry)
        self.status_text.see(tk.END)
        print(message)

    def start_camera(self):
        """Start the camera and video processing"""
        try:
            camera_index = self.camera_var.get()
            self.cap = cv2.VideoCapture(camera_index)

            if not self.cap.isOpened():
                raise Exception(f"Could not open camera {camera_index}")

            # Set camera properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings['resolution'][0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings['resolution'][1])
            self.cap.set(cv2.CAP_PROP_FPS, self.settings['fps'])

            self.running = True
            self.camera_thread = threading.Thread(target=self.camera_loop, daemon=True)
            self.camera_thread.start()

            # Update GUI
            self.start_btn.config(state='disabled')
            self.stop_btn.config(state='normal')
            self.record_btn.config(state='normal')
            self.snapshot_btn.config(state='normal')

            self.log_message(f"Camera {camera_index} started successfully")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to start camera: {str(e)}")
            self.log_message(f"Failed to start camera: {str(e)}")

    def stop_camera(self):
        """Stop the camera and video processing"""
        self.running = False

        if self.camera_thread and self.camera_thread.is_alive():
            self.camera_thread.join(timeout=2)

        if self.cap:
            self.cap.release()
            self.cap = None

        if self.is_recording and self.video_writer:
            self.video_writer.release()
            self.video_writer = None
            self.is_recording = False

        # Update GUI
        self.start_btn.config(state='normal')
        self.stop_btn.config(state='disabled')
        self.record_btn.config(state='disabled')
        self.snapshot_btn.config(state='disabled')
        self.record_btn.config(text="Start Recording")

        # Clear video display
        self.video_label.config(image='', text="Camera feed stopped")

        self.log_message("Camera stopped")

    def camera_loop(self):
        """Main camera processing loop"""
        while self.running and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()

            if not ret:
                self.log_message("Failed to read frame from camera")
                break

            self.current_frame = frame.copy()
            processed_frame = self.process_frame(frame)

            # Update GUI with processed frame
            self.update_video_display(processed_frame)

            # Small delay to prevent excessive CPU usage
            time.sleep(0.01)

    def process_frame(self, frame):
        """Process the frame with motion and face detection"""
        processed_frame = frame.copy()

        # Update settings from GUI
        self.settings['motion_detection'] = self.motion_var.get()
        self.settings['face_detection'] = self.face_var.get()
        self.settings['record_on_motion'] = self.auto_record_var.get()
        self.motion_threshold = self.threshold_var.get()

        # Motion detection
        if self.settings['motion_detection']:
            motion_detected = self.detect_motion(frame)

            if motion_detected:
                # Draw motion indicator
                cv2.putText(processed_frame, "MOTION DETECTED", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                # Auto-record if enabled
                if self.settings['record_on_motion'] and not self.is_recording:
                    self.start_recording()

        # Face detection
        if self.settings['face_detection'] and self.face_cascade is not None:
            faces = self.detect_faces(frame)

            for (x, y, w, h) in faces:
                cv2.rectangle(processed_frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                cv2.putText(processed_frame, "FACE", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        # Add timestamp
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(processed_frame, timestamp, (10, processed_frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Record frame if recording
        if self.is_recording and self.video_writer:
            self.video_writer.write(processed_frame)

        return processed_frame

    def detect_motion(self, frame):
        """Detect motion in the frame"""
        try:
            # Apply background subtraction
            fg_mask = self.background_subtractor.apply(frame)

            # Noise removal
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)

            # Find contours
            contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # Calculate total motion area
            motion_area = sum(cv2.contourArea(contour) for contour in contours)

            # Store motion history
            self.motion_history.append(motion_area)

            # Detect motion based on threshold
            motion_detected = motion_area > self.motion_threshold

            if motion_detected and not self.motion_detected:
                self.log_message(f"Motion detected! Area: {motion_area:.0f}")

            self.motion_detected = motion_detected
            return motion_detected

        except Exception as e:
            self.log_message(f"Motion detection error: {str(e)}")
            return False

    def detect_faces(self, frame):
        """Detect faces in the frame"""
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)

            if len(faces) > 0:
                self.log_message(f"Detected {len(faces)} face(s)")

            return faces
        except Exception as e:
            self.log_message(f"Face detection error: {str(e)}")
            return []

    def update_video_display(self, frame):
        """Update the video display in the GUI"""
        try:
            # Resize frame for display
            display_frame = cv2.resize(frame, (640, 480))

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)

            # Convert to PIL Image and then to PhotoImage
            from PIL import Image, ImageTk
            pil_image = Image.fromarray(rgb_frame)
            photo = ImageTk.PhotoImage(pil_image)

            # Update label
            self.video_label.config(image=photo, text='')
            self.video_label.image = photo  # Keep a reference

        except Exception as e:
            self.log_message(f"Display update error: {str(e)}")

    def toggle_recording(self):
        """Toggle video recording on/off"""
        if self.is_recording:
            self.stop_recording()
        else:
            self.start_recording()

    def start_recording(self):
        """Start video recording"""
        try:
            if not self.current_frame is None:
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = os.path.join(self.settings['output_directory'], f"recording_{timestamp}.mp4")

                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                height, width = self.current_frame.shape[:2]

                self.video_writer = cv2.VideoWriter(filename, fourcc, 20.0, (width, height))

                if self.video_writer.isOpened():
                    self.is_recording = True
                    self.record_btn.config(text="Stop Recording")
                    self.log_message(f"Started recording: {filename}")
                else:
                    raise Exception("Failed to open video writer")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to start recording: {str(e)}")
            self.log_message(f"Recording start error: {str(e)}")

    def stop_recording(self):
        """Stop video recording"""
        try:
            if self.video_writer:
                self.video_writer.release()
                self.video_writer = None

            self.is_recording = False
            self.record_btn.config(text="Start Recording")
            self.log_message("Recording stopped")

        except Exception as e:
            self.log_message(f"Recording stop error: {str(e)}")

    def take_snapshot(self):
        """Take a snapshot of the current frame"""
        try:
            if self.current_frame is not None:
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = os.path.join(self.settings['output_directory'], f"snapshot_{timestamp}.jpg")

                cv2.imwrite(filename, self.current_frame)
                self.log_message(f"Snapshot saved: {filename}")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to take snapshot: {str(e)}")
            self.log_message(f"Snapshot error: {str(e)}")

    def run(self):
        """Start the application"""
        self.log_message("CCTV Application started")
        self.log_message("Click 'Start Camera' to begin monitoring")

        try:
            self.root.mainloop()
        finally:
            self.stop_camera()
            cv2.destroyAllWindows()


def main():
    """Main function to run the CCTV application"""
    try:
        app = CCTVApplication()
        app.run()
    except Exception as e:
        print(f"Application error: {str(e)}")


if __name__ == "__main__":
    main()