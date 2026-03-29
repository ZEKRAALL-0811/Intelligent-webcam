import cv2
import numpy as np
import logging

try:
    import pyvirtualcam
    VIRTUAL_CAM_AVAILABLE = True
except ImportError:
    VIRTUAL_CAM_AVAILABLE = False
    logging.warning("pyvirtualcam not installed! Output will not reach OBS virtual camera.")

try:
    from src import config
except ImportError:
    import config

class VideoFilter:
    def __init__(self, width=config.FRAME_WIDTH, height=config.FRAME_HEIGHT, fps=config.TARGET_FPS):
        self.width = width
        self.height = height
        self.fps = fps
        self.cam = None
        
        self.last_full_frame = None
        self.placeholder_image = self._create_placeholder()
        self.setup_virtual_cam()

    def setup_virtual_cam(self):
        if not VIRTUAL_CAM_AVAILABLE:
            logging.error("Cannot setup virtual camera. Install pyvirtualcam and a virtual camera backend like OBS Virtual Camera.")
            return
            
        try:
            # Create standard RGB pyvirtualcam
            self.cam = pyvirtualcam.Camera(width=self.width, height=self.height, fps=self.fps, fmt=pyvirtualcam.PixelFormat.BGR)
            logging.info(f"Using virtual camera: {self.cam.device}")
        except Exception as e:
            logging.error(f"Failed to start pyvirtualcam virtual camera: {e}")
            self.cam = None
            
    def _create_placeholder(self):
        """Creates a simple placeholder image for Placeholder mode."""
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        # Background color
        img[:] = (30, 30, 30) # Dark gray background
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        text = "Listening..."
        text_size = cv2.getTextSize(text, font, 2, 3)[0]
        text_x = (self.width - text_size[0]) // 2
        text_y = (self.height + text_size[1]) // 2
        cv2.putText(img, text, (text_x, text_y), font, 2, (150, 150, 150), 3, cv2.LINE_AA)
        return img
        
    def process_and_send(self, frame, mode):
        """
        Takes the raw BGR frame from OpenCV, applies the active mode filter,
        and pushes to the virtual camera.
        """
        output_frame = frame
        
        # Ensure frame is the target size
        if frame.shape[0] != self.height or frame.shape[1] != self.width:
            output_frame = cv2.resize(frame, (self.width, self.height))
            
        if mode == config.MODE_FULL:
            # Send high quality frame directly
            self.last_full_frame = output_frame.copy()
            
        elif mode == config.MODE_REDUCED:
            # Downscale and upscale to purposely reduce bitrate/quality visually to indicate saving bandwidth
            small = cv2.resize(output_frame, (self.width // 4, self.height // 4))
            output_frame = cv2.resize(small, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
            self.last_full_frame = output_frame.copy()
            
        elif mode == config.MODE_FREEZE:
            # Show the last attentive frame
            if self.last_full_frame is not None:
                output_frame = self.last_full_frame.copy()
                
        elif mode == config.MODE_PLACEHOLDER:
            output_frame = self.placeholder_image.copy()

        # Send to pyvirtualcam
        if self.cam:
            try:
                self.cam.send(output_frame)
                self.cam.sleep_until_next_frame()
            except Exception as e:
                logging.error(f"Failed to send frame to pyvirtualcam: {e}")
            
        return output_frame # Return the processed frame for local UI preview window if needed

    def release(self):
        if self.cam:
            self.cam.close()
