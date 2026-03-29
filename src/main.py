import cv2
import threading
import time
import logging
import sys
import os

# Add parent directory to path to allow absolute imports from src
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from src import config
    from src.cv_engine import CVEngine
    from src.llm_engine import LLMEngine
    from src.decision_engine import DecisionEngine
    from src.video_filter import VideoFilter
    from src.gui import FilterGUI
except ImportError as e:
    print(f"Import Error: {e}")
    sys.exit(1)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class Application:
    def __init__(self):
        self.running = True
        
        # 0. Ensure models are downloaded (REQUIRED for MediaPipe Tasks)
        from src.download_models import check_and_download_models
        success = check_and_download_models()
        if not success:
            logging.error("Failed to download required MediaPipe models. App will exit.")
            sys.exit(1)

        # State variables for UI
        self.current_cv_score = 0.0
        self.current_llm_score = 1.0
        self.current_mode = config.MODE_FULL
        
        # System engines
        self.cv_engine = CVEngine()
        self.llm_engine = LLMEngine()
        self.decision_engine = DecisionEngine()
        self.video_filter = VideoFilter()
        
        self.capture = None
        self.camera_thread = None
        
        # Start AI background thread
        self.llm_engine.start()

    def start_camera_loop(self):
        """Initializes OpenCV and runs the main processing loop in a separate thread."""
        self.capture = cv2.VideoCapture(config.CAMERA_INDEX)
        
        # Request specific resolution
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        self.capture.set(cv2.CAP_PROP_FPS, config.TARGET_FPS)
        
        if not self.capture.isOpened():
            logging.error(f"Failed to open camera index {config.CAMERA_INDEX}")
            return
            
        logging.info("Camera started. Pipeline active.")
        
        self.camera_thread = threading.Thread(target=self._run_pipeline, daemon=True)
        self.camera_thread.start()
        
    def _run_pipeline(self):
        fps_delay = 1.0 / config.TARGET_FPS
        
        while self.running and self.capture.isOpened():
            start_time = time.time()
            
            ret, frame = self.capture.read()
            if not ret:
                time.sleep(0.1)
                continue
                
            # 1. Fast CV eval
            cv_score, annotated_frame, metrics = self.cv_engine.process_frame(frame)
            self.current_cv_score = cv_score
            
            # 2. Update LLM with frame if it's sampling time
            self.llm_engine.set_frame(frame)
            
            # 3. Get latest LLM score
            llm_score = self.llm_engine.get_latest_score()
            self.current_llm_score = llm_score
            
            # 4. Decide output mode
            self.current_mode = self.decision_engine.evaluate(cv_score, llm_score)
            
            # 5. Filter and send to virtual camera
            # In a real build, we probably don't want to show the tracked landmarks to other people,
            # so we use the raw frame.
            output_frame = frame
            
            self.current_preview_frame = self.video_filter.process_and_send(output_frame, self.current_mode)
            
            # Optional debug window
            if hasattr(config, "SHOW_DEBUG_WINDOW") and config.SHOW_DEBUG_WINDOW:
                cv2.imshow("AI Tracking Debug", annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    self.running = False
            
            # Cap FPS
            processing_time = time.time() - start_time
            sleep_time = max(0, fps_delay - processing_time)
            if sleep_time > 0:
                time.sleep(sleep_time)

    def stop(self):
        logging.info("Shutting down Application...")
        self.running = False
        
        self.llm_engine.stop()
        
        if self.capture:
            self.capture.release()
            
        self.cv_engine.release()
        self.video_filter.release()
        
def main():
    app = Application()
    app.start_camera_loop()
    
    # Run the GUI on the main thread
    # CustomTkinter loops block until closed
    try:
        gui = FilterGUI(app)
        gui.start()
    except Exception as e:
        logging.error(f"GUI Error: {e}")
        app.stop()
    
if __name__ == "__main__":
    main()
