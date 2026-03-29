import threading
import time
import logging

try:
    from src import config, utils
except ImportError:
    import config
    import utils

# Optional import, allows running the app without ollama installed if purely using CV
try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False
    logging.warning("Ollama library not found. LLM integration will be disabled.")

class LLMEngine:
    def __init__(self):
        self.model = config.OLLAMA_MODEL
        self.last_score = 1.0 # Default to fully attentive
        self.last_check_time = 0
        self.running = False
        self.thread = None
        self.frame_to_process = None
        self.lock = threading.Lock()
        
    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.thread.start()
        
    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join()
            
    def set_frame(self, frame):
        """Called frequently from the main loop; safely grabs frames to process if time interval has passed."""
        current_time = time.time()
        if current_time - self.last_check_time > config.LLM_SAMPLING_RATE:
            with self.lock:
                self.frame_to_process = frame.copy() if frame is not None else None

    def _worker_loop(self):
        while self.running:
            frame = None
            with self.lock:
                if hasattr(self, 'frame_to_process') and self.frame_to_process is not None:
                    frame = self.frame_to_process
                    self.frame_to_process = None # Clear it for next sample

            if frame is not None:
                self._analyze_frame(frame)
                self.last_check_time = time.time()
            
            time.sleep(0.1) # Small sleep to prevent maxing CPU
            
    def _analyze_frame(self, frame):
        if not OLLAMA_AVAILABLE:
            return

        base64_image = utils.encode_frame_to_base64(frame)
        if not base64_image:
            return

        current_timestamp = time.time()
        prompt = (
            f"[ID: {current_timestamp}] You are an AI analyzing a webcam frame for a video meeting. "
            "Please rate the person's attention looking at the screen/camera from 0.0 to 1.0. "
            "1.0 means highly attentive and looking towards the meeting. "
            "0.0 means looking away, working on something else, or absent entirely. "
            "Respond ONLY with valid JSON exactly in this format: "
            "{\"attention_level\": <float>, \"reason\": \"<short explanation>\"}"
        )
        
        try:
            logging.info("Sending picture to llava-phi3...")
            # Send to Ollama via the python client (using vision model)
            response = ollama.chat(
                model=self.model,
                messages=[{
                    "role": "user",
                    "content": prompt,
                    "images": [base64_image]
                }],
                format="json"
            )
            
            response_content = response.get('message', {}).get('content', '')
            parsed_json = utils.parse_llm_json_response(response_content)
            
            if parsed_json and 'attention_level' in parsed_json:
                with self.lock:
                    self.last_score = float(parsed_json['attention_level'])
                    
                logging.info(f"LLM Reasoning: {parsed_json}")
            else:
                logging.warning(f"Failed to parse LLM JSON: {response_content}")
                
        except Exception as e:
            logging.error(f"Error querying Ollama LLM: {e}")
            
    def get_latest_score(self):
        """Returns the latest LLM evaluated attention score."""
        with self.lock:
            return self.last_score
