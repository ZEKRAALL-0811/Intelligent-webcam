import customtkinter as ctk
from PIL import Image
import cv2

try:
    from src import config
except ImportError:
    import config

class FilterGUI:
    def __init__(self, main_app):
        self.main_app = main_app
        
        ctk.set_appearance_mode("System")
        ctk.set_default_color_theme("blue")
        
        self.root = ctk.CTk()
        self.root.title(config.APP_NAME)
        self.root.geometry("450x780")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        
        self._build_ui()
        self.update_stats()
        self.update_video()
        
    def _build_ui(self):
        # Header
        self.lbl_title = ctk.CTkLabel(self.root, text="Intelligent Web Cam Filter", font=ctk.CTkFont(size=20, weight="bold"))
        self.lbl_title.pack(pady=(20, 10))
        
        # Status
        self.lbl_status = ctk.CTkLabel(self.root, text="System: Auto (Running)", font=ctk.CTkFont(size=14))
        self.lbl_status.pack(pady=5)
        
        self.lbl_mode = ctk.CTkLabel(self.root, text="Current Mode: Full", font=ctk.CTkFont(size=14, weight="bold"))
        self.lbl_mode.pack(pady=5)
        
        # Live Video Preview
        self.lbl_video = ctk.CTkLabel(self.root, text="Waiting for camera...", width=320, height=240, fg_color="gray30")
        self.lbl_video.pack(pady=15)
        
        # Overrides Frame
        self.frame_overrides = ctk.CTkFrame(self.root)
        self.frame_overrides.pack(pady=20, padx=20, fill="x")
        
        self.lbl_override = ctk.CTkLabel(self.frame_overrides, text="Manual Override", font=ctk.CTkFont(weight="bold"))
        self.lbl_override.pack(pady=(10, 5))
        
        self.btn_auto = ctk.CTkButton(self.frame_overrides, text="Auto (AI Controlled)", fg_color="green", hover_color="darkgreen", command=lambda: self.set_override(None))
        self.btn_auto.pack(pady=5, padx=20, fill="x")
        
        self.btn_force_full = ctk.CTkButton(self.frame_overrides, text="Force Full Resolution", command=lambda: self.set_override(config.MODE_FULL))
        self.btn_force_full.pack(pady=5, padx=20, fill="x")
        
        self.btn_force_placeholder = ctk.CTkButton(self.frame_overrides, text="Force Placeholder", command=lambda: self.set_override(config.MODE_PLACEHOLDER))
        self.btn_force_placeholder.pack(pady=(5, 10), padx=20, fill="x")
        
        # Stats Frame
        self.frame_stats = ctk.CTkFrame(self.root, fg_color="transparent")
        self.frame_stats.pack(pady=10, fill="x")
        
        self.lbl_cv_score = ctk.CTkLabel(self.frame_stats, text="MediaPipe CV Score: 0.00")
        self.lbl_cv_score.pack()
        
        self.lbl_llm_score = ctk.CTkLabel(self.frame_stats, text="Ollama LLM Score: 0.00")
        self.lbl_llm_score.pack()
        
    def set_override(self, mode):
        # Tell the backend's decision engine to lock to a specific mode
        self.main_app.decision_engine.set_override(mode)
        if mode:
            self.lbl_status.configure(text=f"System: Manual Override")
        else:
            self.lbl_status.configure(text="System: Auto (Running)")
            
    def update_stats(self):
        """Periodically refreshes UI labels with current values from the main app."""
        try:
            cv_score = self.main_app.current_cv_score
            llm_score = self.main_app.current_llm_score
            mode = self.main_app.current_mode
            
            self.lbl_cv_score.configure(text=f"MediaPipe CV Score: {cv_score:.2f}")
            self.lbl_llm_score.configure(text=f"Ollama LLM Score: {llm_score:.2f}")
            self.lbl_mode.configure(text=f"Current Mode: {mode}")
        except Exception:
            pass
            
        # UI refresh rate
        self.root.after(1000, self.update_stats)

    def update_video(self):
        """Displays the latest processed frame from the backend inside the GUI."""
        try:
            if hasattr(self.main_app, 'current_preview_frame') and self.main_app.current_preview_frame is not None:
                frame = self.main_app.current_preview_frame
                
                # Convert BGR (OpenCV) to RGB (Tkinter/PIL)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb_frame)
                
                # Compute preview dimensions
                h, w = rgb_frame.shape[:2]
                preview_w = 360
                preview_h = int(h * (preview_w / w))
                
                ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(preview_w, preview_h))
                self.lbl_video.configure(image=ctk_img, text="")
        except Exception:
            pass
            
        self.root.after(33, self.update_video) # Update approx 30 FPS

    def on_close(self):
        self.main_app.stop()
        self.root.destroy()
        
    def start(self):
        self.root.mainloop()
