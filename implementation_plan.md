# AI-Based System for Intelligent Webcam Stream Filtering

Implement a lightweight, local, privacy-first AI application to filter webcam streams based on user attention using a hybrid MediaPipe and Ollama Llama 3.2 Vision pipeline.

## User Review Required

Please review the proposed architecture and file structure below. Let me know if you are satisfied with this structure or if you'd like to adjust any components.

## Proposed Changes

We will implement the system following the phases you defined. Below is the proposed file structure:

### Environment and Setup
- Create a `requirements.txt` file based on the tech stack you defined.

### Core Modules
We will split the functionality cleanly into modular files inside a `src/` directory.

#### [NEW] [requirements.txt](file:///d:/Intelligent Web Cam/requirements.txt)
Dependencies such as `opencv-python`, `mediapipe`, `numpy`, `pillow`, `pyvirtualcam`, `customtkinter`, `ollama`, and `pynput`.

#### [NEW] [src/main.py](file:///d:/Intelligent Web Cam/src/main.py)
Entry point initializing the camera capture, the CV pipeline, the LLM background thread, the decision state machine, and the GUI.

#### [NEW] [src/cv_engine.py](file:///d:/Intelligent Web Cam/src/cv_engine.py)
MediaPipe Face Mesh pipeline for landmarks, gaze, head pose, blink, and mouth movement to generate an instant 0-1 attention score.

#### [NEW] [src/llm_engine.py](file:///d:/Intelligent Web Cam/src/llm_engine.py)
Ollama Llama 3.2 Vision integration. Grabs frames via background thread, prompts `llama3.2-vision:11b` for a JSON evaluation of attention, and returns it.

#### [NEW] [src/decision_engine.py](file:///d:/Intelligent Web Cam/src/decision_engine.py)
State machine to combine the real-time CV score with the periodic LLM score and output the desired mode (Full, Reduced, Freeze, Placeholder).

#### [NEW] [src/video_filter.py](file:///d:/Intelligent Web Cam/src/video_filter.py)
Takes the current frame and decision engine mode, adjusts FPS/resolution, freezes, or swaps the frame, then writes to `pyvirtualcam`.

#### [NEW] [src/gui.py](file:///d:/Intelligent Web Cam/src/gui.py)
System interface handling the start/stop controls, sensitivity sliders, sampling rate adjustments, and manual overrides.

#### [NEW] [src/config.py](file:///d:/Intelligent Web Cam/src/config.py)
Stores global configuration values like default thresholds, sampling rates, and camera index.

#### [NEW] [src/utils.py](file:///d:/Intelligent Web Cam/src/utils.py)
Helper functions such as frame encoding for base64 sending to Ollama.

## Open Questions

1.  **GUI Framework Options**: The requirements suggest `customtkinter` or `PyQt6 system tray`. I propose starting with `customtkinter` as it's typically easier to bundle into a single executable without massive bloat, though `PyQt6` has a simpler system tray integration. Does `customtkinter` sound good?
2.  **Virtual Camera Backend**: `pyvirtualcam` on Windows requires a backend like OBS Virtual Camera to be installed. I will add this to the setup instructions/requirements, but please confirm if you have OBS Virtual Camera already installed for testing.
3.  **Camera Selection**: By default, it will capture camera `0`. Do you want me to include camera index selection in the GUI directly, or just as a setting in a config file for now?

## Verification Plan

### Automated & Manual Verification
- We will iteratively build and verify each phase.
- **Phase 1-3:** Build the core logic (CV, LLM, Decision rules) and use `cv2.imshow` to preview the output before plugging into `pyvirtualcam`.
- **Phase 4:** We will ensure the `pyvirtualcam` properly projects the OpenCV frames to the virtual camera device.
- **Phase 5:** Ensure that the GUI allows live-tweaking of the thresholds and correctly passes the state to the rendering pipeline.
- The user will then manually evaluate the pipeline in Zoom/Teams using the Virtual Camera and verify the bandwidth reduction features.
