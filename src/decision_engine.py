try:
    from src import config
except ImportError:
    import config

class DecisionEngine:
    def __init__(self):
        self.mode = config.MODE_FULL
        self.distracted_frames = 0
        self.attentive_frames = 0
        self.user_override = None # Can be forced by GUI to a specific mode

    def evaluate(self, cv_score, llm_score):
        """
        Combines fast CV score and slow LLM score.
        Uses hysteresis to prevent flickering between modes.
        """
        
        if self.user_override:
            return self.user_override

        # Determine raw attention status for this frame
        attentive = True
        
        # 1. Primary real-time check via fast CV logic
        if cv_score < config.CV_ATTENTION_THRESHOLD:
            attentive = False
            
        # 2. Strong override from LLM - if LLM recently flagged as distracted
        if llm_score < config.LLM_CONFIDENCE_THRESHOLD:
            attentive = False
            
        # Hysteresis counter
        if not attentive:
            self.distracted_frames += 1
            self.attentive_frames = 0
            
            if self.distracted_frames > config.SMOOTHING_FRAMES:
                self.mode = config.DEFAULT_MODE_ON_DISTRACTION
        else:
            self.attentive_frames += 1
            self.distracted_frames = 0
            
            # Need slight hysteresis to come back to Full, preventing immediate bounce-back
            if self.attentive_frames > (config.SMOOTHING_FRAMES // 2):
                self.mode = config.MODE_FULL
                
        return self.mode
        
    def set_override(self, mode):
        """Sets a manual override mode (e.g., forcing Placeholder). Pass None to resume auto."""
        self.user_override = mode
