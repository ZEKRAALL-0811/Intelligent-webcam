import base64
import cv2
import json

def encode_frame_to_base64(frame, max_dimension=640, quality=80):
    """
    Converts an OpenCV BGR frame to a base64 string
    suitable for Ollama Vision API.
    
    Args:
        frame: The OpenCV BGR frame array
        max_dimension: Downscales the max side to this value for faster inference
        quality: JPEG compression quality (0-100)
    """
    if frame is None:
        return ""
    
    # Calculate aspect-ratio retaining size
    h, w = frame.shape[:2]
    if max(h, w) > max_dimension:
        if w > h:
            new_w = max_dimension
            new_h = int(h * (max_dimension / w))
        else:
            new_h = max_dimension
            new_w = int(w * (max_dimension / h))
        resized = cv2.resize(frame, (new_w, new_h))
    else:
        resized = frame

    # Encode to JPEG in memory
    _, buffer = cv2.imencode('.jpg', resized, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    
    # Convert to base64
    return base64.b64encode(buffer).decode('utf-8')

def parse_llm_json_response(response_text):
    """
    Carefully extracts and parses JSON from the LLM text output.
    Attempts to handle markdown code blocks or conversational wrappers.
    """
    if not response_text:
        return None
        
    try:
        # Find first '{' and last '}'
        start_idx = response_text.find('{')
        end_idx = response_text.rfind('}')
        
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            json_str = response_text[start_idx:end_idx+1]
            return json.loads(json_str)
        else:
            return None
    except json.JSONDecodeError:
        return None
