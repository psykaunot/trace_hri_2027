import re
import os
import time
import base64
from pathlib import Path
from typing import Dict, Any, Optional, Union, List
try:
    from ollama import ChatResponse, Client
except ModuleNotFoundError:  # pragma: no cover - environment without ollama
    ChatResponse = Client = None
try:
    import httpx
except ModuleNotFoundError:  # pragma: no cover - environment without httpx
    httpx = None


class OllamaWrapper:
    def __init__(self, model_name, remove_think_tags=True):
        if Client is None:
            raise ModuleNotFoundError("Missing required package: ollama")

        # Allow overriding host via OLLAMA_HOST env var
        self.host = os.environ.get('OLLAMA_HOST', 'http://localhost:11434')
        if not self.host.startswith('http'):
            self.host = f'http://{self.host}'
        self.client_timeout = float(os.environ.get('OLLAMA_CLIENT_TIMEOUT', '300'))
        self.client = Client(host=self.host, timeout=self.client_timeout)
        self.model = model_name
        self.remove_think_tags = remove_think_tags
        self.think_mode = self._parse_think_mode()
        self.num_predict_override = self._parse_num_predict()
        self.qwen8b_options = self._get_model_params(model_name)
        if self.num_predict_override is not None:
            self.qwen8b_options["num_predict"] = self.num_predict_override

    def _parse_think_mode(self):
        raw = os.environ.get("OLLAMA_THINK", "").strip().lower()
        if not raw:
            return None
        if raw in {"0", "false", "off", "no"}:
            return False
        if raw in {"1", "true", "on", "yes"}:
            return True
        if raw in {"low", "medium", "high"}:
            return raw
        return None

    def _parse_num_predict(self) -> Optional[int]:
        raw = os.environ.get("OLLAMA_NUM_PREDICT", "").strip()
        if not raw:
            return None
        try:
            value = int(raw)
        except ValueError:
            return None
        return value if value > 0 else None

    def _ensure_server_available(self, timeout_s: float = 3.0) -> None:
        """Ping Ollama server once to ensure availability."""
        try:
            if httpx is None:
                return
            httpx.get(f"{self.host}/api/tags", timeout=timeout_s)
        except Exception as _:
            raise ConnectionError(f"Ollama not reachable at {self.host}")

    def _chat_with_retry(self, model: str, messages: list, options: dict, max_retries: int = 5):
        last_err = None
        for attempt in range(1, max_retries + 1):
            try:
                self._ensure_server_available(timeout_s=3.0)
                return self.client.chat(
                    model=model,
                    messages=messages,
                    options=options,
                    think=self.think_mode,
                )
            except Exception as e:
                last_err = e
                backoff = min(2 * attempt, 10)
                print(f"[OllamaWrapper] Chat attempt {attempt}/{max_retries} failed: {e}. Retrying in {backoff}s...")
                # Recreate client in case connection pool is stale
                try:
                    self.client = Client(host=self.host, timeout=self.client_timeout)
                except Exception:
                    pass
                time.sleep(backoff)
        raise last_err

    def _get_model_params(self, model_name):
        """Get model-specific parameters."""
        model_lower = model_name.lower()

        # DeepSeek R1 models need different parameters
        # R1 generates very long <think> blocks (up to 268K chars observed)
        # Need large context to avoid overflow and degenerate output
        if 'deepseek-r1' in model_lower or 'deepseek:' in model_lower:
            return {
                "temperature": 0.3,
                "top_k": 40,
                "top_p": 0.95,
                "num_ctx": 32768,
                "repeat_penalty": 1.05,
                # No fixed seed - causes degenerate output with R1
            }

        # Default parameters (optimized for Qwen models)
        return {
            "temperature": 0.2,
            "top_k": 30,
            "top_p": 0.9,
            "num_ctx": 3072,
            "repeat_penalty": 1.1,
            "seed": 42
        }
    
    def _chunk_context(self, text: str, max_tokens: int = 2048) -> List[str]:
        words = text.split()
        chunks = []
        current_chunk = []
        current_length = 0
        
        for word in words:
            word_length = len(word) // 4 + 1
            if current_length + word_length > max_tokens and current_chunk:
                chunks.append(' '.join(current_chunk))
                current_chunk = [word]
                current_length = word_length
            else:
                current_chunk.append(word)
                current_length += word_length
        
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks
    
    def _clean_response(self, response_text):
        import re
        import json
        
        # Check if response is JSON first - if so, preserve it
        try:
            json.loads(response_text.strip())
            return response_text.strip()
        except json.JSONDecodeError:
            pass
        
        # Check if response contains JSON structure - find balanced braces
        def extract_json_from_text(text):
            brace_stack = []
            json_start = -1
            
            for i, char in enumerate(text):
                if char == '{':
                    if not brace_stack:
                        json_start = i
                    brace_stack.append(char)
                elif char == '}' and brace_stack:
                    brace_stack.pop()
                    if not brace_stack:
                        json_candidate = text[json_start:i+1]
                        try:
                            json.loads(json_candidate)
                            return json_candidate
                        except json.JSONDecodeError:
                            continue
            return None
        
        json_candidate = extract_json_from_text(response_text)
        if json_candidate:
            return json_candidate
        
        cleaned = response_text

        # Remove DeepSeek-style think tags if present
        cleaned = re.sub(r'<think>.*?</think>', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r'</?think[^>]*>', '', cleaned, flags=re.IGNORECASE)

        # Drop ReAct scaffolding headers if they leaked into the final text
        cleaned = re.sub(r'(?im)^\s*(thought|analysis|reasoning|plan|action|observation|final answer)\s*:\s*.*', '', cleaned)

        # 1) Extract only ANSWER:
        m = re.search(r'(?is)\bANSWER:\s*(.*)', cleaned)
        if m:
            cleaned = m.group(1).strip()
        
        # 2) Strip leading punctuation/space
        cleaned = re.sub(r'^[\.\:\-\s]+', '', cleaned)
        
        # 3) Remove step mentions and object IDs
        cleaned = re.sub(r'(?i)\bstep[s]?\s+\d+(?:\s*,\s*\d+)*\b', 'earlier', cleaned)
        cleaned = re.sub(r'\bStoveBurner-\d+\b', 'stove burner', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'\bCounterTop-\d+\b', 'counter', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'\bSinkBasin-\d+\b', 'sink', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'\bMug-\d+\b', 'mug', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'\bPot-\d+\b', 'pot', cleaned, flags=re.IGNORECASE)
        
        # 4) Remove code-like tokens
        code_tokens = r'\b(toggle_on|toggle_off|put_on|put_in|navigate_to_obj|fill_water_at_object|pick_up)\b'
        cleaned = re.sub(code_tokens, '', cleaned, flags=re.IGNORECASE)
        
        # 5) CRITICAL: Kill speculation/counterfactuals (hard ban list)
        speculation_pattern = r'(?i)\b(should|could|would|might|if\s+|next\s*time|alternative[s]?)\b.*?(?:[.!?]|$)'
        cleaned = re.sub(speculation_pattern, '', cleaned)
        
        # 6) Dequote common object words
        cleaned = re.sub(r"[\"'`](pot|mug|plate|sink|counter|microwave|toaster|stove burner)[\"'`]", r'\1', cleaned, flags=re.IGNORECASE)
        
        # 7) Enforce 3-5 sentences
        sents = re.split(r'(?<=[.!?])\s+', cleaned.strip())
        cleaned = ' '.join(sents[:5]).strip()
        
        # 8) Final tidy
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        
        return cleaned
    

    def _parse_and_execute_action(self, response_text: str, tools: Any) -> Optional[str]:
        """
        Parse LLM response for Action: patterns and execute real tools

        Args:
            response_text: LLM response to parse
            tools: RobotExplainerTools instance

        Returns:
            str: Tool execution result, or None if no action found
        """

        # Look for Action: tool_name(arguments) pattern
        action_pattern = r'Action:\s*(\w+)\s*\(([^)]*)\)'
        match = re.search(action_pattern, response_text)

        if not match:
            return None

        tool_name = match.group(1)
        args_str = match.group(2)

        # Check if tool exists on the tools object
        if not hasattr(tools, tool_name):
            error_msg = f"Error: Tool '{tool_name}' not found. Available tools: {[method for method in dir(tools) if not method.startswith('_')]}"
            return error_msg

        # Parse arguments (key=value format)
        kwargs = {}
        if args_str.strip():
            try:
                # Split by comma, then by =
                for arg in args_str.split(','):
                    if '=' in arg:
                        key, value = arg.split('=', 1)
                        key = key.strip()
                        value = value.strip().strip('"\'')  # Remove quotes

                        # Try to convert to appropriate type
                        if value.isdigit():
                            value = int(value)
                        elif value.lower() in ['true', 'false']:
                            value = value.lower() == 'true'

                        kwargs[key] = value
            except Exception as e:
                error_msg = f"Error parsing arguments '{args_str}': {str(e)}"
                return error_msg

        # Execute the real tool
        try:
            tool_method = getattr(tools, tool_name)
            result = tool_method(**kwargs)
            return str(result)

        except Exception as e:
            error_msg = f"Tool execution failed for {tool_name}: {str(e)}"
            return error_msg
    
    def generate_with_tools(self, system_prompt: str, user_prompt: str, tools: Any, tool_descriptions: list, temperature: float = None) -> str:
        # Build the conversation history
        conversation = [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_prompt}
        ]
        
        options = self.qwen8b_options.copy()
        if temperature is not None:
            options["temperature"] = temperature
        
        system_chunks = self._chunk_context(system_prompt)
        if len(system_chunks) > 1:
            system_prompt = system_chunks[0] + "\n[Context continues in conversation...]" 
        
        conversation[0]['content'] = system_prompt
        
        max_iterations = 5
        iteration = 0
        
        while iteration < max_iterations:
            iteration += 1

            response = self._chat_with_retry(model=self.model, messages=conversation, options=options)
            response_text = self._clean_response(response.message.content)
            
            conversation.append({'role': 'assistant', 'content': response_text})
            
            if 'Action:' not in response_text:
                return response_text
            
            tool_result = self._parse_and_execute_action(response_text, tools)
            
            if tool_result is None:
                return response_text
            
            observation = f"Observation: {tool_result}"
            conversation.append({'role': 'user', 'content': observation})
        
        return response_text

    def _save_conversation_log(self, conversation_log: list):
        """Save conversation log for debugging"""
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = f"react_debug_{timestamp}.txt"
        
        with open(log_file, 'w') as f:
            f.write('\n'.join(conversation_log))

    def run(self, prompt, temperature: float = None, skip_cleaning: bool = False):
        options = self.qwen8b_options.copy()
        if temperature is not None:
            options["temperature"] = temperature

        # For DeepSeek R1 models, modify prompt to get proper output
        system_content = prompt['system']
        user_content = prompt['user']
        if 'deepseek-r1' in self.model.lower():
            # Add explicit output format instruction for R1 models
            user_content = user_content + "\n\nAfter your thinking, provide ONLY the direct answer with no extra formatting."

        response = self._chat_with_retry(
            model=self.model,
            messages=[
                {
                    'role': 'system',
                    'content': system_content,
                },
                {
                    'role': 'user',
                    'content': user_content,
                }
            ],
            options=options
        )
        
        raw_content = response.message.content

        # Debug: print raw response for DeepSeek models to diagnose issues
        if 'deepseek' in self.model.lower():
            print(f"[OllamaWrapper] DeepSeek raw response ({len(raw_content)} chars): '{raw_content[:500]}...'") if len(raw_content) > 500 else print(f"[OllamaWrapper] DeepSeek raw response: '{raw_content}'")
        
        if skip_cleaning:
            # print(f"[OllamaWrapper] Skipping _clean_response, returning raw content")  # Debug output disabled
            return raw_content.strip()
        else:
            clean_content = self._clean_response(raw_content)
            # print(f"[OllamaWrapper] After _clean_response: length={len(clean_content)}")  # Debug output disabled
            # print(f"[OllamaWrapper] Cleaned content: '{clean_content}'")  # Debug output disabled
            return clean_content


class ImageOllamaWrapper(OllamaWrapper):
    """OllamaWrapper that processes ego images for minicpm-v"""
    
    def __init__(self, model_name: str, remove_think_tags: bool = True):
        super().__init__(model_name, remove_think_tags)
        print(f"[ImageOllamaWrapper] Initialized {model_name}")

    def _find_ego_images(self, task_name: str, max_images: int = 50) -> List[str]:
        """Find ego images for task"""
        ego_dir = Path(f"data/{task_name}/ego_img")
        if not ego_dir.exists():
            return []
        
        # Get all image files
        image_files = list(ego_dir.glob('*.png')) + list(ego_dir.glob('*.jpg'))
        
        # Sort by step number
        def extract_step_number(filepath):
            try:
                filename = filepath.stem
                parts = filename.split('_')
                return int(parts[-1])
            except (ValueError, IndexError):
                return 0
        
        sorted_images = sorted(image_files, key=extract_step_number)
        
        # Select evenly spaced images if we have too many
        if len(sorted_images) > max_images:
            indices = [int(i * len(sorted_images) / max_images) for i in range(max_images)]
            selected_images = [sorted_images[i] for i in indices]
        else:
            selected_images = sorted_images
            
        return [str(img) for img in selected_images]

    def encode_image_to_base64(self, image_path: str) -> str:
        """Encode image to base64 for ollama"""
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')

    def generate_with_single_image(self, system_prompt: str, user_prompt: str, image_path: str) -> str:
        """Process a single image - much more reliable"""
        # Encode single image
        with open(image_path, 'rb') as img_file:
            img_data = img_file.read()
            encoded_img = base64.b64encode(img_data).decode('utf-8')

        messages = [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_prompt, 'images': [encoded_img]}
        ]

        options = self.qwen8b_options.copy()
        options.update({
            "temperature": 0.15,
            "num_predict": 256
        })
    
        response = self._chat_with_retry(model=self.model, messages=messages, options=options)
        return self._clean_response(response.message.content)

    def run_with_images(self, prompt: Dict[str, str], image_paths: List[str]) -> str:
        """Run LLM with multiple images (compatibility method)"""
        if not image_paths:
            return self.run(prompt)
        
        # Encode all images
        images = []
        for img_path in image_paths:
            if os.path.exists(img_path):
                images.append(self.encode_image_to_base64(img_path))
        
        # Build message with images
        messages = [
            {
                'role': 'system',
                'content': prompt['system']
            },
            {
                'role': 'user', 
                'content': prompt['user'],
                'images': images
            }
        ]
        
        response = self._chat_with_retry(model=self.model, messages=messages, options=self.qwen8b_options.copy())
        return self._clean_response(response.message.content)

    def generate_with_images(self, system_prompt: str, user_prompt: str, task_name: str, max_images: int = 50) -> str:
        """Generate response using ego images from task execution"""
        ego_image_paths = self._find_ego_images(task_name, max_images)
        
        if not ego_image_paths:
            raise Exception(f"No ego images found for task: {task_name}")
        
        # Encode images
        encoded_images = []
        for img_path in ego_image_paths:
            encoded_images.append(self.encode_image_to_base64(img_path))
        
        enhanced_prompt = f"{user_prompt}\n\nI'm showing you {len(encoded_images)} images from a robot task in CHRONOLOGICAL ORDER."
        
        messages = [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': enhanced_prompt, 'images': encoded_images}
        ]
        
        response = self._chat_with_retry(model=self.model, messages=messages, options=self.qwen8b_options.copy())
        return self._clean_response(response.message.content)

    def generate_with_two_images(self, system_prompt: str, user_prompt: str, image1_path: str, image2_path: str) -> str:
        """Compare two images using the VLM"""
        # Encode both images
        with open(image1_path, 'rb') as img_file:
            img1_data = img_file.read()
            encoded_img1 = base64.b64encode(img1_data).decode('utf-8')

        with open(image2_path, 'rb') as img_file:
            img2_data = img_file.read()
            encoded_img2 = base64.b64encode(img2_data).decode('utf-8')

        messages = [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_prompt, 'images': [encoded_img1, encoded_img2]}
        ]
        
        response = self._chat_with_retry(model=self.model, messages=messages, options=self.qwen8b_options.copy())
        return self._clean_response(response.message.content)
