"""
LLM Interface for querying models and extracting layer activations.
"""

import torch
import json
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
from typing import Dict, List, Optional, Tuple
import numpy as np


class JSONCompletionStoppingCriteria(StoppingCriteria):
    """Stop generation when a valid JSON object is detected."""

    def __init__(self, tokenizer, input_length: int, rating_info: Dict):
        self.tokenizer = tokenizer
        self.input_length = input_length
        self.rating_info = rating_info

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        """Check if we have a complete valid JSON."""
        # Decode only the generated portion (skip input)
        generated_ids = input_ids[0][self.input_length:]
        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)

        # Quick check: must have at least one opening and closing brace
        if '{' not in generated_text or '}' not in generated_text:
            return False

        # Try to find and parse first JSON
        json_start = generated_text.find('{')
        if json_start == -1:
            return False

        # Find matching closing brace
        brace_count = 0
        json_end = -1
        for i in range(json_start, len(generated_text)):
            if generated_text[i] == '{':
                brace_count += 1
            elif generated_text[i] == '}':
                brace_count -= 1
                if brace_count == 0:
                    json_end = i + 1
                    break

        if json_end == -1:
            return False

        # Try to parse the JSON
        try:
            json_str = generated_text[json_start:json_end]
            response = json.loads(json_str)

            # Validate required fields
            if 'predicted_rating' not in response or 'explanation' not in response:
                return False

            # Validate rating range
            rating = float(response['predicted_rating'])
            min_r = self.rating_info['min_rating']
            max_r = self.rating_info['max_rating']
            if not (min_r <= rating <= max_r):
                return False

            # Valid JSON found, stop generation
            return True

        except (json.JSONDecodeError, ValueError, KeyError):
            return False


class ActivationExtractor:
    """Hook-based activation extractor for transformer models."""

    def __init__(self, model, layer_indices: Optional[List[int]] = None):
        self.model = model
        self.activations = {}
        self.hooks = []

        # Get the layers container - different models use different attributes
        self.layers = self._get_model_layers()

        # Determine which layers to extract
        if layer_indices is None or layer_indices == "all":
            self.layer_indices = list(range(len(self.layers)))
        else:
            self.layer_indices = layer_indices

        # Register hooks
        self._register_hooks()

    def _get_model_layers(self):
        """Get the layers from the model, handling different architectures."""
        # Try common layer locations
        # Gemma3: model.model.language_model.layers
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'language_model') and hasattr(self.model.model.language_model, 'layers'):
            print(f"  Found {len(self.model.model.language_model.layers)} layers at: model.model.language_model.layers")
            return self.model.model.language_model.layers
        # Qwen, Llama, etc: model.model.layers
        elif hasattr(self.model, 'model') and hasattr(self.model.model, 'layers'):
            print(f"  Found {len(self.model.model.layers)} layers at: model.model.layers")
            return self.model.model.layers
        # GPT-2: model.transformer.h
        elif hasattr(self.model, 'transformer') and hasattr(self.model.transformer, 'h'):
            print(f"  Found {len(self.model.transformer.h)} layers at: model.transformer.h")
            return self.model.transformer.h
        # T5, BART: model.model.decoder.layers
        elif hasattr(self.model, 'model') and hasattr(self.model.model, 'decoder') and hasattr(self.model.model.decoder, 'layers'):
            print(f"  Found {len(self.model.model.decoder.layers)} layers at: model.model.decoder.layers")
            return self.model.model.decoder.layers
        else:
            # Last resort: search for ModuleLists
            if hasattr(self.model, 'model'):
                for attr_name in dir(self.model.model):
                    if not attr_name.startswith('_'):
                        try:
                            attr = getattr(self.model.model, attr_name)
                            if isinstance(attr, torch.nn.ModuleList) and len(attr) > 10:  # At least 10 layers
                                print(f"  Found {len(attr)} layers at: model.model.{attr_name}")
                                return attr
                        except:
                            pass
            raise AttributeError(f"Could not find layers in model. Model type: {type(self.model)}")

    def _register_hooks(self):
        """Register forward hooks on model layers."""
        for idx in self.layer_indices:
            layer = self.layers[idx]

            def hook_fn(module, input, output, layer_idx=idx):
                # Store the output activation (hidden states)
                if isinstance(output, tuple):
                    activation = output[0]
                else:
                    activation = output
                self.activations[f'layer_{layer_idx}'] = activation.detach().cpu()

            hook = layer.register_forward_hook(hook_fn)
            self.hooks.append(hook)

    def clear(self):
        """Clear stored activations."""
        self.activations = {}

    def remove_hooks(self):
        """Remove all hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    def get_activations(self) -> Dict[str, torch.Tensor]:
        """Get stored activations."""
        return self.activations.copy()


class LLMInterface:
    """Interface for querying LLMs and extracting activations."""

    def __init__(self, model_path: str, device: str = "auto",
                 temperature: float = 0.7, max_new_tokens: int = 150,
                 max_retries: int = 3, retry_temperature: float = 0.3,
                 rating_info: Optional[Dict] = None):
        """
        Initialize LLM interface.

        Args:
            model_path: Path or name of the model
            device: Device to load model on
            temperature: Sampling temperature for generation
            max_new_tokens: Maximum tokens to generate
            max_retries: Maximum retries for malformed responses
            retry_temperature: Temperature to use for retries
            rating_info: Dict with min_rating, max_rating, unique_ratings
        """
        print(f"Loading model: {model_path}")

        self.model_path = model_path
        self.device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        # Set padding side to left for decoder-only models (required for batch processing)
        if self.tokenizer.padding_side != 'left':
            print("  Setting tokenizer padding_side='left' for decoder-only model")
            self.tokenizer.padding_side = 'left'

        # Set pad token if not already set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            print(f"  Set pad_token to eos_token: {self.tokenizer.eos_token}")

        # Load model with memory optimization
        print("Loading model with device_map='auto' and low_cpu_mem_usage=True")
        load_kwargs = dict(
            device_map="auto",           # Automatically distribute across GPU/CPU
            low_cpu_mem_usage=True,      # Reduce CPU RAM usage during loading
            dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
            trust_remote_code=True
        )
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
        except ValueError:
            # Multimodal model (e.g. Ministral-3-14B with vision encoder)
            print("  AutoModelForCausalLM failed, retrying with AutoModelForImageTextToText")
            self.model = AutoModelForImageTextToText.from_pretrained(model_path, **load_kwargs)

        # Note: With device_map="auto", we don't need to manually move the model
        # The device attribute is kept for compatibility but actual device placement
        # is handled by accelerate

        self.model.eval()
        self.extractor = None

        # Generation parameters
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.max_retries = max_retries
        self.retry_temperature = retry_temperature

        # Rating range information
        self.rating_info = rating_info if rating_info else {
            'min_rating': 1.0,
            'max_rating': 5.0,
            'unique_ratings': [1.0, 2.0, 3.0, 4.0, 5.0]
        }

    def _is_reasoning_model(self) -> bool:
        """Return True if the model is a reasoning model that emits <think> blocks."""
        lower = self.model_path.lower()
        return ("deepseek" in lower and ("r1" in lower or "distill" in lower)) or \
               ("qwq" in lower)

    def build_prompt(self, user_model: List[Dict], test_item: Dict,
                    dataset_type: str = "movie") -> str:
        """
        Build prompt for rating prediction.

        Args:
            user_model: List of items in user profile
            test_item: Item to rate
            dataset_type: Type of items (movie, book, product)

        Returns:
            Formatted prompt string
        """
        # Build user profile description
        min_r = self.rating_info['min_rating']
        max_r = self.rating_info['max_rating']
        unique_ratings = self.rating_info['unique_ratings']

        profile_items = []
        for item in user_model:
            profile_items.append(f"- {item['item_name']}: {item['rating']}")

        profile_str = "\n".join(profile_items)

        # Format unique ratings for display
        if len(unique_ratings) <= 10:
            rating_values_str = ", ".join(str(r) for r in unique_ratings)
        else:
            rating_values_str = f"{min_r} to {max_r}"

        prompt_content = f"""Given the following {dataset_type}s in the user model, rate the following {dataset_type}: {test_item['item_name']}

User's rated {dataset_type}s:
{profile_str}

Rating scale: {min_r} to {max_r}
Valid rating values: {rating_values_str}

IMPORTANT: Reply ONLY with a JSON object in this exact format. Do NOT output any thinking, reasoning, or internal monologue. Do NOT use <think> tags. Just the JSON:
{{"predicted_rating": <number in the valid rating scale>, "explanation": "<brief explanation>"}}
"""

        # Apply chat template if available
        if self.tokenizer.chat_template:
            messages = [
                {"role": "system", "content": "You are a recommender system. Output only valid JSON. Do not output reasoning or thinking blocks."},
                {"role": "user", "content": prompt_content}
            ]
            try:
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False  # Disable thinking for Qwen3 models
                )
            except Exception as e:
                print(f"Warning: Failed to apply chat template with system message: {e}. Retrying without system message.")
                messages = [{"role": "user", "content": prompt_content}]
                try:
                    prompt = self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False  # Disable thinking for Qwen3 models
                    )
                except Exception as e2:
                    print(f"Warning: Failed to apply chat template: {e2}. Falling back to raw prompt.")
                    return prompt_content

            # For reasoning models (DeepSeek R1, QwQ), prefill an empty <think> block
            # so the model skips the thinking phase and outputs the answer directly.
            if self._is_reasoning_model():
                prompt += "<think>\n\n</think>\n"

            return prompt

        return prompt_content

    def _generate_response(self, inputs: Dict, temperature: float) -> str:
        """
        Generate text response from inputs.

        Args:
            inputs: Tokenized inputs
            temperature: Sampling temperature

        Returns:
            Generated text
        """
        # Create stopping criteria to stop at first valid JSON
        input_length = inputs['input_ids'].shape[1]
        stopping_criteria = StoppingCriteriaList([
            JSONCompletionStoppingCriteria(
                self.tokenizer,
                input_length,
                self.rating_info
            )
        ])
        
        # Use tokenizer pad_token_id if available, otherwise eos_token_id
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=pad_id,
                eos_token_id=self.tokenizer.eos_token_id,
                stopping_criteria=stopping_criteria,
            )

        # Decode only the generated portion (skip input prompt)
        generated_ids = outputs[0][input_length:]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True)

    def _parse_json_response(self, response_text: str) -> Optional[Dict]:
        """
        Parse JSON response from LLM output.
        Extracts the first valid JSON object found, even if response contains multiple copies.

        Args:
            response_text: Raw text response

        Returns:
            Parsed dict with predicted_rating and explanation, or None if failed
        """
        # Try to find the first JSON object in response
        json_start = response_text.find('{')

        if json_start == -1:
            print(f"  ERROR: No JSON found in response")
            print(f"  Full response text ({len(response_text)} chars):")
            print(f"  '{response_text}'")
            print()
            return None

        # Find the matching closing brace for the first opening brace
        # This handles the case where there are multiple JSON objects
        brace_count = 0
        json_end = -1
        for i in range(json_start, len(response_text)):
            if response_text[i] == '{':
                brace_count += 1
            elif response_text[i] == '}':
                brace_count -= 1
                if brace_count == 0:
                    json_end = i + 1
                    break

        if json_end == -1:
            print(f"  ERROR: No matching closing brace found")
            print(f"  Full response text ({len(response_text)} chars):")
            print(f"  '{response_text}'")
            print()
            return None

        try:
            json_str = response_text[json_start:json_end]
            print(f"  DEBUG: Extracted first JSON (chars {json_start}-{json_end}): '{json_str}'")

            response = json.loads(json_str)

            # Validate required fields
            if 'predicted_rating' not in response:
                print(f"  Warning: Missing 'predicted_rating' in response")
                print(f"  Response keys: {list(response.keys())}")
                return None

            if 'explanation' not in response:
                print(f"  Warning: Missing 'explanation' in response")
                print(f"  Response keys: {list(response.keys())}")
                return None

            # Validate rating range
            rating = float(response['predicted_rating'])
            min_r = self.rating_info['min_rating']
            max_r = self.rating_info['max_rating']
            if not (min_r <= rating <= max_r):
                print(f"  Warning: Rating {rating} outside valid range [{min_r}, {max_r}]")
                return None

            return response

        except (json.JSONDecodeError, ValueError, KeyError) as e:
            print(f"  ERROR: JSON parsing failed")
            print(f"  Exception: {e}")
            print(f"  Full response text ({len(response_text)} chars):")
            print(f"  '{response_text}'")
            print(f"  Attempted to parse: '{json_str}'")
            print()
            return None

    def query_with_activations(self, prompt: str,
                              extract_layers: Optional[List[int]] = None) -> Tuple[Optional[Dict], Optional[Dict[str, np.ndarray]]]:
        """
        Query LLM and extract layer activations with retry logic.

        Args:
            prompt: Input prompt
            extract_layers: Layer indices to extract, or None/"all" for all layers

        Returns:
            response: Parsed JSON response with predicted_rating and explanation, or None if failed
            activations: Dictionary mapping layer names to activation arrays, or None if response failed
        """
        # Setup activation extractor
        self.extractor = ActivationExtractor(self.model, extract_layers)

        # Tokenize input
        # When using device_map, model.device might not exist or be distributed
        # Get the device of the first parameter instead
        first_device = next(self.model.parameters()).device
        inputs = self.tokenizer(prompt, return_tensors="pt").to(first_device)

        response = None
        last_response_text = None

        # Try with retries
        for attempt in range(self.max_retries):
            # Use lower temperature for retries
            current_temp = self.temperature if attempt == 0 else self.retry_temperature

            if attempt > 0:
                print(f"  Retry {attempt}/{self.max_retries - 1} with temperature={current_temp}")
            else:
                print(f"  Attempt {attempt + 1}/{self.max_retries} with temperature={current_temp}")

            # Generate response
            response_text = self._generate_response(inputs, current_temp)
            last_response_text = response_text
            print(f"  Generated {len(response_text)} characters")

            # Parse JSON
            parsed_response = self._parse_json_response(response_text)

            if parsed_response is not None:
                response = parsed_response
                if attempt > 0:
                    print(f"  ✓ Successfully parsed on attempt {attempt + 1}")
                break

        # If all retries failed, clean up and return None
        if response is None:
            print(f"  ✗ All {self.max_retries} attempts failed. Skipping this prediction.")
            self.extractor.clear()
            self.extractor.remove_hooks()
            self.extractor = None
            return None, None

        # Get activations and convert to numpy
        # Convert to float32 first to prevent overflow in numpy calculations
        activations_dict = self.extractor.get_activations()
        activations_np = {
            layer_name: tensor.float().numpy()  # Convert to float32 before numpy
            for layer_name, tensor in activations_dict.items()
        }

        # Clean up
        self.extractor.clear()
        self.extractor.remove_hooks()
        self.extractor = None

        return response, activations_np

    def query_batch_with_activations(self, prompts: List[str],
                                     extract_layers: Optional[List[int]] = None,
                                     batch_size: int = 8) -> List[Tuple[Optional[Dict], Optional[Dict[str, np.ndarray]]]]:
        """
        Query LLM with a batch of prompts and extract layer activations.
        More efficient than processing one-by-one due to GPU parallelization.

        Args:
            prompts: List of input prompts
            extract_layers: Layer indices to extract, or None/"all" for all layers
            batch_size: Number of prompts to process simultaneously

        Returns:
            List of (response, activations) tuples, one per prompt.
            response: Parsed JSON response or None if failed
            activations: Dictionary mapping layer names to activation arrays (with batch dim removed), or None
        """
        results = []

        # Process in batches
        for batch_start in range(0, len(prompts), batch_size):
            batch_end = min(batch_start + batch_size, len(prompts))
            batch_prompts = prompts[batch_start:batch_end]

            print(f"  Processing batch {batch_start//batch_size + 1} ({len(batch_prompts)} prompts)")

            # Setup activation extractor
            self.extractor = ActivationExtractor(self.model, extract_layers)

            # Tokenize batch with padding
            first_device = next(self.model.parameters()).device
            inputs = self.tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,  # Pad to longest sequence in batch
                truncation=True,  # Prevent excessive memory usage
                max_length=2048  # Reasonable max length
            ).to(first_device)

            # Store original sequence lengths (before padding) for each example
            # This is needed to extract only the real tokens, not padding tokens
            attention_mask = inputs['attention_mask']
            seq_lengths = attention_mask.sum(dim=1).cpu().numpy()  # Length of each sequence

            # Generate responses for entire batch
            # Use lower temperature for more consistent results with batching
            current_temp = self.retry_temperature

            # Use tokenizer pad_token_id if available
            pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    temperature=current_temp,
                    do_sample=current_temp > 0,
                    pad_token_id=pad_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    # Note: Stopping criteria would need to be batch-aware, so we skip it for batches
                    # and rely on max_new_tokens and eos_token instead
                )

            # Decode each response in the batch
            batch_responses = []
            for i in range(len(batch_prompts)):
                # Get the original prompt length for this example
                prompt_length = seq_lengths[i]

                # Decode only the generated portion (skip input prompt)
                generated_ids = outputs[i][prompt_length:]
                response_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)

                # Parse JSON
                parsed_response = self._parse_json_response(response_text)
                batch_responses.append(parsed_response)

            # Get activations and split by batch
            activations_dict = self.extractor.get_activations()

            # For each example in batch, extract its activations
            batch_activations = []
            for i in range(len(batch_prompts)):
                if batch_responses[i] is None:
                    # If parsing failed, return None for activations too
                    batch_activations.append(None)
                else:
                    # Extract activations for this example
                    # activations_dict contains tensors of shape [batch_size, seq_len, hidden_dim]
                    # We need to extract the i-th example
                    example_activations = {}
                    for layer_name, tensor in activations_dict.items():
                        # Get activations for example i, excluding padding tokens
                        # tensor shape: [batch_size, seq_len, hidden_dim]
                        seq_len = int(seq_lengths[i])
                        example_tensor = tensor[i, -seq_len:, :]  # [seq_len, hidden_dim] - only real tokens (left-padded)

                        # Convert to numpy float32
                        example_activations[layer_name] = example_tensor.float().cpu().numpy()

                    batch_activations.append(example_activations)

            # Clean up extractor for this batch
            self.extractor.clear()
            self.extractor.remove_hooks()
            self.extractor = None

            # Add results for this batch
            for response, activations in zip(batch_responses, batch_activations):
                results.append((response, activations))

            # Clear CUDA cache between batches to prevent OOM
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return results

    def cleanup(self):
        """Clean up model resources."""
        if self.extractor:
            self.extractor.remove_hooks()
        del self.model
        del self.tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
