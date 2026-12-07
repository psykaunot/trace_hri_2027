"""
Purpose: Handle None values for trust/transparency/understanding during individual Q&A evaluation
"""

import json
import os
from datetime import datetime
import time
from typing import Dict, Any
from pathlib import Path
import numpy as np

class EvaluationResultsManager:
    
    def _convert_numpy_types(self, obj):
        """Convert numpy types to native Python types for JSON serialization"""
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: self._convert_numpy_types(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_numpy_types(item) for item in obj]
        else:
            return obj
    def __init__(self, task_name):
        self.task_name = task_name
        # Prefer explicit per-run directory if provided via environment
        run_out_env = os.environ.get('RUN_OUTPUT_DIR')
        if run_out_env:
            base_dir = Path(run_out_env)
        else:
            base_dir = Path(f"data/{task_name}")
        # Ensure base exists
        base_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir = base_dir / "evaluation_results"
        self.results_dir.mkdir(parents=True, exist_ok=True)
        print(f"[EvaluationResultsManager] Created evaluation results directory: {self.results_dir}")
    
    def save_question_evaluation(self, question_id: int, question: str, explanation: str, 
                                explanation_quality: Dict = None, 
                                trust: Any = None, transparency: Any = None, 
                                understanding: Any = None, extra: Dict[str, Any] = None):
        """
        Save evaluation results for a single question-explanation pair.
        Now focuses on objective metrics only.
        """

        # Build the result structure with objective metrics
        objective_metrics = {
            "factual_accuracy": explanation_quality.get("factual_accuracy", -1) if explanation_quality else -1,
            "information_completeness": explanation_quality.get("information_completeness", -1) if explanation_quality else -1,
            "explanation_behavior_consistency": explanation_quality.get("explanation_behavior_consistency", -1) if explanation_quality else -1,
            "response_compatibility": explanation_quality.get("response_compatibility", -1) if explanation_quality else -1
        }
        
        # Compute overall score as average of valid metrics
        metrics = [
            objective_metrics.get('factual_accuracy'),
            objective_metrics.get('information_completeness'),
            objective_metrics.get('explanation_behavior_consistency'),
            objective_metrics.get('response_compatibility'),
        ]
        valid_scores = [m for m in metrics if m is not None and m >= 0]
        overall = sum(valid_scores) / len(valid_scores) if valid_scores else -1
        objective_metrics["overall_score"] = overall
        
        result = {
            "question_id": question_id,
            "question": question,
            "explanation": explanation,
            "timestamp": time.time(),
            "evaluations": {
                "objective_metrics": objective_metrics
            }
        }
        debug_info = explanation_quality.get("debug") if explanation_quality else None
        if debug_info:
            result["evaluations"]["debug"] = debug_info
        
        # Add extra information if provided
        if extra and isinstance(extra, dict):
            result.update(extra)

        # Save to file
        filename = f"question_{question_id}_evaluation.json"
        self.evaluations_dir = self.results_dir
        self.evaluations_dir.mkdir(parents=True, exist_ok=True)
        filepath = self.evaluations_dir / filename

        with open(filepath, 'w') as f:
            json.dump(self._convert_numpy_types(result), f, indent=2)

        return filepath
    
    def save_session_summary(self, session_data):
        """Save complete session summary with session-level evaluation results"""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"session_summary_{timestamp}.json"
        filepath = self.results_dir / filename
        
        # Build session summary
        summary = {
            "metadata": {
                "timestamp": timestamp,
                "task_name": self.task_name,
                "evaluation_methodology": "Individual explanation quality (objective metrics only)"
            },
            "session_data": session_data
        }
        
        with open(filepath, 'w') as f:
            json.dump(self._convert_numpy_types(summary), f, indent=2)
        
        print(f"Saved session summary: {filepath}")
        return filepath
