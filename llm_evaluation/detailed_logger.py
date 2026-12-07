import json
import time
import csv
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime


class DetailedLogger:
    """Comprehensive logging for planning attempts and evaluation metrics"""

    def __init__(self, base_output_dir: Path, task_name: str):
        self.base_output_dir = Path(base_output_dir)
        self.task_name = task_name
        self.session_start_time = time.time()
        self.attempt_logs = []

        # Create logs directory
        self.logs_dir = self.base_output_dir / 'detailed_logs'
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def log_planning_attempt(self, attempt_data: Dict[str, Any]) -> None:
        """Log a single planning attempt with detailed information"""
        timestamp = datetime.now().isoformat()

        attempt_log = {
            "timestamp": timestamp,
            "session_time_elapsed": time.time() - self.session_start_time,
            **attempt_data
        }

        self.attempt_logs.append(attempt_log)

        # Save individual attempt log
        attempt_file = self.logs_dir / f'attempt_{attempt_data.get("attempt", "unknown")}_{int(time.time())}.json'
        with open(attempt_file, 'w') as f:
            json.dump(attempt_log, f, indent=2)

    def log_execution_outcome(self, success: bool, failure_step: Optional[str] = None,
                            failure_reason: Optional[str] = None, duration: Optional[float] = None) -> None:
        """Log the outcome of plan execution"""
        execution_log = {
            "timestamp": datetime.now().isoformat(),
            "success": success,
            "failure_step": failure_step,
            "failure_reason": failure_reason,
            "duration_seconds": duration,
            "session_time_elapsed": time.time() - self.session_start_time
        }

        # Add to latest attempt log if exists
        if self.attempt_logs:
            self.attempt_logs[-1]["execution_outcome"] = execution_log

        # Save execution outcome separately
        execution_file = self.logs_dir / f'execution_outcome_{int(time.time())}.json'
        with open(execution_file, 'w') as f:
            json.dump(execution_log, f, indent=2)

    def save_comprehensive_log(self, planning_summary: Dict[str, Any],
                             qa_pairs: List[Dict[str, Any]],
                             model_info: Dict[str, str]) -> str:
        """Save comprehensive session log with all details"""
        comprehensive_log = {
            "session_info": {
                "task_name": self.task_name,
                "start_time": datetime.fromtimestamp(self.session_start_time).isoformat(),
                "end_time": datetime.now().isoformat(),
                "total_duration_seconds": time.time() - self.session_start_time,
                **model_info
            },
            "planning_attempts": self.attempt_logs,
            "planning_summary": planning_summary,
            "qa_evaluation": {
                "total_questions": len(qa_pairs),
                "questions_and_scores": qa_pairs
            },
            "metrics_summary": self._calculate_metrics_summary(qa_pairs)
        }

        # Save comprehensive log
        log_file = self.logs_dir / f'comprehensive_log_{int(time.time())}.json'
        with open(log_file, 'w') as f:
            json.dump(comprehensive_log, f, indent=2)

        return str(log_file)

    def _calculate_metrics_summary(self, qa_pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate summary metrics from QA pairs"""
        if not qa_pairs:
            return {"no_data": True}

        # Extract all evaluation scores
        factual_scores = []
        coverage_scores = []
        response_scores = []

        for qa in qa_pairs:
            eval_data = qa.get('evaluation', {})
            if isinstance(eval_data, dict):
                if 'factual_accuracy' in eval_data and eval_data['factual_accuracy'] >= 0:
                    factual_scores.append(eval_data['factual_accuracy'])
                if 'information_completeness' in eval_data and eval_data['information_completeness'] >= 0:
                    coverage_scores.append(eval_data['information_completeness'])
                if 'response_compatibility' in eval_data and eval_data['response_compatibility'] >= 0:
                    response_scores.append(eval_data['response_compatibility'])

        def safe_mean(scores: List[float]) -> float:
            return sum(scores) / len(scores) if scores else -1.0

        return {
            "factual_accuracy": {
                "mean": safe_mean(factual_scores),
                "count": len(factual_scores),
                "scores": factual_scores
            },
            "information_completeness": {
                "mean": safe_mean(coverage_scores),
                "count": len(coverage_scores),
                "scores": coverage_scores
            },
            "response_compatibility": {
                "mean": safe_mean(response_scores),
                "count": len(response_scores),
                "scores": response_scores
            }
        }

    def append_to_csv_summary(self, csv_path: str,
                            planning_summary: Dict[str, Any],
                            qa_pairs: List[Dict[str, Any]],
                            model_info: Dict[str, str],
                            task_success: bool = False,
                            first_failure_reason: Optional[str] = None) -> None:
        """Append session summary to CSV file for batch analysis"""

        metrics = self._calculate_metrics_summary(qa_pairs)

        # Prepare CSV row data
        row_data = {
            'timestamp': datetime.now().isoformat(),
            'task_name': self.task_name,
            'robot_model': model_info.get('robot_model', 'unknown'),
            'base_reasoning_model': model_info.get('base_reasoning_model', 'unknown'),
            'summariser_model': model_info.get('summariser_model', 'unknown'),
            'total_attempts': planning_summary.get('total_attempts', 0),
            'successful_attempts': planning_summary.get('successful_attempts', 0),
            'failed_attempts': planning_summary.get('failed_attempts', 0),
            'exploration_used': planning_summary.get('exploration_used', False),
            'final_outcome': planning_summary.get('final_outcome', 'unknown'),
            'task_success': task_success,
            'first_failure_reason': first_failure_reason or 'none',
            'session_duration_seconds': time.time() - self.session_start_time,
            'total_candidates_generated': planning_summary.get('total_candidates_generated', 0),
            'temperatures_used': str(planning_summary.get('temperatures_used', [])),
            'factual_accuracy_mean': metrics.get('factual_accuracy', {}).get('mean', -1.0),
            'factual_accuracy_count': metrics.get('factual_accuracy', {}).get('count', 0),
            'information_completeness_mean': metrics.get('information_completeness', {}).get('mean', -1.0),
            'response_compatibility_mean': metrics.get('response_compatibility', {}).get('mean', -1.0),
            'total_questions_processed': len(qa_pairs)
        }

        # Create CSV file with headers if it doesn't exist
        csv_file = Path(csv_path)
        csv_file.parent.mkdir(parents=True, exist_ok=True)

        file_exists = csv_file.exists()

        with open(csv_file, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=row_data.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(row_data)

    def create_per_attempt_log(self) -> str:
        """Create a detailed per-attempt log file"""
        attempt_details = []

        for i, attempt in enumerate(self.attempt_logs):
            detail = {
                "attempt_index": i,
                "timestamp": attempt.get("timestamp"),
                "config": attempt.get("config", {}),
                "outcome": attempt.get("outcome"),
                "candidates_generated": attempt.get("candidates_generated", 0),
                "selection_info": attempt.get("selection_info", {}),
                "failed_step": attempt.get("failed_step"),
                "failure_cause": attempt.get("failure_cause"),
                "execution_outcome": attempt.get("execution_outcome", {}),
                "duration_info": {
                    "session_time_elapsed": attempt.get("session_time_elapsed", 0)
                }
            }
            attempt_details.append(detail)

        # Save detailed attempt log
        attempts_file = self.logs_dir / f'per_attempt_details_{int(time.time())}.json'
        with open(attempts_file, 'w') as f:
            json.dump({
                "task_name": self.task_name,
                "total_attempts": len(attempt_details),
                "attempt_details": attempt_details
            }, f, indent=2)

        return str(attempts_file)