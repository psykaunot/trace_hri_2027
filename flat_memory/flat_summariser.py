"""Generate one native flat execution-memory record per saved step."""

import os
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import re


class FlatSummariser:
    """
    Flat memory summariser that combines all information into a single summary.

    Creates a single record combining observations, actions, goals and failures
    containing sensor data, context, critical events, and task reasoning in one structure.
    """

    def __init__(self, output_dir: str, llm_wrapper):
        """
        Args:
            output_dir (str): Directory to save flat summaries
            llm_wrapper: LLM wrapper (GeminiWrapper or OllamaWrapper)
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.llm_wrapper = llm_wrapper
        self.object_normalization = {
            "stoveburner": "stove burner",
            "countertop": "counter",
            "sinkbasin": "sink",
            "coffeemachine": "coffee machine",
            "microwave": "microwave",
            "fridge": "fridge",
            "refrigerator": "fridge"
        }
        self.verb_normalization = {
            "navigate_to_obj": "navigate",
            "pick_up": "pick up",
            "put_on": "put on",
            "put_in": "put in",
            "toggle_on": "toggle on",
            "toggle_off": "toggle off"
        }

    def _calculate_distances(self, agent_pos: Dict, objects: List[Dict]) -> Dict[str, float]:
        """Calculate distances from agent to all visible objects"""
        distances = {}
        agent_position = np.array([agent_pos['x'], agent_pos['z']])

        for obj in objects:
            if obj.get('visible', False):
                obj_position = np.array([obj['position']['x'], obj['position']['z']])
                distance = np.linalg.norm(agent_position - obj_position)
                distances[obj['objectType']] = round(distance, 3)

        return distances

    def _extract_relationships(self, objects: List[Dict]) -> Dict[str, List[str]]:
        """Extract spatial relationships between objects"""
        relationships = {}

        for obj in objects:
            obj_type = obj['objectType']

            if obj.get('parentReceptacles'):
                relationships[f"{obj_type}_contained_in"] = obj['parentReceptacles']

            if obj.get('receptacleObjectIds'):
                contained_objects = []
                for other_obj in objects:
                    if other_obj['objectId'] in obj['receptacleObjectIds']:
                        contained_objects.append(other_obj['objectType'])
                if contained_objects:
                    relationships[f"{obj_type}_contains"] = contained_objects

        return relationships

    def _normalize_object(self, name: str) -> str:
        """Normalize object tokens (strip ids, unify naming)."""
        if not name:
            return ""
        base = re.sub(r'-\d+$', '', str(name)).replace('_', '').lower()
        return self.object_normalization.get(base, base.replace('  ', ' ').strip())

    def _normalize_verb(self, verb: str) -> str:
        """Normalize verb tokens to a concise form."""
        if not verb:
            return ""
        key = verb.lower().strip()
        return self.verb_normalization.get(key, key.replace('_', ' '))

    def _action_counts(self, actions_history: List[Dict]) -> Dict[str, int]:
        """Aggregate key action counts from history."""
        counts = {"navigate": 0, "pick_up": 0, "put_down": 0, "toggle": 0}
        for entry in actions_history or []:
            verb = self._normalize_verb(entry.get("action", ""))
            if "navigate" in verb or "go to" in verb or verb == "navigate":
                counts["navigate"] += 1
            if "pick" in verb or "grab" in verb:
                counts["pick_up"] += 1
            if "put" in verb or "place" in verb:
                counts["put_down"] += 1
            if "toggle" in verb or "turn on" in verb or "turn off" in verb:
                counts["toggle"] += 1
        return counts

    def _failure_reason(self, taskUtil=None, action_result: Dict = None, actions_history: List[Dict] = None) -> str:
        """Derive a concise failure/success reason."""
        if taskUtil and hasattr(taskUtil, 'gt_failure') and taskUtil.gt_failure:
            return taskUtil.gt_failure.get('gt_failure_reason', '') or "failure reason not specified"
        if action_result and not action_result.get('success', True):
            return action_result.get('error', '') or action_result.get('error_details', '') or "action failed without explicit error"
        if actions_history:
            failures = [a for a in actions_history if not a.get('success', True)]
            if failures:
                return f"{len(failures)} action(s) failed, including {failures[0].get('action', 'unknown')}"
        return ""

    def _get_action_context(self, taskUtil=None) -> Dict[str, Any]:
        """Extract action and plan context"""
        context = {
            "current_step": getattr(taskUtil, 'counter', 0),
            "current_action": "unknown",
            "plan_info": None
        }

        if taskUtil and hasattr(taskUtil, 'current_plan') and taskUtil.current_plan:
            plan_steps = []
            for i, action in enumerate(taskUtil.current_plan, 1):
                if isinstance(action, tuple):
                    action_str = f"{action[0]}({', '.join(map(str, action[1:]))})"
                elif isinstance(action, str) and ',' in action:
                    parts = [part.strip() for part in action.split(',')]
                    action_type = parts[0]
                    if len(parts) > 1:
                        objects = parts[1:]
                        action_str = f"{action_type}({', '.join(objects)})"
                    else:
                        action_str = action_type
                else:
                    action_str = str(action).strip()
                plan_steps.append(f"{i}. {action_str}")

            context["plan_info"] = {
                "total_steps": len(taskUtil.current_plan),
                "plan_content": '\n'.join(plan_steps)
            }

            if hasattr(taskUtil, 'current_plan_step_index'):
                current_index = taskUtil.current_plan_step_index
                if 0 <= current_index < len(taskUtil.current_plan):
                    current_planned = taskUtil.current_plan[current_index]
                    if isinstance(current_planned, tuple):
                        context["current_action"] = f"{current_planned[0]}({', '.join(map(str, current_planned[1:]))})"
                    elif isinstance(current_planned, str) and ',' in current_planned:
                        parts = [part.strip() for part in current_planned.split(',')]
                        action_type = parts[0]
                        if len(parts) > 1:
                            objects = parts[1:]
                            context["current_action"] = f"{action_type}({', '.join(objects)})"
                        else:
                            context["current_action"] = action_type
                    else:
                        context["current_action"] = str(current_planned).strip()

        return context

    def _get_failure_context(self, taskUtil=None) -> Dict[str, Any]:
        """Extract failure context"""
        failure_context = {}

        if not taskUtil:
            return failure_context

        try:
            if hasattr(taskUtil, 'chosen_failure') and taskUtil.chosen_failure:
                failure_context.update({
                    "failure_type": taskUtil.chosen_failure,
                    "failure_injected": getattr(taskUtil, 'failure_added', False),
                    "failures_history": getattr(taskUtil, 'failures_already_injected', [])
                })

                if hasattr(taskUtil, 'gt_failure') and taskUtil.gt_failure:
                    failure_context.update({
                        "gt_failure_reason": taskUtil.gt_failure.get('gt_failure_reason', ''),
                        "gt_failure_step": taskUtil.gt_failure.get('gt_failure_step', '')
                    })

                if hasattr(taskUtil, 'failure_injection_params') and taskUtil.failure_injection_params:
                    failure_context["failure_parameters"] = taskUtil.failure_injection_params

        except Exception as e:
            print(f"[WARNING] Could not extract failure context: {e}")

        return failure_context

    def generate_flat_summary(self, metadata: Dict, step_counter: int, taskUtil=None,
                            action_result: Dict = None, actions_history: List[Dict] = None) -> Dict[str, Any]:
        """
        Generate a single flat summary combining all information.

        Args:
            metadata: Current step metadata from AI2-THOR
            step_counter: Current step number
            taskUtil: Task utility object containing plan and execution info
            action_result: Result of the action executed
            actions_history: History of actions performed

        Returns:
            Dict containing flat summary structure
        """

        # Extract all data
        agent_data = metadata.get('agent', {})
        objects = metadata.get('objects', [])
        visible_objects = [obj for obj in objects if obj.get('visible', False)]
        _pickupable_ids = {obj['objectId'] for obj in objects if obj.get('pickupable', False)}
        _arm_held_ids = set(((metadata or {}).get("arm") or {}).get("heldObjects", [])) & _pickupable_ids

        # Compile all information into flat structure
        # Task status and failure/success reasons
        task_goal = getattr(taskUtil, 'nl_instruction', 'unknown') if taskUtil else 'unknown'
        normalized_goal = task_goal.strip()
        failure_reason = self._failure_reason(taskUtil, action_result, actions_history)
        task_completed = bool(getattr(taskUtil, 'task_success', False) or getattr(taskUtil, 'task_completed', False))

        flat_data = {
            "step_number": step_counter,
            "timestamp": time.time(),

            # Sensor and environment data
            "agent_position": agent_data.get('position', {}),
            "agent_rotation": agent_data.get('rotation', {}),
            "held_objects": [obj['objectType'] for obj in objects if obj.get('isPickedUp', False) or obj.get('objectId', '') in _arm_held_ids],
            "visible_objects": [obj['objectType'] for obj in visible_objects],
            "object_distances": self._calculate_distances(agent_data['position'], visible_objects),
            "spatial_relationships": self._extract_relationships(objects),

            # Action and plan context
            "action_context": {
                "action_attempted": action_result.get('action', 'unknown') if action_result else 'unknown',
                "action_success": action_result.get('success', True) if action_result else True,
                "error_message": action_result.get('error', '') if action_result else ''
            },
            "plan_context": self._get_action_context(taskUtil),

            # Failure and critical events
            "failure_context": self._get_failure_context(taskUtil),
            "is_replanning": getattr(taskUtil, 'replan', False) if taskUtil else False,

            # Task-level information
            "task_goal": normalized_goal,
            "task_status": "completed" if task_completed else "not completed",
            "failure_reason": failure_reason,
            "actions_completed": len(actions_history) if actions_history else 0,
            "action_counts": self._action_counts(actions_history or []),
            "subgoal_status": [
                {
                    "name": self._normalize_verb(a.get("action", "")),
                    "status": "success" if a.get("success", False) else "failed",
                    "reason": failure_reason if not a.get("success", False) else ""
                } for a in actions_history or []
            ],
            "verified_actions": [
                {
                    "action": self._normalize_verb(a.get("action", "")),
                    "success": a.get("success", False),
                    "objects_involved": [self._normalize_object(o) for o in a.get("objects_involved", []) or []],
                    "step": a.get("step", 0)
                } for a in actions_history or []
            ]
        }

        # Generate LLM summary of the flat data
        prompt = {
            'system': """You are summarizing robot execution data in a flat, unified format.
            Combine sensor data, context, actions, and task information into a concise summary.
            Speak neutrally about executed actions (no emotions or speculation).""",

            'user': f"""Summarize the current state and actions:

Step: {step_counter}
Current Action: {flat_data['action_context']['action_attempted']}
Action Status: {'Success' if flat_data['action_context']['action_success'] else 'Failed'}
Agent Position: {flat_data['agent_position']}
Held Objects: {flat_data['held_objects']}
Visible Objects: {len(flat_data['visible_objects'])} objects visible
Task Goal: {flat_data['task_goal']}
Plan Progress: {flat_data['plan_context']['current_step']} steps completed

Provide a brief natural language summary of what happened and the current state.
Include the task goal, whether it was completed, action counts (navigate/pick up/put down/toggle),
and a one-sentence reason for success or failure if applicable."""
        }

        try:
            llm_summary = self.llm_wrapper.run(prompt=prompt)
        except Exception as e:
            print(f"[WARNING] LLM summary generation failed: {e}")
            llm_summary = f"Step {step_counter}: {flat_data['action_context']['action_attempted']}"

        # Create complete flat summary
        complete_summary = {
            "summary_type": "flat",
            "step": step_counter,
            "timestamp": time.time(),
            "flat_summary": {
                "raw_data": flat_data,
                "llm_summary": llm_summary
            },
            "summary_metadata": {
                "generation_method": "flat_llm_based",
                "llm_model": getattr(self.llm_wrapper, 'model_name', 'unknown'),
                "processing_time": time.time()
            }
        }

        return complete_summary

    def save_flat_summary(self, step_counter: int, summary_data: Dict):
        """Save flat summary to JSON file"""

        output_file = self.output_dir / f"step_{step_counter}_flat_summary.json"

        with open(output_file, 'w') as f:
            json.dump(summary_data, f, indent=2, default=str)

        print(f"[INFO] Saved flat summary for step {step_counter}")

        return summary_data
