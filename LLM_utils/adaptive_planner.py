import os
import re
import json
from typing import List, Dict, Any, Tuple, Optional
from LLM_utils.task2plan import LLMPlannerWithLocations
from utils.serialization_utils import json_load
from utils.global_constants import prompts_file


class AdaptiveLLMPlanner(LLMPlannerWithLocations):
    """Planner with attempt-based temperature ladder and precondition heuristics"""

    def __init__(self, llm_wrapper, logger=None):
        super().__init__(llm_wrapper)
        self.attempt_count = 0
        self.max_attempts = 5
        self.plan_log = []  # Track all attempts and their outcomes
        self.logger = logger

    def reset_attempts(self):
        """Reset attempt counter for a new task"""
        self.attempt_count = 0
        self.plan_log = []

    def get_temperature_config(self, attempt: int) -> Dict[str, Any]:
        """Get LLM configuration for the given attempt"""
        if attempt <= 2:
            # Attempts 0-2: deterministic planning
            return {
                "temperature": 0.2,
                "top_p": 0.9,
                "top_k": 30,
                "num_candidates": 1,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0
            }
        elif attempt == 3:
            # Attempt 3: moderate exploration with 6 candidates
            return {
                "temperature": 0.6,
                "top_p": 0.9,
                "top_k": 40,
                "num_candidates": 6,
                "presence_penalty": 0.3,
                "frequency_penalty": 0.4
            }
        elif attempt == 4:
            # Attempt 4: high exploration with 8 candidates
            return {
                "temperature": 0.8,
                "top_p": 0.9,
                "top_k": 50,
                "num_candidates": 8,
                "presence_penalty": 0.3,
                "frequency_penalty": 0.4
            }
        else:
            raise ValueError(f"Exceeded maximum attempts ({self.max_attempts})")

    def add_precondition_heuristics(self, prompt_dict: Dict[str, str]) -> Dict[str, str]:
        """No-op: precondition examples are now in prompts.json directly"""
        return prompt_dict.copy()

    def generate_plan_candidates(self, prompt_dict: Dict[str, str], config: Dict[str, Any]) -> List[List[str]]:
        """Generate multiple plan candidates based on config"""
        candidates = []
        num_candidates = config["num_candidates"]

        # Prepare prompt with heuristics
        prompt = self.add_precondition_heuristics(prompt_dict)

        for i in range(num_candidates):
            try:
                # skip_cleaning=True: _clean_response strips action names like navigate_to_obj
                # which corrupts plan tuples. Planning output must not be cleaned.
                response = self.llm_wrapper.run(
                    prompt,
                    temperature=config["temperature"],
                    skip_cleaning=True
                )

                # Extract plan steps — search only in the answer portion to avoid
                # matching plan tuples that appear in the <think>...</think> block.
                if '</think>' in response:
                    answer_part = response.split('</think>')[-1]
                else:
                    # Think block was truncated (max tokens hit before </think>).
                    # The plan may appear multiple times in the reasoning. Use only
                    # the last occurrence starting from "1." to avoid duplication.
                    plan_starts = [m.start() for m in re.finditer(r'^\s*1\.\s*\(', response, re.MULTILINE)]
                    answer_part = response[plan_starts[-1]:] if plan_starts else response

                pattern = r'^\d+\.\s*(\(.*?\))'
                steps = re.findall(pattern, answer_part, re.MULTILINE)

                if not steps:
                    # Try unnumbered format
                    pattern = r'\(.*?\)'
                    steps = re.findall(pattern, answer_part)

                # Validate extracted steps - reject malformed actions
                # Valid format: (action, object) or (action, object, location)
                # Allow zero-argument actions like (crouch) and (stand) as well as
                # the standard (action, arg[, arg2]) forms.
                valid_action_pattern = r'^\([a-zA-Z_]+(?:,\s*[a-zA-Z][a-zA-Z0-9_\s]*(?:,\s*[a-zA-Z][a-zA-Z0-9_\s]*)?)?\)$'
                validated_steps = [s for s in steps if re.match(valid_action_pattern, s.strip())]

                if validated_steps:
                    candidates.append(validated_steps)

            except Exception as e:
                print(f"[AdaptivePlanner] Failed to generate candidate {i+1}: {e}")
                continue

        return candidates

    def evaluate_plan_feasibility(self, plan: List[str], world_model: Any, goal: str) -> Dict[str, Any]:
        """Evaluate plan feasibility and estimate cost/success probability"""
        # Simple heuristic evaluation - can be extended with domain knowledge
        score = {
            "feasible": True,
            "cost": len(plan),  # Number of steps
            "risk_factors": [],
            "estimated_progress": 1.0
        }

        # Check for common risk patterns
        plan_str = " ".join(plan).lower()

        if "pick_up" in plan_str and plan_str.count("pick_up") > plan_str.count("put_"):
            score["risk_factors"].append("hand_occupancy")
            score["cost"] += 2

        # IMPROVED: Track gripper state through entire plan to catch constraint violations
        holding_object = None
        for idx, step in enumerate(plan):
            step_lower = step.lower()

            # Detect pick_up actions
            if "pick_up" in step_lower:
                if holding_object is not None:
                    score["risk_factors"].append(f"double_pickup_at_step_{idx+1}")
                    score["cost"] += 5
                # Track that gripper is now occupied (simplified - just track True/False)
                holding_object = True

            # Detect put_in/put_on actions
            elif "put_in" in step_lower or "put_on" in step_lower:
                if holding_object is None:
                    score["risk_factors"].append(f"put_without_pickup_at_step_{idx+1}")
                    score["cost"] += 5
                holding_object = None

            # Detect open_obj/close_obj - require empty gripper
            elif "open_obj" in step_lower or "close_obj" in step_lower:
                if holding_object is not None:
                    score["risk_factors"].append(f"open_while_holding_at_step_{idx+1}")
                    score["cost"] += 10  # High penalty - this is a hard constraint violation
                    score["feasible"] = False  # Mark as infeasible

            # Detect slice_obj - knife auto-drops
            elif "slice_obj" in step_lower:
                holding_object = None

        # Prefer shorter plans with fewer risk factors
        score["cost"] += len(score["risk_factors"]) * 2

        # Validate that object types referenced in plan steps exist in the world model.
        # This catches wrong-task plans (e.g. "heat soup" replanned for "warm pan").
        if world_model and isinstance(world_model, list):
            world_obj_types = {entry.split('.')[0].strip() for entry in world_model if entry}
            for step in plan:
                for arg in re.findall(r',\s*([A-Z][a-zA-Z0-9_]*)', step):
                    base_type = arg.split('-')[0]
                    if not any(
                        wo.startswith(base_type) or base_type.startswith(wo)
                        for wo in world_obj_types
                    ):
                        score["risk_factors"].append(f"unknown_object_{arg}")
                        score["cost"] += 20
                        score["feasible"] = False

        return score

    def select_best_candidate(self, candidates: List[List[str]], world_model: Any, goal: str) -> Tuple[List[str], Dict[str, Any]]:
        """Select the best candidate from the generated plans"""
        if not candidates:
            raise ValueError("No valid plan candidates generated")

        # FIXED: Always evaluate candidates, even if there's only one
        # This ensures constraint validation runs for single-candidate plans
        evaluations = []
        for i, plan in enumerate(candidates):
            eval_result = self.evaluate_plan_feasibility(plan, world_model, goal)
            eval_result["candidate_id"] = i
            eval_result["plan"] = plan
            evaluations.append(eval_result)

        # Select candidate with lowest cost among feasible ones
        feasible_candidates = [e for e in evaluations if e["feasible"]]
        if feasible_candidates:
            best = min(feasible_candidates, key=lambda x: x["cost"])
            reason = "cost_optimization" if len(candidates) > 1 else "single_candidate_validated"
        else:
            # If no feasible candidates, select one with highest estimated progress
            best = max(evaluations, key=lambda x: x["estimated_progress"])
            reason = "best_progress_despite_issues"

        selection_info = {
            "reason": reason,
            "cost": best["cost"],
            "risk_factors": best["risk_factors"],
            "total_candidates": len(candidates),
            "feasible_candidates": len(feasible_candidates)
        }

        return best["plan"], selection_info

    def decompose_task(self, nl_instruction: str, world_model: Any) -> List[str]:
        """Task decomposition with temperature ladder"""
        if self.attempt_count >= self.max_attempts:
            raise ValueError(f"Maximum planning attempts ({self.max_attempts}) exceeded")

        config = self.get_temperature_config(self.attempt_count)

        replacements = {
            '[NL_INSTRUCTION]': nl_instruction,
            '[GLOBAL_OBJECTS]': str(world_model)
        }
        prompt = self.prepare_prompt(replacements,
                                     agent=self.planning_agents['planner-object-locations'])

        print(f"[AdaptivePlanner] Attempt {self.attempt_count}: temp={config['temperature']}, candidates={config['num_candidates']}")

        # Generate plan candidates
        candidates = self.generate_plan_candidates(prompt, config)

        if not candidates:
            attempt_log = {
                "attempt": self.attempt_count,
                "config": config,
                "outcome": "failed_generation",
                "candidates_generated": 0
            }
            self.plan_log.append(attempt_log)
            self.attempt_count += 1
            raise ValueError(f"Failed to generate any valid plan candidates at attempt {self.attempt_count-1}")

        # Select best candidate
        selected_plan, selection_info = self.select_best_candidate(candidates, world_model, nl_instruction)

        # Check if selected plan passes validation
        if selection_info.get("feasible_candidates", 0) == 0 and self.attempt_count < self.max_attempts - 1:
            # All candidates failed validation and we have attempts left - reject and retry
            print(f"[AdaptivePlanner] All {len(candidates)} candidates failed validation. Risk factors: {selection_info['risk_factors']}")
            print(f"[AdaptivePlanner] Rejecting plan and retrying with higher temperature...")

            attempt_log = {
                "attempt": self.attempt_count,
                "config": config,
                "outcome": "failed_validation",
                "candidates_generated": len(candidates),
                "selection_info": selection_info,
                "rejected_plan": selected_plan
            }
            self.plan_log.append(attempt_log)

            if self.logger:
                self.logger.log_planning_attempt(attempt_log)

            self.attempt_count += 1
            # Retry with next temperature level
            return self.decompose_task(nl_instruction, world_model)

        # Log this attempt
        attempt_log = {
            "attempt": self.attempt_count,
            "config": config,
            "outcome": "success" if selection_info.get("feasible_candidates", 0) > 0 else "accepted_despite_issues",
            "candidates_generated": len(candidates),
            "selection_info": selection_info,
            "selected_plan": selected_plan
        }
        self.plan_log.append(attempt_log)

        # Log to detailed logger if available
        if self.logger:
            self.logger.log_planning_attempt(attempt_log)

        self.attempt_count += 1

        return self._fix_open_before_pick(selected_plan)

    def _fix_open_before_pick(self, plan: List[str]) -> List[str]:
        """Reorder plan so open_obj precedes pick_up when gripper would be occupied.

        qwen3:8b frequently ignores the open-before-pick constraint in prompts.
        This deterministic post-pass corrects the order without re-querying the LLM.

        Only applies in ARM mode: in standard iTHOR the gripper can open objects
        while holding something, so the plan order from task_plans.json is kept as-is.

        Correct output for store-in-container (arm mode):
          (nav Container)(open Container)(nav Item)(pick Item)(put_in Item Container)(close Container)
        """
        if os.environ.get('ARM_AGENT', '0') != '1':
            return plan
        def _parse(step):
            m = re.match(r'\(\s*(\w+)\s*,\s*(\w+)(?:\s*,\s*(\w+))?\s*\)', step.strip())
            return (m.group(1), m.group(2), m.group(3)) if m else (None, None, None)

        holding = None
        pickup_idx = None
        pickup_obj = None

        for i, step in enumerate(plan):
            act, obj, _ = _parse(step)
            if act == "pick_up":
                holding = obj
                pickup_idx = i
                pickup_obj = obj
            elif act in ("put_in", "put_on"):
                holding = None
                pickup_idx = None
                pickup_obj = None
            elif act == "open_obj" and holding is not None and pickup_idx is not None:
                container_obj = obj

                # Find navigate_to_obj for container between pick_up and open_obj
                nav_container_idx = None
                for j in range(pickup_idx, i):
                    a, o, _ = _parse(plan[j])
                    if a == "navigate_to_obj" and o == container_obj:
                        nav_container_idx = j
                        break

                # Find navigate_to_obj for pickup_obj immediately before pick_up
                nav_pickup_idx = None
                if pickup_idx > 0:
                    a, o, _ = _parse(plan[pickup_idx - 1])
                    if a == "navigate_to_obj" and o == pickup_obj:
                        nav_pickup_idx = pickup_idx - 1

                start_of_open_block = nav_container_idx if nav_container_idx is not None else i
                start_of_pick_block = nav_pickup_idx if nav_pickup_idx is not None else pickup_idx

                # pre: everything before nav-to-pickup-item
                pre = plan[:start_of_pick_block]
                # open_block: [nav Container] + [open Container]
                open_block = plan[start_of_open_block:i + 1]
                # nav_item_block: [nav Item] (to be placed just before pick_up)
                nav_item_block = plan[start_of_pick_block:pickup_idx]
                # pick block: just pick_up
                pick_block = [plan[pickup_idx]]
                # post: everything after open_obj
                post = plan[i + 1:]

                corrected = pre + open_block + nav_item_block + pick_block + post
                print(f"[AdaptivePlanner] Fixed open-before-pick: moved open_obj({container_obj}) "
                      f"before pick_up({pickup_obj})")
                return corrected

        return plan

    def replan(self, nl_instruction: str, old_plan: List[str], world_model: Any,
              robot_state: Any, failed_step: str, failure_cause: str) -> List[str]:
        """Replanning with temperature ladder"""
        if self.attempt_count >= self.max_attempts:
            raise ValueError(f"Maximum planning attempts ({self.max_attempts}) exceeded")

        config = self.get_temperature_config(self.attempt_count)

        replacements = {
            '[NL_INSTRUCTION]': nl_instruction,
            '[OLD_PLAN]': str(old_plan),
            '[GLOBAL_OBJECTS]': str(world_model),
            '[ROBOT_STATE]': str(robot_state),
            '[FAILED-ACTION]': failed_step,
            '[FAIL-CAUSE]': failure_cause
        }
        prompt = self.prepare_prompt(replacements,
                                     agent=self.planning_agents['replanner'])

        print(f"[AdaptivePlanner] Replan attempt {self.attempt_count}: temp={config['temperature']}, candidates={config['num_candidates']}")
        print(f"[AdaptivePlanner] Failed step: {failed_step}, Cause: {failure_cause}")

        # Generate plan candidates
        candidates = self.generate_plan_candidates(prompt, config)

        if not candidates:
            attempt_log = {
                "attempt": self.attempt_count,
                "config": config,
                "outcome": "failed_replan_generation",
                "candidates_generated": 0,
                "failed_step": failed_step,
                "failure_cause": failure_cause
            }
            self.plan_log.append(attempt_log)
            self.attempt_count += 1
            raise ValueError(f"Failed to generate any valid replan candidates at attempt {self.attempt_count-1}")

        # Select best candidate
        selected_plan, selection_info = self.select_best_candidate(candidates, world_model, nl_instruction)

        # Log this attempt
        attempt_log = {
            "attempt": self.attempt_count,
            "config": config,
            "outcome": "replan_success",
            "candidates_generated": len(candidates),
            "selection_info": selection_info,
            "selected_plan": selected_plan,
            "failed_step": failed_step,
            "failure_cause": failure_cause
        }
        self.plan_log.append(attempt_log)

        # Log to detailed logger if available
        if self.logger:
            self.logger.log_planning_attempt(attempt_log)

        self.attempt_count += 1

        return selected_plan

    def get_planning_log(self) -> List[Dict[str, Any]]:
        """Get the complete log of all planning attempts"""
        return self.plan_log.copy()

    def get_planning_summary(self) -> Dict[str, Any]:
        """Get a summary of the planning process"""
        if not self.plan_log:
            return {"total_attempts": 0, "final_outcome": "no_attempts"}

        successful_attempts = [log for log in self.plan_log if "success" in log["outcome"]]
        failed_attempts = [log for log in self.plan_log if "failed" in log["outcome"]]

        return {
            "total_attempts": len(self.plan_log),
            "successful_attempts": len(successful_attempts),
            "failed_attempts": len(failed_attempts),
            "final_outcome": self.plan_log[-1]["outcome"],
            "exploration_used": any(log["attempt"] >= 3 for log in self.plan_log),
            "temperatures_used": [log["config"]["temperature"] for log in self.plan_log],
            "total_candidates_generated": sum(log.get("candidates_generated", 0) for log in self.plan_log)
        }