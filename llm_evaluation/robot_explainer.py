"""
RobotExplainer Factory

This module provides a factory interface for creating robot explainers using
different prompting methods. It supports three methods:

1. BASELINE: Direct prompting with all data upfront (no explicit reasoning)
2. COT: Chain-of-Thought reasoning with all data upfront
3. REACT: ReAct (Reasoning + Acting) with tool-based memory access

Usage:
    explainer = RobotExplainer.create(
        method='react',
        llm_wrapper=llm_wrapper,
        summaries_dir=summaries_dir
    )
    response = explainer.generate_explanation(question)
"""

import sys
import os
from pathlib import Path

sys.path.append(os.path.dirname(__file__))

from .prompting_methods import BaselineExplainer, CoTExplainer, ReActExplainer


class RobotExplainer:
    """
    Factory class for creating robot explainers with different prompting methods.
    """

    SUPPORTED_METHODS = {
        'baseline': BaselineExplainer,
        'cot': CoTExplainer,
        'react': ReActExplainer
    }

    def __init__(self, llm_wrapper, summaries_dir: str, method: str = 'react', action_log: str = None):
        """
        Initialize RobotExplainer with specified prompting method.

        Args:
            llm_wrapper: LLM wrapper for making model calls
            summaries_dir (str): Path to directory containing flat summaries
            method (str): Prompting method to use ('baseline', 'cot', or 'react')
                         Default: 'react'
            action_log (str): Structured action log with step outcomes
        """
        self.method = method.lower()
        if self.method not in self.SUPPORTED_METHODS:
            raise ValueError(
                f"Unsupported method '{method}'. "
                f"Supported methods: {list(self.SUPPORTED_METHODS.keys())}"
            )

        self._explainer = self._create_explainer(llm_wrapper, summaries_dir, action_log)

    def _create_explainer(self, llm_wrapper, summaries_dir, action_log=None):
        """Create the appropriate explainer instance based on method"""
        explainer_class = self.SUPPORTED_METHODS[self.method]
        return explainer_class(llm_wrapper, summaries_dir, action_log=action_log)

    @classmethod
    def create(cls, method: str, llm_wrapper, summaries_dir: str):
        """
        Factory method to create a robot explainer.

        Args:
            method (str): Prompting method ('baseline', 'cot', or 'react')
            llm_wrapper: LLM wrapper for making model calls
            summaries_dir (str): Path to flat summaries directory

        Returns:
            RobotExplainer instance configured with the specified method

        Example:
            explainer = RobotExplainer.create('react', llm_wrapper, summaries_dir)
        """
        return cls(llm_wrapper, summaries_dir, method)

    def generate_explanation(self, question: str, context_type: str = "general", goal: str = None):
        """
        Generate explanation for a question using the configured prompting method.

        Args:
            question (str): The question to answer
            context_type (str): Type of context ('general', 'failure-recovery', etc.)
            goal (str): Optional task goal context

        Returns:
            str: Generated explanation
        """
        return self._explainer.generate_explanation(question, context_type, goal)

    def explain_action(self, step_number, action_details=None):
        """
        Explain what happened at a specific action/step.

        Args:
            step_number: The step number to explain
            action_details: Optional details about the action

        Returns:
            str: Explanation of the action
        """
        return self._explainer.explain_action(step_number, action_details)

    def explain_failure(self, step_number):
        """
        Explain what went wrong at a specific step.

        Args:
            step_number: The step number where failure occurred

        Returns:
            str: Explanation of the failure
        """
        return self._explainer.explain_failure(step_number)

    def explain_sequence(self, start_step, end_step):
        """
        Explain what happened during a sequence of steps.

        Args:
            start_step: Starting step number
            end_step: Ending step number

        Returns:
            str: Explanation of the sequence
        """
        return self._explainer.explain_sequence(start_step, end_step)

    def get_method_info(self):
        """
        Get information about the current prompting method.

        Returns:
            dict: Information about the method including name and description
        """
        method_descriptions = {
            'baseline': {
                'name': 'Baseline (Direct Prompting)',
                'description': 'All data upfront, direct answering without explicit reasoning',
                'data_access': 'All memory loaded at initialization',
                'reasoning': 'Implicit (no visible reasoning steps)'
            },
            'cot': {
                'name': 'Chain-of-Thought (CoT)',
                'description': 'All data upfront, step-by-step reasoning before answering',
                'data_access': 'All memory loaded at initialization',
                'reasoning': 'Explicit step-by-step reasoning'
            },
            'react': {
                'name': 'ReAct (Reasoning + Acting)',
                'description': 'Tool-based selective data access with reasoning',
                'data_access': 'Selective via tools (on-demand retrieval)',
                'reasoning': 'Thought-Action-Observation cycle'
            }
        }
        return method_descriptions.get(self.method, {})

    @staticmethod
    def list_methods():
        """
        List all available prompting methods.

        Returns:
            list: List of supported method names
        """
        return list(RobotExplainer.SUPPORTED_METHODS.keys())

    def __repr__(self):
        return f"RobotExplainer(method='{self.method}')"

    def __str__(self):
        info = self.get_method_info()
        return f"RobotExplainer using {info.get('name', self.method)}"


if __name__ == "__main__":
    print("Available prompting methods:")
    for method in RobotExplainer.list_methods():
        explainer = RobotExplainer.create(method, None, ".")
        info = explainer.get_method_info()
        print(f"\n{method.upper()}:")
        print(f"  Name: {info.get('name')}")
        print(f"  Description: {info.get('description')}")
        print(f"  Data Access: {info.get('data_access')}")
        print(f"  Reasoning: {info.get('reasoning')}")
