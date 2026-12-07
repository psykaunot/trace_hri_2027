"""
Prompting Methods Package

This package contains different prompting method implementations for robot explanation:
- BaselineExplainer: Direct prompting with all data upfront
- CoTExplainer: Chain-of-Thought reasoning with all data upfront
- ReActExplainer: ReAct (Reasoning + Acting) with tool-based memory access
"""

from .robot_explainer_baseline import BaselineExplainer
from .robot_explainer_cot import CoTExplainer
from .robot_explainer_react import ReActExplainer

__all__ = ['BaselineExplainer', 'CoTExplainer', 'ReActExplainer']
