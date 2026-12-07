"""
Simple conversation transcript saver - working version
"""
import os
import time
import json
from pathlib import Path

class ConversationTranscriptSaver:
    def __init__(self, task_name):
        self.task_name = task_name
        # Prefer per-run directory when provided
        run_dir = os.environ.get('RUN_OUTPUT_DIR')
        if run_dir:
            self.output_dir = Path(run_dir)
        else:
            self.output_dir = Path(f"data/{task_name}")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.conversation_data = []
        self.start_time = time.time()

    def add_exchange(self, question, answer, question_id=None):
        exchange = {
            'question_id': question_id or len(self.conversation_data) + 1,
            'timestamp': time.time(),
            'human_question': question,
            'robot_answer': answer
        }
        self.conversation_data.append(exchange)

    def save_transcript(self, format_type="readable"):
        if format_type == "readable":
            filename = f"conversation_transcript_{int(time.time())}.txt"
            filepath = self.output_dir / filename
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(f"Conversation Transcript - Task: {self.task_name}\n")
                f.write("="*60 + "\n\n")
                for exchange in self.conversation_data:
                    f.write(f"Q{exchange['question_id']}: {exchange['human_question']}\n")
                    f.write(f"Robot: {exchange['robot_answer']}\n\n")
            return str(filepath)
        else:  # json format
            filename = f"conversation_transcript_{int(time.time())}.json"
            filepath = self.output_dir / filename
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(self.conversation_data, f, indent=2)
            return str(filepath)
