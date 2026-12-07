"""Native flat memory creation."""
from flat_memory.flat_summariser import FlatSummariser

class MemorySummariser:
    def __init__(self, method, output_dir, llm_wrapper):
        if method != "flat":
            raise ValueError("Only flat memory can be summarised")
        self._summariser = FlatSummariser(output_dir, llm_wrapper)
    def generate_summary(self, metadata, step_counter, taskUtil=None, previous_metadata=None, action_result=None, action_info=None, actions_history=None):
        summary = self._summariser.generate_flat_summary(metadata=metadata, step_counter=step_counter, taskUtil=taskUtil, action_result=action_result, actions_history=actions_history)
        return self._summariser.save_flat_summary(step_counter, summary)

def create_memory_summariser(method, output_dir, llm_wrapper):
    return MemorySummariser(method, output_dir, llm_wrapper)
