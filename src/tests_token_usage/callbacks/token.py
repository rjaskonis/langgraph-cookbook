from langchain_core.callbacks import BaseCallbackHandler

class TokenUsageCallback(BaseCallbackHandler):
    """Callback handler that captures token usage from LLM invocations."""
    
    def __init__(self):
        self.token_usage = {}
    
    def on_llm_end(self, response, **kwargs):
        """
        Called when an LLM call ends.
        
        Args:
            response: LLMResult object containing the LLM response and metadata
        """
        # Token usage is typically in llm_output (most common location)
        if hasattr(response, 'llm_output') and response.llm_output:
            if 'token_usage' in response.llm_output:
                self.token_usage = response.llm_output['token_usage']
                return