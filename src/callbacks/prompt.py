from langchain_core.callbacks import BaseCallbackHandler

class PromptCaptureCallback(BaseCallbackHandler):
    """Callback handler that captures the exact prompt sent to the API."""
    
    def __init__(self):
        self.prompt = None
        self.messages = None
    
    def on_llm_start(self, serialized, prompts, **kwargs):
        """
        Called when an LLM call starts.
        
        Args:
            serialized: Serialized information about the LLM
            prompts: List of prompts sent to the LLM
        """
        # Store the prompts as-is
        self.prompts = prompts
        
        # Also check if there are messages in kwargs (for chat models)
        if 'invocation_params' in kwargs:
            invocation_params = kwargs['invocation_params']
            if 'messages' in invocation_params:
                self.messages = invocation_params['messages']
        
        # Try to get messages from the prompts if they're message objects
        if prompts and len(prompts) > 0:
            # If prompts contain message objects, extract them
            if isinstance(prompts[0], list):
                # Prompts might be a list of message objects
                self.messages = prompts[0]
            elif hasattr(prompts[0], 'messages'):
                # If it's a chat prompt with messages attribute
                self.messages = prompts[0].messages