from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph
from typing import Any
from langgraph.graph import START, END
from pydantic import BaseModel, Field
from typing import Annotated
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv(override=True)

llm = init_chat_model(model="openai:gpt-4.1-mini")

class Output(BaseModel):
    response: Annotated[str, Field(description="The response to the user")]
    intention: Annotated[str, Field(description="The intention of the user")]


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


def call_llm_simpler(state):
    return llm.with_structured_output(Output).invoke(state["user_message"])

def call_llm(state):
    """Call LLM with structured output and capture token usage and prompt."""
    # Create callbacks to capture token usage and prompt
    token_callback = TokenUsageCallback()
    prompt_callback = PromptCaptureCallback()
    
    # Invoke with structured output and callbacks
    result = llm.with_structured_output(Output).invoke(
        [
            SystemMessage(content="You are a helpful assistant named Sophia. Respond in pt-br."),
            HumanMessage(content=state["user_message"])
        ],
        # state["user_message"],
        config={"callbacks": [token_callback, prompt_callback]}
    )
    
    # Format the prompt for display
    prompt_info = {}
    if prompt_callback.messages:
        # Convert messages to a readable format
        prompt_info['messages'] = [
            {
                'role': msg.get('role') if isinstance(msg, dict) else getattr(msg, 'role', 'unknown'),
                'content': msg.get('content') if isinstance(msg, dict) else getattr(msg, 'content', str(msg))
            }
            for msg in prompt_callback.messages
        ]
    elif prompt_callback.prompts:
        prompt_info['prompts'] = prompt_callback.prompts
    
    # Return both the structured result, token usage, and prompt
    return {
        **result.model_dump(),
        "token_usage": token_callback.token_usage,
        "prompt": prompt_info
    }

graph = StateGraph(dict[str, Any])

graph.add_node("call_llm", call_llm)
# graph.add_node("call_llm", call_llm_simpler) # works as well as the call_llm node but simpler

graph.add_edge(START, "call_llm")
graph.add_edge("call_llm", END)

app = graph.compile()

result = app.invoke({ "user_message": "Ola! Meu nome é Renne e moro no Brasil. Qual seu nome? Vamos falar de um problema que está acontecendo" })

print(result)
print("\n" + "="*50)
print("Token Usage:")
print("="*50)
if "token_usage" in result:
    usage = result["token_usage"]
    print(f"  Prompt tokens:   {usage.get('prompt_tokens', 0):,}")
    print(f"  Completion tokens: {usage.get('completion_tokens', 0):,}")
    print(f"  Total tokens:    {usage.get('total_tokens', 0):,}")
print("="*50)
print("\n" + "="*50)
print("Prompt Sent to API:")
print("="*50)
if "prompt" in result:
    prompt = result["prompt"]
    if "messages" in prompt:
        for msg in prompt["messages"]:
            print(f"  {msg.get('role', 'unknown').upper()}: {msg.get('content', '')}")
    elif "prompts" in prompt:
        for i, p in enumerate(prompt["prompts"]):
            print(f"  Prompt {i+1}: {p}")
    else:
        print(f"  {prompt}")
print("="*50)