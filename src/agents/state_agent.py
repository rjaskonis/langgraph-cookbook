import json
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pydantic.fields import FieldInfo
from langchain.agents import create_agent, AgentState
from langchain.agents.middleware import dynamic_prompt, ModelRequest
from langchain.agents.structured_output import ToolStrategy
from langgraph.graph.state import CompiledStateGraph
from langgraph.checkpoint.base import BaseCheckpointSaver
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import AIMessage
from typing import Any, TypeVar, Generic, Optional, TypedDict, get_args, get_origin, Annotated, Sequence, Literal

T = TypeVar('T', bound=AgentState)

load_dotenv(override=True)

class ContextSchema(TypedDict):
    """
    Context schema for passing data to dynamic prompt functions.
    
    This schema is used by the @dynamic_prompt middleware functions (state_based_prompt
    and stateful_agent_prompt) to dynamically generate system prompts. It separates
    three distinct concerns:
    
    **1. Input Context (ephemeral, passed each invoke):**
    - `context_state`: Current context state values to include in prompt (validated against state schema)
    - `system_response`: Previous system response for conversation flow awareness
    - `user_last_message`: Last user message for conversation context
    - `conversation_subject`: Subject or topic of the conversation
    
    **2. Configuration (setup once, stored in agent instance):**
    - `custom_prompt`: Custom system prompt to prepend to dynamic prompt
    
    **3. Metadata (internal, used for prompt generation):**
    - `context_type`: State type schema for field metadata extraction and validation
    
    The context is passed to create_agent via the context_schema parameter and is
    accessible in dynamic prompt functions through request.runtime.context.
    
    Note: This is middleware configuration, NOT persistent state. Values passed here
    are used to shape how the agent behaves, but are not stored in the checkpointer.
    """
    context_state: Optional[dict[str, Any]]  # Current context state values to include in prompt
    context_type: Optional[type]  # State type schema for field metadata extraction
    custom_prompt: Optional[str]  # Custom system prompt to prepend to dynamic prompt
    system_response: Optional[str]  # Previous system response for conversation context
    user_last_message: Optional[str]  # Last user message for conversation flow
    conversation_subject: Optional[str]  # Subject or topic of the conversation


def _get_field_metadata(state_type: type) -> tuple[set[str], dict[str, str]]:
    """
    Extract excluded fields and field descriptions from state schema.
    
    Returns:
        Tuple of (excluded_fields_set, field_descriptions_dict)
    """
    excluded_fields = set()
    field_descriptions = {}
    
    if not hasattr(state_type, '__annotations__'):
        return excluded_fields, field_descriptions
    
    annotations = getattr(state_type, '__annotations__', {})
    class_dict = getattr(state_type, '__dict__', {})
    
    for name, ann in annotations.items():
        # Skip 'messages' field (from AgentState base class)
        if name == 'messages':
            continue
        
        # Check annotation for FieldInfo metadata
        origin = get_origin(ann)
        field_info = None
        
        if origin is Annotated:
            args = get_args(ann)
            for arg in args[1:]:
                if isinstance(arg, FieldInfo):
                    field_info = arg
                    break
        
        # Fallback: check class_dict for FieldInfo
        if field_info is None and name in class_dict:
            default_value = class_dict[name]
            if isinstance(default_value, FieldInfo):
                field_info = default_value
        
        # Extract exclude and description from FieldInfo
        if field_info:
            if getattr(field_info, 'exclude', False):
                excluded_fields.add(name)
            if hasattr(field_info, 'description') and field_info.description:
                field_descriptions[name] = field_info.description
    
    return excluded_fields, field_descriptions


def _make_json_serializable(obj: Any) -> Any:
    """Convert an object to JSON-serializable format."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {k: _make_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_json_serializable(item) for item in obj]
    if isinstance(obj, BaseModel):
        return obj.model_dump()
    if hasattr(obj, '__dict__'):
        return {k: _make_json_serializable(v) for k, v in obj.__dict__.items() if not k.startswith('_')}
    return str(obj)



def _extract_literal_values(annotation: Any) -> set[Any] | None:
    """
    Extract allowed values from a Literal type annotation.
    
    Returns:
        Set of allowed values if annotation is a Literal, None otherwise.
    """
    origin = get_origin(annotation)
    
    # Handle Annotated types
    if origin is Annotated:
        args = get_args(annotation)
        if args:
            annotation = args[0]
            origin = get_origin(annotation)
    
    # Check if it's a Literal
    if origin is Literal:
        args = get_args(annotation)
        return set(args)
    
    return None


def _validate_and_filter_context_state(
    context_state: dict[str, Any],
    state_type: type,
    excluded_fields: set[str]
) -> dict[str, Any]:
    """
    Validate and filter context_state against state schema, removing invalid values.
    
    Specifically filters out values that don't match Literal constraints.
    
    Args:
        context_state: The context state dictionary to validate
        state_type: The state type schema
        excluded_fields: Fields to exclude from validation
    
    Returns:
        Filtered context_state with only valid values
    """
    if not context_state or not hasattr(state_type, '__annotations__'):
        return context_state or {}
    
    annotations = getattr(state_type, '__annotations__', {})
    filtered_state = {}
    
    for field_name, field_value in context_state.items():
        # Skip excluded fields and metadata
        if field_name in excluded_fields or field_name in {"context_type", "messages"}:
            continue
        
        # Skip if field not in schema
        if field_name not in annotations:
            continue
        
        # Get field annotation
        field_annotation = annotations[field_name]
        
        # Check if it's a Literal type
        literal_values = _extract_literal_values(field_annotation)
        
        if literal_values is not None:
            # Validate against Literal values
            if field_value in literal_values:
                filtered_state[field_name] = field_value
            # If invalid, skip it (don't include in filtered_state)
        else:
            # For non-Literal types, include the value as-is
            filtered_state[field_name] = field_value
    
    return filtered_state


@dynamic_prompt
def state_based_prompt(request: ModelRequest) -> str:
    """
    Generate system prompt dynamically based on the state provided in context.
    
    Uses ContextSchema from request.runtime.context to build a prompt that includes:
    - Current state values as JSON
    - Field descriptions from the state schema
    - Instructions for extracting information from user messages
    """
    base_system_prompt = (
        "Extract information from the user's message to fill missing fields. "
        "CRITICAL: Field descriptions are exact specifications - if a field says 'the user's X' or 'user X', "
        "extract ONLY information about the user (the message sender), never about other people mentioned. "
        "If the exact information specified in the description isn't in the message, leave the field empty."
    )
    
    # Access ContextSchema from runtime context (passed via create_agent's context_schema)
    context: ContextSchema = request.runtime.context
    current_context_state = context.get("context_state")
    context_type = context.get("context_type") or getattr(request.runtime, "state_schema", None)
    
    excluded_fields, field_descriptions = (
        _get_field_metadata(context_type) if context_type else (set(), {})
    )
    
    prompt_parts = [base_system_prompt]
    
    if current_context_state:
        metadata_fields = {"context_type", "messages"}
        filtered_context_state = {
            k: v for k, v in current_context_state.items() 
            if k not in excluded_fields and k not in metadata_fields
        }
        state_json = json.dumps(_make_json_serializable(filtered_context_state), indent=2, ensure_ascii=False)
        prompt_parts.append(f"\nCurrent state:\n{state_json}")
    
    if field_descriptions:
        descriptions_text = "\n".join(f"  - {name}: {desc}" for name, desc in field_descriptions.items())
        prompt_parts.append(f"\n\nField descriptions (match exactly):\n{descriptions_text}")
    
    return "\n".join(prompt_parts)


@dynamic_prompt
def stateful_agent_prompt(request: ModelRequest) -> str:
    """
    Generate system prompt dynamically for StatefulAgent, combining custom prompt with state context.
    
    Uses ContextSchema from request.runtime.context to build a comprehensive prompt that includes:
    - Custom system prompt (if provided)
    - Conversation history context (previous responses and user messages)
    - Current state values as JSON
    - Field descriptions from the state schema
    - Instructions for using state context and generating responses
    """
    # Access ContextSchema from runtime context (passed via create_agent's context_schema)
    context: ContextSchema = request.runtime.context
    custom_prompt = context.get("custom_prompt")
    current_context_state = context.get("context_state")
    context_type = context.get("context_type") or getattr(request.runtime, "state_schema", None)
    previous_system_response = context.get("system_response")
    user_last_message = context.get("user_last_message")
    conversation_subject = context.get("conversation_subject")
    
    excluded_fields, field_descriptions = (
        _get_field_metadata(context_type) if context_type else (set(), {})
    )
    
    prompt_parts = []
    
    # Add custom prompt if provided
    if custom_prompt:
        prompt_parts.append(custom_prompt)
    
    # Add conversation history context if available
    # This provides natural conversation flow awareness
    if previous_system_response or user_last_message or conversation_subject:
        conversation_context = []
        if conversation_subject:
            conversation_context.append(f"Conversation subject: \"{conversation_subject}\"")
        if user_last_message:
            conversation_context.append(f"User's last message: \"{user_last_message}\"")
        if previous_system_response:
            conversation_context.append(f"Your previous response: \"{previous_system_response}\"")
        
        if conversation_context:
            prompt_parts.append(
                f"\n\nConversation context:\n" + "\n".join(conversation_context) + 
                "\n\nUse this conversation history to understand what has already been discussed. "
                "Do not repeat actions, greetings, or information you have already provided. "
                "Continue the conversation naturally based on the flow and context."
            )
    
    # Add state context information (already validated and filtered)
    if current_context_state:
        metadata_fields = {"context_type", "messages", "system_response"}
        filtered_context_state = {
            k: v for k, v in current_context_state.items() 
            if k not in excluded_fields and k not in metadata_fields
        }
        if filtered_context_state:  # Only add if there are fields to show
            state_json = json.dumps(_make_json_serializable(filtered_context_state), indent=2, ensure_ascii=False)
            prompt_parts.append(f"\n\nCurrent state context:\n{state_json}")
    
    if field_descriptions:
        descriptions_text = "\n".join(f"  - {name}: {desc}" for name, desc in field_descriptions.items())
        prompt_parts.append(f"\n\nAvailable state fields:\n{descriptions_text}")
    
    # Add instruction to use state context and generate response
    prompt_parts.append(
        "\n\nUse the current state as context to understand the situation and generate appropriate responses. "
        "Extract and update state fields from the user's message. "
        "You can use tools if needed. Always provide a system_response field with your response to the user. "
        "If a conversation_subject field exists in the state context, extract or update it based on the conversation topic and details discussed."
    )

    # print(f"state: {current_state}\n\n")
    # print(f"--------------------------------\n\n prompt_parts: {prompt_parts}\n\n --------------------------------\n\n")
    
    return "\n".join(prompt_parts)


def _log_token_usage(result: dict[str, Any]) -> None:
    """Extract and print total tokens consumed from the result in a nice format."""
    if "messages" not in result:
        return
    
    total_tokens = 0
    prompt_tokens = 0
    completion_tokens = 0
    ai_messages = [msg for msg in result["messages"] if isinstance(msg, AIMessage)]
    
    for ai_msg in ai_messages:
        # Try usage_metadata first (preferred)
        if hasattr(ai_msg, 'usage_metadata') and ai_msg.usage_metadata:
            tokens = ai_msg.usage_metadata.get('total_tokens', 0)
            input_tokens = ai_msg.usage_metadata.get('input_tokens', 0)
            output_tokens = ai_msg.usage_metadata.get('output_tokens', 0)
            if tokens:
                total_tokens += tokens
                prompt_tokens += input_tokens
                completion_tokens += output_tokens
                continue
        
        # Fallback to response_metadata
        if hasattr(ai_msg, 'response_metadata') and ai_msg.response_metadata:
            token_usage = ai_msg.response_metadata.get('token_usage', {})
            tokens = token_usage.get('total_tokens', 0)
            prompt = token_usage.get('prompt_tokens', 0)
            completion = token_usage.get('completion_tokens', 0)
            if tokens:
                total_tokens += tokens
                prompt_tokens += prompt
                completion_tokens += completion
    
    if total_tokens > 0:
        print(f"\n{'='*50}")
        print(f"Token Usage Summary")
        print(f"{'='*50}")
        print(f"  Total tokens:    {total_tokens:,}")
        if prompt_tokens > 0:
            print(f"  Prompt tokens:   {prompt_tokens:,}")
        if completion_tokens > 0:
            print(f"  Completion tokens: {completion_tokens:,}")
        print(f"{'='*50}\n")


class StatefulAgent(Generic[T]):
    """
    A conversational agent that uses external context to shape behavior dynamically.
    
    The agent operates on two layers:
    
    **1. State (persistent):** Fields stored in state_schema, checkpointed across turns.
       Example: user_id, preferences, collected_info
    
    **2. Context (ephemeral):** Configuration passed via context_state each invoke,
       used to generate dynamic prompts. NOT stored in checkpointer.
       Example: tone, conversation_history, previous_response
    
    This separation allows the state to remain clean while enabling rich,
    context-aware behavior through middleware.
    
    Unlike StateHandlerAgent which focuses on extracting state from messages,
    StatefulAgent uses the state as context to generate conversational responses
    and perform actions.
    
    Usage:
        ```python
        agent = StatefulAgent[MyState](
            model="openai:gpt-4",
            system_prompt="You are a helpful assistant"
        )
        
        result = agent.invoke(
            "Hello!",
            context_state={
                "user_preference": "concise",
                "system_response": "Previous response here"
            },
            config={"configurable": {"thread_id": "1"}}
        )
        ```
    """
    
    agent: CompiledStateGraph
    response_format_type: BaseModel
    _context_type: type[T] | None = None
    
    def __class_getitem__(cls, item):
        """Create a subclass that stores the type parameter."""
        class _StatefulAgent(cls):
            _context_type = item
        
        _StatefulAgent.__name__ = f"{cls.__name__}[{item.__name__}]"
        return _StatefulAgent
    
    def __init__(
        self,
        model: str = "openai:gpt-4.1-mini",
        response_format_type: BaseModel | None = None,
        system_prompt: str | None = None,
        tools: Sequence[Any] | None = None,
        checkpointer: BaseCheckpointSaver | None = None,
        log_usage: bool = False,
    ):
        """
        Initialize StatefulAgent.
        
        Args:
            model: The model identifier to use (default: "openai:gpt-4.1-mini")
            response_format_type: Custom response format model. If None, creates default with system_response
            system_prompt: Custom system prompt that will be mixed with state context prompt
            tools: List of tools the agent can use
            checkpointer: Checkpoint saver for memory/persistence (e.g., InMemorySaver)
            log_usage: If True, prints token usage information after each model invoke (default: False)
        """
        ContextType = self.__class__._context_type
        
        if ContextType is None:
            raise TypeError(
                "StatefulAgent must be instantiated with a type parameter, "
                "e.g., StatefulAgent[State]()"
            )
        
        self._context_type = ContextType
        self._custom_prompt = system_prompt
        self._log_usage = log_usage
        
        # Create response model with system_response by default
        ResponseModel = response_format_type or self._create_response_model_with_system_response(ContextType)
        
        # Build middleware list
        middleware = [stateful_agent_prompt]
        
        # Create agent with all options
        agent_kwargs = {
            "model": model,
            "state_schema": ContextType,
            # ContextSchema is used by dynamic prompt middleware (stateful_agent_prompt)
            # to access context_state, custom prompts, conversation history, etc. for prompt generation
            "context_schema": ContextSchema,
            "response_format": ToolStrategy(ResponseModel),
            "middleware": middleware,
        }
        
        if tools:
            agent_kwargs["tools"] = tools
        
        if checkpointer:
            agent_kwargs["checkpointer"] = checkpointer
        
        self.agent = create_agent(**agent_kwargs)
    
    @staticmethod
    def _create_response_model_with_system_response(ContextType: type) -> type[BaseModel]:
        """
        Create a BaseModel from AgentState subclass, including all state fields plus system_response.
        
        The system_response field holds the agent's response to the user's input.
        The conversation_subject field holds the subject or topic of the conversation.
        """
        if not hasattr(ContextType, '__annotations__'):
            # If no annotations, create model with system_response and conversation_subject
            annotations = {
                'system_response': str,
                'conversation_subject': str | None
            }
            defaults = {
                'system_response': Field(description="The agent's response to the user's input"),
                'conversation_subject': Field(default=None, description="The subject or topic of the conversation with details about the person, the situation or inquiry")
            }
            
            namespace = {'__annotations__': annotations, **defaults}
            return type(f"{ContextType.__name__}Response", (BaseModel,), namespace)
        
        excluded_fields, _ = _get_field_metadata(ContextType)
        annotations = getattr(ContextType, '__annotations__', {})
        class_dict = getattr(ContextType, '__dict__', {})
        
        response_annotations = {}
        field_defaults = {}
        
        # Include all state fields (except messages and excluded ones)
        for name, ann in annotations.items():
            if name == 'messages' or name in excluded_fields:
                continue
            
            # Skip TypedDict-specific qualifiers
            try:
                if 'NotRequired' in str(ann) or 'Required' in str(ann):
                    continue
            except Exception:
                pass
            
            response_annotations[name] = ann
            if name in class_dict:
                field_defaults[name] = class_dict[name]
        
        # Always add system_response field
        response_annotations['system_response'] = str
        field_defaults['system_response'] = Field(description="The agent's response to the user's input")
        
        # Always add conversation_subject field (only if not already in state schema)
        if 'conversation_subject' not in response_annotations:
            response_annotations['conversation_subject'] = str | None
            field_defaults['conversation_subject'] = Field(
                default=None,
                description="The subject or topic of the conversation with details about the person, the situation or inquiry"
            )
        
        namespace = {'__annotations__': response_annotations, **field_defaults}
        return type(f"{ContextType.__name__}Response", (BaseModel,), namespace)
    
    def _build_context(
        self,
        context_state: dict[str, Any] | None = None,
    ) -> ContextSchema:
        """
        Build ContextSchema for middleware.
        
        Validates and filters context_state against the state schema, then constructs
        a ContextSchema dict that will be passed to the dynamic prompt middleware.
        
        Args:
            context_state: Optional context state containing existing state values and
                conversation history fields (system_response, user_last_message, conversation_subject)
        
        Returns:
            ContextSchema dict matching the TypedDict structure
        """
        context_state = context_state or {}
        
        # Extract conversation history fields that are not part of the state schema
        # These help the agent understand conversation flow
        previous_system_response = context_state.get("system_response")
        user_last_message = context_state.get("user_last_message")
        conversation_subject = context_state.get("conversation_subject")
        
        # Validate and filter context_state to remove invalid values (e.g., invalid Literal values)
        excluded_fields, _ = _get_field_metadata(self._context_type) if self._context_type else (set(), {})
        proper_context_state = _validate_and_filter_context_state(
            context_state,
            self._context_type,
            excluded_fields
        )
        
        # Ensure conversation_subject is included in proper_context_state if it exists
        # This allows it to be shown in the prompt and included in the structured response output
        # Include it even if it's not in the state schema, so the agent can extract/update it
        if conversation_subject is not None:
            proper_context_state['conversation_subject'] = conversation_subject
        
        # Build context dict matching ContextSchema - this is passed to dynamic prompt
        # middleware (stateful_agent_prompt) via request.runtime.context to generate
        # prompts that include state, conversation history, and custom instructions
        return {
            "context_state": proper_context_state,
            "context_type": self._context_type,
            "custom_prompt": self._custom_prompt,
            "system_response": previous_system_response,
            "user_last_message": user_last_message,
            "conversation_subject": conversation_subject,
        }
    
    def invoke(
        self,
        input_message: str,
        role: str = "user",
        context_state: dict[str, Any] | None = None,
        config: RunnableConfig | None = None,
    ) -> T:
        """
        Invoke the agent with an input message and optional context state.
        
        Args:
            input_message: The message content to process
            role: The role of the message sender (default: "user")
            context_state: Optional context state containing existing state values.
                Can include:
                - State field values (validated against state schema)
                - `system_response`: Previous system response for conversation flow
                - `user_last_message`: Last user message for conversation context
                - `conversation_subject`: Subject or topic of the conversation
            config: Optional RunnableConfig containing configuration like thread_id.
                Example: {"configurable": {"thread_id": "1"}}
        
        Returns:
            The updated agent state with structured response including system_response
        """
        context = self._build_context(context_state)
        state: T = {
            "messages": [{"role": role, "content": input_message}]
        }
        
        if config:
            result = self.agent.invoke(state, context=context, config=config)
        else:
            result = self.agent.invoke(state, context=context)
        
        if self._log_usage:
            _log_token_usage(result)
        
        return result
    
    def get_state(
        self,
        config: RunnableConfig | None = None,
    ) -> Any:
        """
        Get the current state from the agent's checkpointer.
        
        Args:
            config: Optional RunnableConfig containing configuration like thread_id.
                Example: {"configurable": {"thread_id": "1"}}
        
        Returns:
            The current state from the checkpointer, or None if no state exists.
        """
        if config:
            return self.agent.get_state(config)
        else:
            return self.agent.get_state()


class StateHandlerAgent(Generic[T]):
    """
    Agent that handles state extraction and updates based on user messages.
    
    Unlike StatefulAgent which uses state as context to generate responses,
    StateHandlerAgent focuses on extracting structured state information from
    user messages. It uses dynamic prompts to guide the LLM in filling missing
    state fields based on field descriptions.
    
    Usage:
        ```python
        agent = StateHandlerAgent[MyState](model="openai:gpt-4")
        
        result = agent.invoke(
            "My name is John and I'm 30 years old",
            context_state={"existing_field": "value"}
        )
        ```
    """
    
    agent: CompiledStateGraph
    response_format_type: BaseModel
    _context_type: type[T] | None = None

    def __class_getitem__(cls, item):
        """Create a subclass that stores the type parameter."""
        class _StateHandlerAgent(cls):
            _context_type = item
        
        _StateHandlerAgent.__name__ = f"{cls.__name__}[{item.__name__}]"
        return _StateHandlerAgent

    def __init__(self, model: str = "openai:gpt-4.1-mini", response_format_type: BaseModel | None = None, log_usage: bool = False):
        ContextType = self.__class__._context_type

        if ContextType is None:
            raise TypeError(
                "StateHandlerAgent must be instantiated with a type parameter, "
                "e.g., StateHandlerAgent[State]()"
            )

        self._context_type = ContextType
        self._log_usage = log_usage
        ResponseModel = response_format_type or self._create_response_model_from_state(ContextType)

        self.agent = create_agent(
            model=model,
            state_schema=ContextType,
            # ContextSchema is used by dynamic prompt middleware (state_based_prompt)
            # to access context_state and context_type for prompt generation
            context_schema=ContextSchema,
            response_format=ToolStrategy(ResponseModel),
            middleware=[state_based_prompt],
        )

    @staticmethod
    def _create_response_model_from_state(ContextType: type) -> type[BaseModel]:
        """
        Create a BaseModel from AgentState subclass, excluding 'messages' and excluded fields.
        
        Preserves Field definitions and default values. Only includes fields defined
        in the subclass itself, not inherited from AgentState.
        """
        if not hasattr(ContextType, '__annotations__'):
            return type(f"{ContextType.__name__}Response", (BaseModel,), {})
        
        excluded_fields, _ = _get_field_metadata(ContextType)
        annotations = getattr(ContextType, '__annotations__', {})
        class_dict = getattr(ContextType, '__dict__', {})
        
        response_annotations = {}
        field_defaults = {}
        
        for name, ann in annotations.items():
            if name == 'messages' or name in excluded_fields:
                continue
            
            # Skip TypedDict-specific qualifiers
            try:
                if 'NotRequired' in str(ann) or 'Required' in str(ann):
                    continue
            except Exception:
                pass
            
            response_annotations[name] = ann
            if name in class_dict:
                field_defaults[name] = class_dict[name]
        
        namespace = {'__annotations__': response_annotations, **field_defaults}
        return type(f"{ContextType.__name__}Response", (BaseModel,), namespace)

    def _build_context(
        self,
        context_state: dict[str, Any] | None = None,
    ) -> ContextSchema:
        """
        Build ContextSchema for middleware.
        
        Constructs a ContextSchema dict that will be passed to the dynamic prompt
        middleware (state_based_prompt) to generate prompts with state and field descriptions.
        
        Args:
            context_state: Optional context state containing existing state values
        
        Returns:
            ContextSchema dict matching the TypedDict structure
        """
        context_state = context_state or {}
        actual_context_state = {k: v for k, v in context_state.items() if k != "context_type"}
        
        # Build context dict matching ContextSchema - this is passed to dynamic prompt
        # middleware (state_based_prompt) via request.runtime.context to generate
        # prompts that include state and field descriptions
        return {
            "context_state": actual_context_state,
            "context_type": self._context_type,
            "custom_prompt": None,
            "system_response": None,
            "user_last_message": None,
            "conversation_subject": None,
        }

    def invoke(
        self, 
        input_message: str, 
        role: str = "user", 
        context_state: dict[str, Any] | None = None
    ) -> T:
        """
        Invoke the agent with an input message and optional context state.
        
        Args:
            input_message: The message content to process
            role: The role of the message sender (default: "user")
            context_state: Optional context state containing existing state values
        
        Returns:
            The updated agent state with structured response
        """
        context = self._build_context(context_state)
        state: T = {
            "messages": [{"role": role, "content": input_message}]
        }
        
        result = self.agent.invoke(state, context=context)
        
        if self._log_usage:
            _log_token_usage(result)
        
        return result