import json
from dotenv import load_dotenv
from pydantic import BaseModel
from pydantic.fields import FieldInfo
from langchain.agents import create_agent, AgentState
from langchain.agents.middleware import dynamic_prompt, ModelRequest
from langchain.agents.structured_output import ToolStrategy
from langgraph.graph.state import CompiledStateGraph
from typing import Any, TypeVar, Generic, Optional, TypedDict, get_args, get_origin, Annotated

T = TypeVar('T', bound=AgentState)

load_dotenv(override=True)

class StateContext(TypedDict):
    """Context schema for passing state to the agent."""
    state: Optional[dict[str, Any]]
    state_type: Optional[type]


def _get_parent_annotations(state_type: type) -> set[str]:
    """Get field names from parent classes to exclude inherited fields."""
    parent_annotations = set()
    for base in state_type.__mro__[1:-1]:
        if hasattr(base, '__annotations__'):
            parent_annotations.update(base.__annotations__.keys())
    return parent_annotations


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
    
    parent_annotations = _get_parent_annotations(state_type)
    annotations = getattr(state_type, '__annotations__', {})
    class_dict = getattr(state_type, '__dict__', {})
    
    for name, ann in annotations.items():
        # Skip inherited fields and 'messages'
        if name in parent_annotations or name == 'messages':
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

def _get_context_value(context: Any, key: str) -> Any:
    """Extract value from context, handling both dict and object attributes."""
    if hasattr(context, key):
        return getattr(context, key)
    if isinstance(context, dict):
        return context.get(key)
    return None


@dynamic_prompt
def state_based_prompt(request: ModelRequest) -> str:
    """Generate system prompt dynamically based on the state provided in context."""
    base_system_prompt = (
        "Extract information from the user's message to fill missing fields. "
        "CRITICAL: Field descriptions are exact specifications - if a field says 'the user's X' or 'user X', "
        "extract ONLY information about the user (the message sender), never about other people mentioned. "
        "If the exact information specified in the description isn't in the message, leave the field empty."
    )
    
    context = request.runtime.context
    current_state = _get_context_value(context, "state")
    state_type = _get_context_value(context, "state_type") or getattr(request.runtime, "state_schema", None)
    
    excluded_fields, field_descriptions = (
        _get_field_metadata(state_type) if state_type else (set(), {})
    )
    
    prompt_parts = [base_system_prompt]
    
    if current_state:
        metadata_fields = {"state_type", "messages"}
        filtered_state = {
            k: v for k, v in current_state.items() 
            if k not in excluded_fields and k not in metadata_fields
        }
        state_json = json.dumps(_make_json_serializable(filtered_state), indent=2, ensure_ascii=False)
        prompt_parts.append(f"\nCurrent state:\n{state_json}")
    
    if field_descriptions:
        descriptions_text = "\n".join(f"  - {name}: {desc}" for name, desc in field_descriptions.items())
        prompt_parts.append(f"\n\nField descriptions (match exactly):\n{descriptions_text}")
    
    return "\n".join(prompt_parts)

class StateHandlerAgent(Generic[T]):
    """Agent that handles state extraction and updates based on user messages."""
    
    agent: CompiledStateGraph
    response_format_type: BaseModel
    _state_type: type[T] | None = None

    def __class_getitem__(cls, item):
        """Create a subclass that stores the type parameter."""
        class _StateHandlerAgent(cls):
            _state_type = item
        
        _StateHandlerAgent.__name__ = f"{cls.__name__}[{item.__name__}]"
        return _StateHandlerAgent

    def __init__(self, model: str = "openai:gpt-4.1-mini", response_format_type: BaseModel | None = None):
        StateType = self.__class__._state_type

        if StateType is None:
            raise TypeError(
                "StateHandlerAgent must be instantiated with a type parameter, "
                "e.g., StateHandlerAgent[State]()"
            )

        self._state_type = StateType
        ResponseModel = response_format_type or self._create_response_model_from_state(StateType)

        self.agent = create_agent(
            model=model,
            state_schema=StateType,
            context_schema=StateContext,
            response_format=ToolStrategy(ResponseModel),
            middleware=[state_based_prompt],
        )

    @staticmethod
    def _create_response_model_from_state(StateType: type) -> type[BaseModel]:
        """
        Create a BaseModel from AgentState subclass, excluding 'messages' and excluded fields.
        
        Preserves Field definitions and default values. Only includes fields defined
        in the subclass itself, not inherited from AgentState.
        """
        if not hasattr(StateType, '__annotations__'):
            return type(f"{StateType.__name__}Response", (BaseModel,), {})
        
        excluded_fields, _ = _get_field_metadata(StateType)
        parent_annotations = _get_parent_annotations(StateType)
        annotations = getattr(StateType, '__annotations__', {})
        class_dict = getattr(StateType, '__dict__', {})
        
        response_annotations = {}
        field_defaults = {}
        
        for name, ann in annotations.items():
            if name == 'messages' or name in excluded_fields or name in parent_annotations:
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
        return type(f"{StateType.__name__}Response", (BaseModel,), namespace)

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
        context_state = context_state or {}
        actual_state = {k: v for k, v in context_state.items() if k != "state_type"}
        
        context = {
            "state": actual_state,
            "state_type": self._state_type
        }

        print(f"actual_state: {actual_state}")
        
        state: T = {
            "messages": [{"role": role, "content": input_message}]
        }
        
        return self.agent.invoke(state, context=context)