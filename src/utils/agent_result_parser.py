from langchain_core.messages import AIMessage, HumanMessage


def _extract_tokens_from_message(ai_msg: AIMessage) -> dict[str, int] | None:
    """Extract token usage from a single AIMessage.
    
    Returns:
        Dictionary with 'input', 'output', 'total' or None if no usage found.
    """
    # Try usage_metadata first (preferred)
    if hasattr(ai_msg, 'usage_metadata') and ai_msg.usage_metadata:
        tokens = ai_msg.usage_metadata.get('total_tokens', 0)
        if tokens > 0:
            return {
                "input": ai_msg.usage_metadata.get('input_tokens', 0),
                "output": ai_msg.usage_metadata.get('output_tokens', 0),
                "total": tokens
            }
    
    # Fallback to response_metadata
    if hasattr(ai_msg, 'response_metadata') and ai_msg.response_metadata:
        token_usage = ai_msg.response_metadata.get('token_usage', {})
        tokens = token_usage.get('total_tokens', 0)
        if tokens > 0:
            return {
                "input": token_usage.get('prompt_tokens', 0),
                "output": token_usage.get('completion_tokens', 0),
                "total": tokens
            }
    
    return None


def get_token_usage(result: dict) -> dict[str, int | dict[str, int] | None]:
    """Extract and return token usage from the result.
    
    Only counts tokens from the most recent AI message(s) in the current invocation,
    not the accumulated tokens from the entire conversation history.
    
    When tool calls are involved, provides a breakdown:
    - 'tool': Token usage for the tool call LLM invocation
    - 'post_tool': Token usage for the post-tool LLM invocation
    - 'input', 'output', 'total': Sum of all token usage
    
    Returns:
        A dictionary with 'input', 'output', 'total' token counts, and optionally
        'tool' and 'post_tool' breakdowns when tool calls are present.
    """
    if "messages" not in result:
        return {"input": 0, "output": 0, "total": 0}
    
    total_tokens = 0
    input_tokens = 0
    output_tokens = 0
    
    # Iterate backwards through messages to find the most recent AI message(s)
    # with token usage (from the current invocation)
    # Stop when we encounter a HumanMessage (marks the start of the current turn)
    # or an AI message without usage (from previous invocations)
    ai_messages_with_usage = []
    for msg in reversed(result["messages"]):
        if isinstance(msg, HumanMessage):
            # Stop when we hit a HumanMessage - this marks the start of the current turn
            # All AI messages we've collected so far are from the current invocation
            break
        
        if isinstance(msg, AIMessage):
            has_usage = False
            
            # Check usage_metadata first (preferred)
            if hasattr(msg, 'usage_metadata') and msg.usage_metadata:
                tokens = msg.usage_metadata.get('total_tokens', 0)
                if tokens > 0:
                    has_usage = True
                    ai_messages_with_usage.append(msg)
            
            # Fallback to response_metadata
            elif hasattr(msg, 'response_metadata') and msg.response_metadata:
                token_usage = msg.response_metadata.get('token_usage', {})
                tokens = token_usage.get('total_tokens', 0)
                if tokens > 0:
                    has_usage = True
                    ai_messages_with_usage.append(msg)
            
            # Stop when we hit an AI message without usage (from previous invocations)
            # This assumes that messages from the current invocation will have usage metadata
            if not has_usage:
                break
        # Continue through other message types (like ToolMessage) - they're part of the current invocation
    
    # Reverse to get chronological order (tool call messages come before post-tool messages)
    ai_messages_with_usage.reverse()
    
    # Separate tool call messages from post-tool messages
    tool_messages = []
    post_tool_messages = []
    found_tool_call = False
    
    for ai_msg in ai_messages_with_usage:
        # Check if this message has tool calls
        has_tool_calls = (
            hasattr(ai_msg, 'tool_calls') and 
            ai_msg.tool_calls and 
            len(ai_msg.tool_calls) > 0
        )
        
        if has_tool_calls:
            tool_messages.append(ai_msg)
            found_tool_call = True
        elif found_tool_call:
            # After finding tool calls, subsequent AI messages are post-tool
            post_tool_messages.append(ai_msg)
        else:
            # No tool calls in this invocation, treat as regular response
            post_tool_messages.append(ai_msg)
    
    # Count tokens for tool call messages
    tool_input = 0
    tool_output = 0
    tool_total = 0
    for ai_msg in tool_messages:
        tokens = _extract_tokens_from_message(ai_msg)
        if tokens:
            tool_input += tokens["input"]
            tool_output += tokens["output"]
            tool_total += tokens["total"]
    
    # Count tokens for post-tool messages
    post_tool_input = 0
    post_tool_output = 0
    post_tool_total = 0
    for ai_msg in post_tool_messages:
        tokens = _extract_tokens_from_message(ai_msg)
        if tokens:
            post_tool_input += tokens["input"]
            post_tool_output += tokens["output"]
            post_tool_total += tokens["total"]
    
    # Calculate totals (sum of all)
    input_tokens = tool_input + post_tool_input
    output_tokens = tool_output + post_tool_output
    total_tokens = tool_total + post_tool_total
    
    # Build result dictionary
    result_dict: dict[str, int | dict[str, int] | None] = {
        "input": input_tokens,
        "output": output_tokens,
        "total": total_tokens
    }
    
    # Add breakdown if tool calls were present
    if tool_messages:
        result_dict["call_tool"] = {
            "input": tool_input,
            "output": tool_output,
            "total": tool_total
        }
        result_dict["post_tool"] = {
            "input": post_tool_input,
            "output": post_tool_output,
            "total": post_tool_total
        }
    
    return result_dict


def get_tool_call_counts(result: dict) -> dict[str, int]:
    """Extract and return tool call counts from the result.
    
    Counts tool calls from all messages in the result, accumulating counts
    for each tool name.
    
    Returns:
        A dictionary mapping tool names to their call counts.
    """
    tool_call_counts = {}
    
    if "messages" not in result:
        return tool_call_counts
    
    for msg in result["messages"]:
        if isinstance(msg, AIMessage) and hasattr(msg, 'tool_calls') and msg.tool_calls:
            for tool_call in msg.tool_calls:
                tool_name = tool_call.get("name", "unknown")
                tool_call_counts[tool_name] = tool_call_counts.get(tool_name, 0) + 1
    
    return tool_call_counts