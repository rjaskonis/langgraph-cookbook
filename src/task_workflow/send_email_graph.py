import sys
import pathlib

src_path = pathlib.Path(__file__).parent.parent
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from typing import Literal, Annotated, Any
from langgraph.graph import END
from langgraph.types import Command
from langgraph.checkpoint.memory import InMemorySaver
from decorators.langgraph import Workflow
from agents.state_agent import StateHandlerAgent, StatefulAgent
from .state_model import TaskState
from langchain.agents import AgentState
from pydantic import Field

# Specialized agent for email task conversation
email_agent = StatefulAgent[TaskState](
    system_prompt="You are a specialized assistant helping users send emails. Your role is to collect required information (recipient, recipient email address, subject, and goal) and guide the user through the email sending process. Respond in pt-br. Be friendly and clear when asking for missing information.",
    checkpointer=InMemorySaver(),
    summarize_history=True
)

# State model for email information extraction
class EmailInfoState(AgentState):
    recipient: Annotated[str | None, Field(description="The recipient's name")]
    recipient_email_address: Annotated[str | None, Field(description="The recipient's email address")]
    subject: Annotated[str | None, Field(description="The email subject line")]
    goal: Annotated[str | None, Field(description="The goal or purpose of the email")]

# State model for email approval
class EmailApprovalState(AgentState):
    approval_status: Annotated[Literal["approved", "rejected", "pending"], Field(description="User's approval status: 'approved' if user wants to send, 'rejected' if user wants to modify, 'pending' if first time showing")]

# Agent for extracting email information from user messages
email_info_extractor = StateHandlerAgent[EmailInfoState]()

# Agent for extracting approval status from user messages
email_approval_extractor = StateHandlerAgent[EmailApprovalState]()

# Email task subgraph
email_workflow = Workflow(state_schema=TaskState)

def _initialize_email_task(state: TaskState) -> dict[str, Any]:
    """Initialize task_steps and task_required_information for email task"""
    if not state.get("task_steps"):
        state["task_steps"] = {
            "1": {"name": "get_required_information", "status": "pending", "description": "Collect recipient, recipient email address, subject, and goal"},
            "2": {"name": "generate_body", "status": "pending", "description": "Generate email body based on collected information"},
            "3": {"name": "validate_with_human", "status": "pending", "description": "Ask user to validate the email before sending"},
            "4": {"name": "send_email", "status": "pending", "description": "Send the email after approval"}
        }
    
    if not state.get("task_required_information"):
        state["task_required_information"] = {
            "recipient": None,
            "recipient_email_address": None,
            "subject": None,
            "goal": None
        }
    
    if not state.get("task_metadata"):
        state["task_metadata"] = {}
    
    return state


@email_workflow.node
def email_get_task_information(state: TaskState) -> Command[Literal["email_collect_info", "email_generate_body"]]:
    """Initialize email task and check if we need to collect information"""
    state = _initialize_email_task(state)
    
    # Check what information is missing
    required_info = state.get("task_required_information", {})
    missing_info = [key for key, value in required_info.items() if value is None or value == ""]
    
    # Update metadata
    task_metadata = state.get("task_metadata", {})
    task_metadata["current_step"] = "get_required_information"
    task_metadata["missing_information"] = missing_info
    
    # Update step status
    task_steps = state.get("task_steps", {})
    if "1" in task_steps:
        task_steps["1"]["status"] = "in_progress"
    
    if missing_info:
        # Still need to collect information
        return Command(
            goto="email_collect_info",
            update={
                **state,
                "task_metadata": task_metadata,
                "task_steps": task_steps,
                "task_required_information": required_info
            }
        )
    else:
        # All information collected, move to next step
        if "1" in task_steps:
            task_steps["1"]["status"] = "completed"
        task_metadata["current_step"] = "generate_body"
        if "2" in task_steps:
            task_steps["2"]["status"] = "in_progress"
        
        return Command(
            goto="email_generate_body",
            update={
                **state,
                "task_metadata": task_metadata,
                "task_steps": task_steps
            }
        )

@email_workflow.node
def email_collect_info(state: TaskState) -> Command[Literal["email_get_task_information", END]]:
    """Use specialized agents to extract information and interact with user"""
    task_metadata = state.get("task_metadata", {})
    missing_info = task_metadata.get("missing_information", [])
    required_info = state.get("task_required_information", {}).copy()
    
    # Check if we've already processed this user message for collection
    last_processed_message = task_metadata.get("last_processed_message_for_collection")
    if last_processed_message == state.get("user_message"):
        # We've already processed this message, exit subgraph to wait for next user input
        return Command(
            goto=END,
            update=state
        )
    
    # Use StateHandlerAgent to extract email information from user message
    extractor_context = {
        "recipient": required_info.get("recipient"),
        "recipient_email_address": required_info.get("recipient_email_address"),
        "subject": required_info.get("subject"),
        "goal": required_info.get("goal")
    }
    
    extraction_result = email_info_extractor.invoke(
        input_message=state["user_message"],
        context_state=extractor_context
    )
    
    extracted_data = extraction_result["structured_response"].model_dump()
    
    # Update required_info with extracted values (only if they were extracted)
    for key in ["recipient", "recipient_email_address", "subject", "goal"]:
        if extracted_data.get(key) and extracted_data[key] not in [None, ""]:
            required_info[key] = extracted_data[key]
    
    # Build context for conversational agent about what's still missing
    still_missing = [key for key in missing_info if not required_info.get(key)]
    
    # Use email agent for conversational interaction
    if still_missing:
        missing_info_names = {
            "recipient": "o nome do destinatário",
            "recipient_email_address": "o endereço de email do destinatário",
            "subject": "o assunto do email",
            "goal": "o objetivo ou propósito do email"
        }
        missing_text = ", ".join([missing_info_names.get(key, key) for key in still_missing])
        conversation_context = f"Estamos coletando informações para enviar um email. Ainda precisamos de: {missing_text}. "
        conversation_context += "Se o usuário já forneceu alguma informação, confirme e peça apenas o que falta de forma amigável."
    else:
        conversation_context = "O usuário forneceu todas as informações necessárias. Confirme as informações coletadas e agradeça."
    
    # Use the email agent to interact with user conversationally
    result = email_agent.invoke(
        input_message=f"{conversation_context}\n\nMensagem do usuário: {state['user_message']}",
        context_state={
            **state,
            "task_required_information": required_info,
            "task_metadata": {
                **task_metadata,
                "still_missing": still_missing
            }
        },
        config={"configurable": {"thread_id": f"email_task_{task_metadata.get('task_id', 'default')}"}}
    )
    
    response = result["structured_response"]
    parsed_state = response.model_dump()
    
    # Mark this message as processed
    task_metadata = task_metadata.copy()
    task_metadata["last_processed_message_for_collection"] = state.get("user_message")
    
    # Update state with agent response and extracted information
    updated_state = {
        **state,
        "system_response": parsed_state.get("system_response", ""),
        "summarized_chat_history": parsed_state.get("summarized_chat_history", ""),
        "task_required_information": required_info,
        "task_metadata": task_metadata
    }
    
    # If information is still missing, exit subgraph to wait for next user input
    if still_missing:
        return Command(
            goto=END,
            update=updated_state
        )
    
    # All information collected, check again
    return Command(
        goto="email_get_task_information",
        update=updated_state
    )

@email_workflow.node
def email_generate_body(state: TaskState) -> Command[Literal["email_validate_with_human"]]:
    """Generate email body based on collected information using agent"""
    required_info = state.get("task_required_information", {})
    task_steps = state.get("task_steps", {})
    task_metadata = state.get("task_metadata", {})
    modification_request = task_metadata.get("modification_request")
    
    # Build context for email generation
    if modification_request:
        # User wants modifications
        email_context = f"""
        Gere um novo corpo de email com as seguintes informações:
        - Destinatário: {required_info.get('recipient', 'N/A')}
        - Assunto: {required_info.get('subject', 'N/A')}
        - Objetivo: {required_info.get('goal', 'N/A')}
        
        O usuário pediu as seguintes modificações: {modification_request}
        
        Crie um corpo de email profissional e apropriado que atenda ao objetivo e incorpore as modificações solicitadas.
        """
    else:
        # First time generating
        email_context = f"""
        Gere um corpo de email para o seguinte:
        - Destinatário: {required_info.get('recipient', 'N/A')}
        - Assunto: {required_info.get('subject', 'N/A')}
        - Objetivo: {required_info.get('goal', 'N/A')}
        
        Crie um corpo de email profissional e apropriado que atenda ao objetivo declarado.
        """
    
    result = email_agent.invoke(
        input_message=email_context,
        context_state=state,
        config={"configurable": {"thread_id": f"email_task_{task_metadata.get('task_id', 'default')}"}}
    )
    
    response = result["structured_response"]
    parsed_state = response.model_dump()
    
    # Store generated body in metadata
    task_metadata = task_metadata.copy()
    task_metadata["generated_email_body"] = parsed_state.get("system_response", "")
    task_metadata["current_step"] = "validate_with_human"
    # Clear modification request after using it
    if "modification_request" in task_metadata:
        del task_metadata["modification_request"]
    
    # Update step status
    if "2" in task_steps:
        task_steps["2"]["status"] = "completed"
    if "3" in task_steps:
        task_steps["3"]["status"] = "in_progress"
    
    return Command(
        goto="email_validate_with_human",
        update={
            **state,
            "task_metadata": task_metadata,
            "task_steps": task_steps,
            "system_response": parsed_state.get("system_response", "")
        }
    )

@email_workflow.node
def email_validate_with_human(state: TaskState) -> Command[Literal["email_send", "email_generate_body", END]]:
    """Ask user to validate the email before sending"""
    task_metadata = state.get("task_metadata", {})
    required_info = state.get("task_required_information", {})
    generated_body = task_metadata.get("generated_email_body", "")
    
    # Check if this is the first time showing the email (email not shown yet)
    if not task_metadata.get("email_shown_for_approval"):
        # First time showing email for validation - show it and exit subgraph to wait for user response
        email_preview = f"""
Email Preview:
To: {required_info.get('recipient', 'N/A')} <{required_info.get('recipient_email_address', 'N/A')}>
Subject: {required_info.get('subject', 'N/A')}

Body:
{generated_body}
"""
        
        result = email_agent.invoke(
            input_message=f"Mostre ao usuário esta prévia do email e peça aprovação: {email_preview}",
            context_state=state,
            config={"configurable": {"thread_id": f"email_task_{task_metadata.get('task_id', 'default')}"}}
        )
        
        response = result["structured_response"]
        parsed_state = response.model_dump()
        
        task_metadata = task_metadata.copy()
        task_metadata["email_shown_for_approval"] = True
        task_metadata["last_processed_message_for_approval"] = None  # Reset to allow processing next message
        
        # Exit subgraph to wait for user's approval response
        return Command(
            goto=END,
            update={
                **state,
                "task_metadata": task_metadata,
                "system_response": parsed_state.get("system_response", email_preview + "\n\nVocê aprova o envio deste email? (sim/não)")
            }
        )
    
    # Check if we've already processed this user message for approval
    last_processed_message = task_metadata.get("last_processed_message_for_approval")
    if last_processed_message == state.get("user_message"):
        # We've already processed this message, exit subgraph to wait for next user input
        return Command(
            goto=END,
            update=state
        )
    
    # Use agent to extract approval status from user message
    approval_result = email_approval_extractor.invoke(
        input_message=state["user_message"],
        context_state={"approval_status": "pending"}
    )
    
    approval_data = approval_result["structured_response"].model_dump()
    approval_status = approval_data.get("approval_status", "pending")
    
    # Mark this message as processed
    task_metadata = task_metadata.copy()
    task_metadata["last_processed_message_for_approval"] = state.get("user_message")
    
    if approval_status == "approved":
        # User approved, move to send
        task_steps = state.get("task_steps", {})
        if "3" in task_steps:
            task_steps["3"]["status"] = "completed"
        if "4" in task_steps:
            task_steps["4"]["status"] = "in_progress"
        
        task_metadata = task_metadata.copy()
        task_metadata["current_step"] = "send_email"
        task_metadata["approved"] = True
        
        # Get confirmation message from agent
        result = email_agent.invoke(
            input_message="O usuário aprovou o email. Confirme que o email será enviado.",
            context_state=state,
            config={"configurable": {"thread_id": f"email_task_{task_metadata.get('task_id', 'default')}"}}
        )
        response = result["structured_response"]
        parsed_state = response.model_dump()
        
        return Command(
            goto="email_send",
            update={
                **state,
                "task_metadata": task_metadata,
                "task_steps": task_steps,
                "system_response": parsed_state.get("system_response", "Email aprovado! Enviando...")
            }
        )
    elif approval_status == "rejected":
        # User wants to modify, go back to generate body
        task_metadata = task_metadata.copy()
        task_metadata["current_step"] = "generate_body"
        task_metadata["modification_request"] = state["user_message"]
        task_metadata["email_shown_for_approval"] = False
        
        task_steps = state.get("task_steps", {})
        if "2" in task_steps:
            task_steps["2"]["status"] = "in_progress"
        if "3" in task_steps:
            task_steps["3"]["status"] = "pending"
        
        # Get confirmation message from agent
        result = email_agent.invoke(
            input_message="O usuário quer modificar o email. Confirme que vamos gerar um novo corpo do email.",
            context_state=state,
            config={"configurable": {"thread_id": f"email_task_{task_metadata.get('task_id', 'default')}"}}
        )
        response = result["structured_response"]
        parsed_state = response.model_dump()
        
        return Command(
            goto="email_generate_body",
            update={
                **state,
                "task_metadata": task_metadata,
                "task_steps": task_steps,
                "system_response": parsed_state.get("system_response", "Vou gerar um novo corpo do email com base no seu feedback.")
            }
        )
    else:
        # Still pending - ask again using agent and exit to wait for clearer response
        result = email_agent.invoke(
            input_message="O usuário ainda não deu uma resposta clara sobre aprovação. Peça novamente de forma amigável se ele aprova ou quer modificar o email.",
            context_state=state,
            config={"configurable": {"thread_id": f"email_task_{task_metadata.get('task_id', 'default')}"}}
        )
        response = result["structured_response"]
        parsed_state = response.model_dump()
        
        # Exit subgraph to wait for user's clearer response
        return Command(
            goto=END,
            update={
                **state,
                "task_metadata": task_metadata,
                "system_response": parsed_state.get("system_response", "Você aprova o envio deste email ou gostaria de fazer alguma modificação?")
            }
        )

@email_workflow.node
def email_send(state: TaskState) -> END:
    """Send the email (for now just print)"""
    required_info = state.get("task_required_information", {})
    task_metadata = state.get("task_metadata", {})
    generated_body = task_metadata.get("generated_email_body", "")
    
    # Verify all steps are completed
    task_steps = state.get("task_steps", {})
    all_completed = all(
        step.get("status") == "completed" 
        for step in task_steps.values() 
        if step.get("name") != "send_email"
    )
    
    if not all_completed:
        # Should not happen, but safety check
        return {
            **state,
            "system_response": "Error: Cannot send email. Not all steps are completed."
        }
    
    # Print email (simulating send)
    print("=" * 50)
    print("EMAIL SENT")
    print("=" * 50)
    print(f"To: {required_info.get('recipient', 'N/A')} <{required_info.get('recipient_email_address', 'N/A')}>")
    print(f"Subject: {required_info.get('subject', 'N/A')}")
    print(f"\n{generated_body}")
    print("=" * 50)
    
    # Update step status
    task_steps = task_steps.copy()
    if "4" in task_steps:
        task_steps["4"]["status"] = "completed"
    
    task_metadata = task_metadata.copy()
    task_metadata["current_step"] = "completed"
    task_metadata["email_sent"] = True
    
    return {
        **state,
        "task_steps": task_steps,
        "task_metadata": task_metadata,
        "system_response": f"Email enviado com sucesso para {required_info.get('recipient', 'o destinatário')}!"
    }

# Set up email subgraph
email_workflow.set_entry_point("email_get_task_information")
email_app = email_workflow.compile(checkpointer=InMemorySaver())

