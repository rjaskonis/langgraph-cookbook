from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain.agents import create_agent, AgentState
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, AIMessage, HumanMessage
from langfuse.langchain import CallbackHandler as LangfuseCallbackHandler

load_dotenv(override=True)

llm = init_chat_model(model="openai:gpt-4.1-nano")
# llm = init_chat_model(
#     model="dev", 
#     model_provider="openai",
#     base_url="http://localhost:3001/api/v1/openai", # AnythingLLM
#     api_key="TBN9W18-K6FM0YW-NMRZ9AX-G860YD2"
# )

def llm_call(state):
    return {
        "messages": [
            llm.invoke(state["messages"], config={
                "callbacks":[LangfuseCallbackHandler()],
                "run_name": "My-LLM-Direct-Call"
            })
        ]
    }

workflow = (
    StateGraph(AgentState)
    .add_node("llm_call", llm_call)
    .add_edge(START, "llm_call")
    .compile()
    # .compile().with_config({
    #     "callbacks": [LangfuseCallbackHandler()],
    #     "run_name": "My-Graph-temp"
    # })
)

def main():
    result = workflow.invoke({
        "messages": [
            # SystemMessage(content="You're a helpful assistant"),
            HumanMessage(content="Hello World. What is your name?")
        ]
    })

    print(result)


if __name__ == "__main__":
    main()
