from agents.general_agent import agent

def main():
    print("="*21)
    print("| Langgraph AI Chat |")
    print("="*21)

    state = { "user_name": "Renne" }

    while True:
        user_message = input("(You) >>> ")

        if user_message in ["quit", "exit"]:
            break

        result = agent.invoke(user_message, context_state=state, config={"configurable": {"thread_id": "1"}})

        # print(f"\n\nresult: {result}\n")

        # Update state with the response, including system_response and user_last_message for next turn
        state = result['structured_response'].model_dump()
        state['user_last_message'] = user_message  # Track current user message for next turn

        print(f"\n\nstate: {state}\n")

        print(f"(AI)  >>> {result['structured_response'].system_response}")

if __name__ == "__main__":
    main()