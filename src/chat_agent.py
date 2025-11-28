from agents.general_agent import agent

def main():
    print("="*21)
    print("| Langgraph AI Chat |")
    print("="*21)

    state = {}

    while True:
        user_message = input("(You) >>> ")

        if user_message in ["quit", "exit"]:
            break

        result = agent.invoke(user_message, context_state=state, thread_id="1")

        state = result['structured_response'].model_dump()

        print(f"\n\nstate: {state}\n")

        print(f"(AI)  >>> {result['structured_response'].system_response}")

if __name__ == "__main__":
    main()