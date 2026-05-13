# LangGraph Cookbook

A collection of sample code and experiments for learning **LangGraph** – a framework for building stateful, composable AI agents.

## Overview

This repository contains:
- Small agents demonstrating different patterns (chat, tool usage, state handling).
- Graph definitions that stitch together LLM calls, tool calls, and custom logic.
- Examples of integrating LangChain, LangFuse, and LangGraph together.
- A simple SQLite checkpoint for persistence.

## Quickstart

```bash
# Clone the repo (if you haven't already)
git clone https://github.com/your-org/langgraph-cookbook.git
cd langgraph-cookbook

# Create a virtual environment (Python 3.12+ required)
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt  # or `pip install .` to use pyproject.toml

# Load environment variables (example: .env file with API keys)
cp .env.example .env   # edit as needed
```

## Running Examples

### Chat agents
```bash
python src/chat_simple_agent.py   # basic chat loop with LangGraph state graph
python src/chat_stateful_agent.py # stateful conversation with tool calls
```

### Skilled agent
```bash
python src/skilled_agent/agent.py
```

### Task workflow
```bash
python src/task_workflow/main_graph.py
```

The `main_graph.py` script launches an interactive loop where you can type messages and see how the workflow routes to tasks such as `send_email` or `create_case`.

## Project Structure

```
src/
├─ agents/                # Agent implementations
├─ callbacks/             # Prompt and token callbacks
├─ task_workflow/         # Graphs for multi-step tasks
├─ utils/                 # Helper utilities
├─ chat_*.py              # Simple chat demos
├─ main_graph.py          # Entry point for the task workflow
└─ ...
```

## Configuration

- **LangGraph checkpoint** – SQLite file `checkpoint.db` is used to persist state across runs.
- **Environment variables** – set `LANGCHAIN_API_KEY`, `LANGFUSE_PUBLIC_KEY`, etc., in a `.env` file.

## Contributing

Feel free to add new examples, improve existing agents, or experiment with different LangGraph patterns. Open a pull request and ensure the code runs with the steps above.

---

*This repo is for educational purposes and showcases how to build LangGraph-based agents. Adjust the code to fit your own use-cases.*