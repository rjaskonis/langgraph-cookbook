from langgraph.graph import StateGraph


## Below is a decorator to add a node to the graph could be used like this:
# @node(workflow)
# def node_name(state):
#     return state

# def node(graph: StateGraph, node_name: str = None):
#     def decorator(fn):
#         graph.add_node(fn.__name__ if node_name is None else node_name, fn)
#         return fn
#     return decorator

class Workflow(StateGraph):
    def node(self, arg=None):
        # Caso 1: usado como @workflow.node sem parenteses
        if callable(arg):
            fn = arg
            name = fn.__name__
            self.add_node(name, fn)
            return fn

        # Caso 2: usado como @workflow.node("custom_name")
        def wrapper(fn):
            name = arg or fn.__name__
            self.add_node(name, fn)
            return fn

        return wrapper