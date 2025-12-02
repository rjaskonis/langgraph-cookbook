from langchain_core.callbacks import BaseCallbackHandler
from langgraph.types import Command, Send

# Create a custom callback handler
class NodeExecutionHandler(BaseCallbackHandler):
    node_name: str

    def on_chain_start(self, serialized, inputs, **kwargs):
        self.node_name = kwargs.get("name")

        print(f"node_name: {self.node_name}")
    
    def on_chain_end(self, outputs, **kwargs):
        return_state = outputs.update if type(outputs) == Command else outputs

        # print(kwargs.keys())
        # print(kwargs.get('parent_run_id'))
        # print(kwargs.get('tags'))

        print(f"Node ended with outputs: {return_state}")
