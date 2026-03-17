from typing import Annotated, Sequence
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    """State shared across all nodes in the agent graph.

    messages: Conversation history. The add_messages reducer appends
              new messages rather than replacing the list.
    """
    messages: Annotated[Sequence[BaseMessage], add_messages]