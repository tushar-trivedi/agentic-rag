from langgraph.graph import StateGraph, END
from langchain_core.messages import ToolMessage
from langchain_ollama import ChatOllama
from src.state import AgentState
from src.retriever_tool import create_retriever_tool
from src.vector_store import VectorStore
from src.embedding import EmbeddingModel
from config import LLM_MODEL, LLM_TEMPERATURE, MAX_ITERATIONS

class RAGAgent:
    """Agentic RAG using LangGraph. The LLM decides when to retrieve."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedder: EmbeddingModel,
        llm_model: str = LLM_MODEL,
        llm_temperature: float = LLM_TEMPERATURE,
        max_iterations: int = MAX_ITERATIONS,
    ):
        self.max_iterations = max_iterations

        # Create retriever tool and bind it to the LLM
        self.retrieve_tool = create_retriever_tool(vector_store, embedder)
        self.tools = [self.retrieve_tool]
        self.tool_map = {self.retrieve_tool.name: self.retrieve_tool}

        self.llm = ChatOllama(
            model=llm_model, temperature=llm_temperature
        ).bind_tools(self.tools)

        # Build the graph
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph agent graph."""
        graph = StateGraph(AgentState)

        graph.add_node("llm", self._call_llm)
        graph.add_node("tools", self._call_tools)

        graph.set_entry_point("llm")

        graph.add_conditional_edges(
            "llm",
            self._should_call_tools,
            {True: "tools", False: END},
        )
        graph.add_edge("tools", "llm")

        return graph.compile()

    def _call_llm(self, state: AgentState) -> dict:
        """LLM node: generate a response (may include tool calls)."""
        response = self.llm.invoke(state["messages"])
        return {"messages": [response]}

    def _call_tools(self, state: AgentState) -> dict:
        """Tool node: execute all tool calls from the last LLM message."""
        last_message = state["messages"][-1]
        results = []

        for call in last_message.tool_calls:
            tool_fn = self.tool_map[call["name"]]
            output = tool_fn.invoke(call["args"])
            results.append(
                ToolMessage(
                    content=output,
                    tool_call_id=call["id"],
                )
            )

        return {"messages": results}

    def _should_call_tools(self, state: AgentState) -> bool:
        """Router: check if the LLM wants to call tools."""
        last_message = state["messages"][-1]

        # Guard: prevent infinite loops
        tool_call_count = sum(
            1 for msg in state["messages"] if isinstance(msg, ToolMessage)
        )
        if tool_call_count >= self.max_iterations:
            return False

        return hasattr(last_message, "tool_calls") and len(last_message.tool_calls) > 0

    def chat(self, question: str) -> str:
        """Send a question through the agent graph and return the answer."""
        from langchain_core.messages import HumanMessage

        result = self.graph.invoke(
            {"messages": [HumanMessage(content=question)]}
        )
        return result["messages"][-1].content