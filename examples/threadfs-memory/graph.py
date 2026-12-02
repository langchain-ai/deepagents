"""A graph that only holds messages: the harness writes LongMemEval sessions with `update_state`."""

from langgraph.graph import START, MessagesState, StateGraph


def noop(state: MessagesState) -> dict:
    """Leave the state as it is."""
    return {}


graph = StateGraph(MessagesState).add_node(noop).add_edge(START, "noop").compile()
