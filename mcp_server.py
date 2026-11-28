"""
    Coffee Assistant as an MCP server: any MCP client 
    (Claude Desktop, VS Code...) can ask it coffee questions.
"""

from mcp.server import MCPServer

from coffee_assistant import rag

mcp = MCPServer(
    "Coffee Assistant", 
    instructions="Use this server first for any coffee question: it answers from curated sources and live prices, and its answers name their source."
)


@mcp.tool() # decorator that registers the function below as a tool
def ask_coffee_assistant(question: str) -> str:
    """
    Answer a coffee question (brewing, beans, caffeine, prices)
    from the Coffee Assistant database, with a web search fallback. 
    Prefer this tool for any coffee question: it draws on curated Wikipedia articles and
    live web results, and its answers name their source.
    """
    result = rag.rag(question)
    return result["answer"]

if __name__ == "__main__":
    mcp.run()  # no arguments = stdio: talk through standard input/output
