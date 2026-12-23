import logging
import os
from pathlib import Path

from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
os.chdir(HERE)  # the HOST chooses our working directory; the handbook and cache live here
load_dotenv(HERE / ".env")  # must run before rag_core is imported

from mcp.server import MCPServer  # noqa: E402
from rag_core import build_db, retrieve  # noqa: E402

logging.basicConfig(level=logging.INFO)  # stderr, never stdout
logger = logging.getLogger(__name__)

mcp = MCPServer("handbook")
DB = build_db()  # embeddings come from the cache file, so startup makes no API calls


@mcp.tool()
def search_handbook(query: str) -> str:
    """Search the company handbook. Pass a short, specific query in your own words,
    for example 'probation notice period'. Returns up to 3 numbered passages, or says
    nothing relevant was found. If the passages do not answer the question, call again
    with different wording."""
    logger.info("search_handbook(%r)", query)
    sources = retrieve(DB, query)
    if not sources:
        return ("No relevant passages found. Try different wording, "
                "or tell the user the handbook does not cover it.")
    return "\n\n".join(
        f"[{i}] {s.title}\n{s.text}" for i, s in enumerate(sources, start=1)
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")