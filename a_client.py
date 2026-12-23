import asyncio
import sys

from mcp import Client, StdioServerParameters


async def main() -> None:
    # "Launch this command as a subprocess and talk to it over stdin/stdout"
    params = StdioServerParameters(command=sys.executable, args=["server.py"])
    async with Client(params) as client:
        listing = await client.list_tools()
        for tool in listing.tools:
            print("TOOL:", tool.name, "|", tool.description)
            print("  schema:", tool.input_schema)

        result = await client.call_tool("add", {"a": 2, "b": 3})
        print("\ncontent:   ", result.content)
        print("structured:", result.structured_content)


asyncio.run(main())