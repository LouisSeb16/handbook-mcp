import asyncio
import sys

from mcp import Client, StdioServerParameters


async def main() -> None:
    params = StdioServerParameters(command=sys.executable, args=["server.py"])
    async with Client(params) as client:
        listing = await client.list_tools()
        for tool in listing.tools:
            print("TOOL:", tool.name)
            print("  description:", tool.description)
            print("  schema:", tool.input_schema)

        for query in ["How long is the probation period?", "What is the dress code?"]:
            result = await client.call_tool("search_handbook", {"query": query})
            print("\nQUERY:", query)
            print(result.content[0].text)  # type: ignore[union-attr]


asyncio.run(main())