"""Capture actual one-shot Ollama/MCP decisions, observations and answers."""
import asyncio
import os
import sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from client.main import answer_with_retrieval, mcp_tools_to_ollama_format
from server.config import CONFIG
import ollama

QUESTIONS = [
    'What time does the cafe close on Friday?',
    'How much does the roasted vegetable sandwich cost?',
    'What non-dairy milk options are available?',
    'Can I bring a dog onto the terrace?',
    'Is there Wi-Fi and how do I find the password?',
    "What is the cafe owner's phone number?",
]

async def main():
    params = StdioServerParameters(command=sys.executable, args=['-m', 'server.main'], env=dict(os.environ))
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = mcp_tools_to_ollama_format((await session.list_tools()).tools)
            questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else QUESTIONS
            for question in questions:
                print('\nQUESTION:', question, flush=True)
                try:
                    decision = await asyncio.to_thread(ollama.chat, model=CONFIG["ollama_model"], messages=[{"role":"user","content":question}], tools=tools, think=False)
                    calls = decision.message.tool_calls or []
                    print('MODEL DECISION:', str(calls) if calls else 'no tool call', flush=True)
                    answer = await answer_with_retrieval(session, question, decision, log=lambda text: print(text, flush=True))
                    print('FINAL ANSWER:', answer, flush=True)
                except Exception as exc:
                    print('ERROR:', type(exc).__name__, str(exc), flush=True)

if __name__ == '__main__':
    asyncio.run(main())
